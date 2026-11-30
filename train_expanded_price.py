"""학습 데이터 내부 5-fold CV로 확장 가격 특성을 제한 비교합니다."""

import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, train_test_split

from expanded_price_features import (
    EXTRA_INPUT_COLUMNS,
    FoldAwareCategoryEncoder,
    FoldMedianImputer,
    build_expanded_feature_frame,
)
from price_features import (
    DEFAULT_REFERENCE_DATE,
    PREDICTOR_NAMES,
    RAW_INPUT_COLUMNS,
    make_price_pipeline,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
TEXT_RESULT_PATH = PROJECT_FOLDER / "expanded_training_result.txt"
COMPARISON_PATH = PROJECT_FOLDER / "expanded_model_comparison.csv"
BEST_PARAMS_PATH = PROJECT_FOLDER / "expanded_best_params.json"

TEST_SIZE = 0.20
RANDOM_STATE = 42
EXPECTED_TRAIN_ROWS = 50_732
EXPECTED_HOLDOUT_ROWS = 12_683
R2_GOAL = 0.80
N_SPLITS = 5

# 기존 최종 모델과 동일한 설정을 사용하되 중첩 병렬 처리를 막습니다.
LEGACY_RF_PARAMS = {
    "n_estimators": 80,
    "max_depth": 18,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.7,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}

# 제한된 설정만 비교하며 대규모 파라미터 탐색은 하지 않습니다.
MODEL_CONFIGS = {
    "확장 RandomForest": {
        "n_estimators": 60,
        "max_depth": 18,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 0.7,
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
    },
    "확장 ExtraTrees": {
        "n_estimators": 80,
        "max_depth": 18,
        "min_samples_split": 2,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
    },
    "확장 HistGradientBoosting": {
        "max_iter": 100,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 0.2,
        "random_state": RANDOM_STATE,
    },
    "가격 변화량 ExtraTrees": {
        "n_estimators": 80,
        "max_depth": 18,
        "min_samples_split": 2,
        "min_samples_leaf": 3,
        "max_features": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": 1,
    },
    "변화 분류 + 변화량 회귀": {
        "classifier": {
            "n_estimators": 60,
            "max_depth": 12,
            "min_samples_split": 2,
            "min_samples_leaf": 10,
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
        },
        "regressor": {
            "n_estimators": 60,
            "max_depth": 18,
            "min_samples_split": 2,
            "min_samples_leaf": 3,
            "max_features": 0.8,
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
        },
    },
}

METRIC_NAMES = [
    "r2",
    "mae",
    "rmse",
    "changed_mae",
    "unchanged_mae",
    "precision",
    "recall",
    "f1",
]


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 이름을 찾습니다."""
    return next(
        (
            column
            for column in columns
            if column.casefold() == expected_name.casefold()
        ),
        None,
    )


def normalize_appid(values):
    """숫자형 AppID와 숫자 문자열 AppID를 같은 형식으로 맞춥니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_numeric = (values.isna() | numeric_values.notna()).all()
    all_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_numeric and all_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def _sha256_appids(appids):
    """분할 AppID 순서를 짧은 체크섬으로 기록합니다."""
    content = "\n".join(str(appid) for appid in appids)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _json_safe(value):
    """JSON에서 허용하지 않는 NaN·NumPy scalar를 변환합니다."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def load_training_data():
    """기존 결합·필터·split을 재현하고 학습 AppID를 검증합니다."""
    may_headers = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_headers = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_id_column = find_column(may_headers, "appid")
    march_id_column = find_column(march_headers, "appid")
    may_price_column = find_column(may_headers, "price")
    march_price_column = find_column(march_headers, "price")

    if any(
        column is None
        for column in (
            may_id_column,
            march_id_column,
            may_price_column,
            march_price_column,
        )
    ):
        raise KeyError("두 CSV에 AppID와 price 열이 모두 있어야 합니다.")

    missing_predictors = [
        column for column in PREDICTOR_NAMES if column not in may_headers
    ]
    missing_expanded = [
        column for column in EXTRA_INPUT_COLUMNS if column not in may_headers
    ]
    if missing_predictors or missing_expanded:
        raise KeyError(
            "2024년 CSV에서 필요한 과거 입력 열이 없습니다. "
            f"기존={missing_predictors}, 확장={missing_expanded}"
        )
    if march_id_column is None or march_price_column is None:
        raise KeyError("2025년 CSV에는 AppID와 목표 price가 있어야 합니다.")

    may_rename = {
        may_id_column: "appid",
        may_price_column: "price_2024",
    }
    may_rename.update({column: column for column in PREDICTOR_NAMES})
    may_rename.update({column: column for column in EXTRA_INPUT_COLUMNS})
    may_columns_to_read = list(dict.fromkeys(may_rename))
    march_rename = {
        march_id_column: "appid",
        march_price_column: "price_2025",
    }

    # 2025년 CSV에서는 AppID와 목표 가격만 읽어 미래의 다른 열을 배제합니다.
    may_data = pd.read_csv(
        MAY_PATH,
        usecols=may_columns_to_read,
        low_memory=False,
    ).rename(columns=may_rename)
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=list(march_rename),
        low_memory=False,
    ).rename(columns=march_rename)
    raw_may_rows = len(may_data)
    raw_march_rows = len(march_data)
    may_appid_dtype = str(may_data["appid"].dtype)
    march_appid_dtype = str(march_data["appid"].dtype)
    missing_appids = {
        "may_2024": int(may_data["appid"].isna().sum()),
        "march_2025": int(march_data["appid"].isna().sum()),
    }
    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])

    duplicate_appids = {
        "may_2024": int(may_data["appid"].dropna().duplicated().sum()),
        "march_2025": int(march_data["appid"].dropna().duplicated().sum()),
    }
    if any(duplicate_appids.values()):
        raise ValueError(
            "AppID 중복으로 일대일 결합을 보장할 수 없습니다: "
            f"{duplicate_appids}"
        )

    may_data = may_data.loc[may_data["appid"].notna()].copy()
    march_data = march_data.loc[march_data["appid"].notna()].copy()
    joined = may_data.merge(
        march_data[["appid", "price_2025"]],
        on="appid",
        how="inner",
        validate="one_to_one",
    )
    joined["price_2024"] = pd.to_numeric(
        joined["price_2024"],
        errors="coerce",
    )
    joined["price_2025"] = pd.to_numeric(
        joined["price_2025"],
        errors="coerce",
    )

    # 기존 학습 코드와 같은 타깃 필터: 과거 가격 양수, 목표 가격 0 이상.
    candidates = joined.loc[joined["price_2024"].gt(0)].copy()
    candidates = candidates.loc[
        candidates["price_2025"].notna()
        & candidates["price_2025"].ge(0)
    ].copy()

    # 먼저 기존 모델과 동일한 입력 열·순서로 기존 split을 그대로 만듭니다.
    old_inputs = candidates[RAW_INPUT_COLUMNS].copy()
    old_target = candidates["price_2025"]
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        old_inputs,
        old_target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # AppID 열만 분할한 결과와 순서까지 대조해 동일한 게임이 나뉘었는지 확인합니다.
    train_appids_from_split = candidates.loc[X_train.index, "appid"].reset_index(
        drop=True
    )
    holdout_appids_from_split = candidates.loc[
        X_holdout.index,
        "appid",
    ].reset_index(drop=True)
    train_appids_direct, holdout_appids_direct = train_test_split(
        candidates["appid"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    appid_split_matches = (
        train_appids_from_split.equals(train_appids_direct.reset_index(drop=True))
        and holdout_appids_from_split.equals(
            holdout_appids_direct.reset_index(drop=True)
        )
    )
    if not appid_split_matches:
        raise AssertionError("기존 split과 AppID 기준 학습/holdout 분할이 다릅니다.")

    train_appid_set = set(train_appids_from_split)
    holdout_appid_set = set(holdout_appids_from_split)
    if train_appid_set.intersection(holdout_appid_set):
        raise AssertionError("AppID가 학습과 holdout 양쪽에 중복 포함되어 있습니다.")
    if len(train_appid_set) != len(train_appids_from_split):
        raise AssertionError("학습 분할의 AppID가 고유하지 않습니다.")
    if len(holdout_appid_set) != len(holdout_appids_from_split):
        raise AssertionError("holdout 분할의 AppID가 고유하지 않습니다.")

    train_rows = candidates.loc[X_train.index].copy()
    train_raw_features = train_rows[
        [*RAW_INPUT_COLUMNS, *EXTRA_INPUT_COLUMNS]
    ].copy()
    forbidden_inputs = {"appid", "name", "price_2025", "price_change"}
    if forbidden_inputs.intersection(train_raw_features.columns):
        raise AssertionError("식별자 또는 미래 정보가 학습 입력에 포함되었습니다.")
    if list(train_raw_features.columns) != [
        *RAW_INPUT_COLUMNS,
        *EXTRA_INPUT_COLUMNS,
    ]:
        raise AssertionError("학습 입력 열 순서가 예상과 다릅니다.")

    if (
        len(X_train) != EXPECTED_TRAIN_ROWS
        or len(X_holdout) != EXPECTED_HOLDOUT_ROWS
    ):
        raise ValueError(
            "기존 분할 행 수와 다릅니다. "
            f"학습={len(X_train):,}/{EXPECTED_TRAIN_ROWS:,}, "
            f"holdout={len(X_holdout):,}/{EXPECTED_HOLDOUT_ROWS:,}"
        )

    # Holdout은 크기와 AppID 분할 일치 여부만 확인한 뒤 값은 폐기합니다.
    holdout_count = len(y_holdout)
    holdout_appid_digest = _sha256_appids(holdout_appids_from_split)
    del X_holdout, y_holdout, holdout_appids_direct
    del holdout_appids_from_split, holdout_appid_set

    split_summary = {
        "may_rows": raw_may_rows,
        "march_rows": raw_march_rows,
        "joined_rows": len(joined),
        "candidate_rows": len(candidates),
        "train_rows": len(train_raw_features),
        "holdout_rows": holdout_count,
        "appid_split_matches": appid_split_matches,
        "train_appid_sha256": _sha256_appids(train_appids_from_split),
        "holdout_appid_sha256": holdout_appid_digest,
        "may_appid_dtype": may_appid_dtype,
        "march_appid_dtype": march_appid_dtype,
        "missing_appids": missing_appids,
        "duplicate_appids": duplicate_appids,
        "target_zero_train_rows": int(y_train.eq(0).sum()),
    }
    return (
        train_raw_features.reset_index(drop=True),
        y_train.reset_index(drop=True).astype(float),
        split_summary,
    )


def assert_no_leakage(input_columns):
    """모델 입력에 ID나 미래 목표 정보가 섞이지 않았는지 검증합니다."""
    forbidden = {
        "appid",
        "name",
        "price_2025",
        "price_change",
        "target_delta",
    }
    found = forbidden.intersection(input_columns)
    if found:
        raise AssertionError(f"금지된 모델 입력 열이 있습니다: {sorted(found)}")


def _clip_price_predictions(predictions):
    """가격 수준을 0 이상으로 제한하고 비유한 예측은 오류로 알립니다."""
    predictions = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("모델에서 유한하지 않은 가격 예측값이 발생했습니다.")
    return np.maximum(predictions, 0.0)


def evaluate_price_predictions(actual, predicted, previous_prices):
    """가격 단위의 전체·가격 변경·가격 유지 오차를 계산합니다."""
    actual = np.asarray(actual, dtype=float)
    predicted = _clip_price_predictions(predicted)
    previous_prices = np.asarray(previous_prices, dtype=float)
    changed = actual != previous_prices
    unchanged = ~changed
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "changed_mae": (
            float(mean_absolute_error(actual[changed], predicted[changed]))
            if changed.any()
            else np.nan
        ),
        "unchanged_mae": (
            float(mean_absolute_error(actual[unchanged], predicted[unchanged]))
            if unchanged.any()
            else np.nan
        ),
    }


def _append_result(
    results,
    model_name,
    fold_number,
    metrics,
    parameters,
    elapsed_seconds,
):
    results.append(
        {
            "model": model_name,
            "fold": fold_number,
            **metrics,
            "fit_predict_seconds": float(elapsed_seconds),
            "parameters": json.dumps(
                parameters,
                ensure_ascii=False,
                sort_keys=True,
            ),
        }
    )


def _mean_and_std(values):
    """결측을 제외해 평균과 표본 표준편차를 계산합니다."""
    numeric = np.asarray(values, dtype=float)
    numeric = numeric[np.isfinite(numeric)]
    if len(numeric) == 0:
        return np.nan, np.nan
    standard_deviation = (
        float(np.std(numeric, ddof=1)) if len(numeric) > 1 else 0.0
    )
    return float(np.mean(numeric)), standard_deviation


def _summary_row(model_name, fold_results, parameters):
    row = {
        "model": model_name,
        "result_type": "5-fold 평균",
        "fold": "",
        "parameters": json.dumps(
            parameters,
            ensure_ascii=False,
            sort_keys=True,
        ),
        "fit_predict_seconds": sum(
            result["fit_predict_seconds"] for result in fold_results
        ),
    }
    for metric in METRIC_NAMES:
        average, standard_deviation = _mean_and_std(
            [result.get(metric, np.nan) for result in fold_results]
        )
        row[f"{metric}_mean"] = average
        row[f"{metric}_std"] = standard_deviation
    row["reaches_r2_goal"] = bool(row["r2_mean"] >= R2_GOAL)
    return row


def _fold_row(result):
    return {
        "model": result["model"],
        "result_type": "fold",
        "fold": result["fold"],
        **{metric: result.get(metric, np.nan) for metric in METRIC_NAMES},
        "fit_predict_seconds": result["fit_predict_seconds"],
        "parameters": result["parameters"],
        "reaches_r2_goal": np.nan,
    }


def _format_metric(value):
    return "N/A" if not np.isfinite(value) else f"{value:.6f}"


def _build_report(
    split_summary,
    fold_results_by_model,
    summary_rows,
    category_counts,
    elapsed_total,
):
    """fold별 결과와 비교 요약, 실험 한계를 기록합니다."""
    lines = [
        "PlayWorth 확장 특성 모델 비교 결과",
        "=" * 76,
        "",
        "데이터·분할·누출 방지",
        f"2024년 5월 원본 행: {split_summary['may_rows']:,}",
        f"2025년 파일에서 AppID와 목표 price만 읽은 행: "
        f"{split_summary['march_rows']:,}",
        f"AppID 일대일 inner join: {split_summary['joined_rows']:,}",
        f"기존 가격 필터 적용 후보: {split_summary['candidate_rows']:,}",
        f"학습 행: {split_summary['train_rows']:,}",
        f"기존 holdout 행(평가·선택에 미사용): "
        f"{split_summary['holdout_rows']:,}",
        f"AppID 기준 기존 split과 순서까지 일치: "
        f"{split_summary['appid_split_matches']}",
        f"학습 AppID SHA-256: {split_summary['train_appid_sha256']}",
        f"holdout AppID SHA-256: {split_summary['holdout_appid_sha256']}",
        f"AppID 자료형: 2024년 {split_summary['may_appid_dtype']}, "
        f"2025년 {split_summary['march_appid_dtype']}",
        f"누락 AppID: {split_summary['missing_appids']}",
        f"중복 AppID: {split_summary['duplicate_appids']}",
        f"학습 목표 2025년 가격 0행: "
        f"{split_summary['target_zero_train_rows']:,}",
        (
            "기존 holdout은 과거 평가에 이미 사용되었으므로 새로운 독립 시험 "
            "데이터가 아닙니다. 이번 실험은 holdout의 가격·성능을 열람하지 않고 "
            "모델 비교, 선택, 성능 보고에 사용하지 않았습니다."
        ),
        (
            "입력은 2024년 5월의 가격·게임 정보만 사용합니다. 2025년 price는 "
            "목표값, price_change = price_2025 - price_2024는 변화량 모델의 "
            "학습 목표로만 사용합니다."
        ),
        (
            "appid와 name, price_2025, price_change, target_delta가 입력에 없는지 "
            "코드에서 검증했습니다."
        ),
        (
            f"모든 비교는 학습 데이터 내부의 KFold(n_splits={N_SPLITS}, "
            f"shuffle=True, random_state={RANDOM_STATE})를 사용했습니다."
        ),
        "학습형 범주 인코더와 결측값 대체기는 각 fold의 학습 데이터에서만 fit했습니다.",
        "모든 회귀 모델의 최종 가격 예측은 0 이상으로 제한했습니다.",
        "실제 가격 단위로 R², MAE, RMSE 및 변경/유지 MAE를 계산했습니다.",
        "",
        "모델 설정",
        "- Persistence Baseline: 각 게임의 2024년 가격을 그대로 예측합니다.",
        f"- 기존 RF + 기존 입력: {LEGACY_RF_PARAMS}",
        f"- 확장 입력 모델 설정: {MODEL_CONFIGS}",
        "- 모든 모델에서 n_jobs=1을 사용해 중첩 병렬 처리를 방지했습니다.",
        "- 대규모 하이퍼파라미터 탐색은 수행하지 않았습니다.",
        "",
        "Fold별 결과",
    ]
    for model_name, results in fold_results_by_model.items():
        lines.append(f"\n[{model_name}]")
        for result in results:
            lines.append(
                f"fold {result['fold']}: "
                f"R²={_format_metric(result['r2'])}, "
                f"MAE={_format_metric(result['mae'])}, "
                f"RMSE={_format_metric(result['rmse'])}, "
                f"변경 MAE={_format_metric(result['changed_mae'])}, "
                f"유지 MAE={_format_metric(result['unchanged_mae'])}, "
                f"precision={_format_metric(result['precision'])}, "
                f"recall={_format_metric(result['recall'])}, "
                f"F1={_format_metric(result['f1'])}"
            )

    lines.extend(["", "5-fold 평균 ± 표본 표준편차"])
    for row in summary_rows:
        lines.append(
            f"- {row['model']}: "
            f"R² {_format_metric(row['r2_mean'])} ± "
            f"{_format_metric(row['r2_std'])}; "
            f"MAE {_format_metric(row['mae_mean'])} ± "
            f"{_format_metric(row['mae_std'])}; "
            f"RMSE {_format_metric(row['rmse_mean'])} ± "
            f"{_format_metric(row['rmse_std'])}; "
            f"변경 MAE {_format_metric(row['changed_mae_mean'])} ± "
            f"{_format_metric(row['changed_mae_std'])}; "
            f"유지 MAE {_format_metric(row['unchanged_mae_mean'])} ± "
            f"{_format_metric(row['unchanged_mae_std'])}"
        )
        if row["model"] == "변화 분류 + 변화량 회귀":
            lines.append(
                f"  변화 분류 precision "
                f"{_format_metric(row['precision_mean'])} ± "
                f"{_format_metric(row['precision_std'])}; recall "
                f"{_format_metric(row['recall_mean'])} ± "
                f"{_format_metric(row['recall_std'])}; F1 "
                f"{_format_metric(row['f1_mean'])} ± "
                f"{_format_metric(row['f1_std'])}"
            )
        lines.append(
            f"  CV 평균 R² 0.80 이상: "
            f"{'달성' if row['reaches_r2_goal'] else '미달성'}"
        )

    best = max(summary_rows, key=lambda row: row["r2_mean"])
    lines.extend(
        [
            "",
            "결론",
            f"CV 평균 R²가 가장 높은 설정: {best['model']} "
            f"({_format_metric(best['r2_mean'])})",
            (
                f"CV 평균 R² 0.80 목표: "
                f"{'달성' if best['reaches_r2_goal'] else '미달성'}"
            ),
            (
                "이 목표 달성 여부는 학습 데이터 내부 CV 결과만을 의미합니다. "
                "새로운 독립 시험 성능을 의미하지 않습니다."
            ),
            (
                "수치 비교만으로 모델 성능 향상을 보장할 수 없습니다. "
                "특히 같은 게임을 시간에 따라 나눈 자료이므로 새로운 시점의 "
                "일반화 성능은 별도 시계열·독립 데이터로 확인해야 합니다."
            ),
            "",
            "fold별로 학습 fold에서 선택된 범주 수",
            json.dumps(category_counts, ensure_ascii=False, indent=2),
            f"\n총 실행 시간: {elapsed_total:.1f}초",
            "",
            "생성 결과",
            str(TEXT_RESULT_PATH),
            str(COMPARISON_PATH),
            str(BEST_PARAMS_PATH),
        ]
    )
    return "\n".join(lines)


def run_experiments():
    """같은 학습 fold로 모든 모델을 비교하고 결과 파일을 저장합니다."""
    start_total = time.perf_counter()
    print("2024년 입력과 목표 가격을 읽고 기존 AppID split을 확인합니다.")
    raw_train, y_train_series, split_summary = load_training_data()
    assert_no_leakage(raw_train.columns)
    y_train = y_train_series.to_numpy(dtype=float)
    previous_train = raw_train["price_2024"].to_numpy(dtype=float)
    delta_train = y_train - previous_train

    # 아래 특성 생성은 각 행만 보므로 target 통계를 학습하지 않습니다.
    expanded_rows = build_expanded_feature_frame(raw_train)
    if len(expanded_rows) != len(raw_train):
        raise AssertionError("확장 특성 생성 중 학습 행 수가 달라졌습니다.")
    if not expanded_rows.index.equals(raw_train.index):
        raise AssertionError("확장 특성 생성 중 학습 행 순서가 달라졌습니다.")

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    fold_indices = list(cv.split(raw_train))
    model_names = [
        "Persistence Baseline",
        "기존 RF + 기존 입력",
        "확장 RandomForest",
        "확장 ExtraTrees",
        "확장 HistGradientBoosting",
        "가격 변화량 ExtraTrees",
        "변화 분류 + 변화량 회귀",
    ]
    fold_results_by_model = {name: [] for name in model_names}
    category_counts = []

    for fold_number, (train_indices, valid_indices) in enumerate(
        fold_indices,
        start=1,
    ):
        print(f"\n===== Fold {fold_number}/{N_SPLITS} =====")
        y_fold_train = y_train[train_indices]
        y_fold_valid = y_train[valid_indices]
        delta_fold_train = delta_train[train_indices]
        previous_fold_valid = previous_train[valid_indices]
        raw_fold_train = raw_train.iloc[train_indices]
        raw_fold_valid = raw_train.iloc[valid_indices]

        # Persistence baseline에는 학습 단계가 없고 과거 가격만 사용합니다.
        baseline_predictions = _clip_price_predictions(previous_fold_valid)
        baseline_metrics = evaluate_price_predictions(
            y_fold_valid,
            baseline_predictions,
            previous_fold_valid,
        )
        _append_result(
            fold_results_by_model["Persistence Baseline"],
            "Persistence Baseline",
            fold_number,
            {
                **baseline_metrics,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
            },
            {"prediction": "price_2024"},
            0.0,
        )

        print("기존 입력·기존 RandomForest 설정을 학습합니다.")
        old_model = make_price_pipeline(
            RandomForestRegressor(**LEGACY_RF_PARAMS),
            reference_date=DEFAULT_REFERENCE_DATE,
        )
        started = time.perf_counter()
        old_model.fit(raw_fold_train[RAW_INPUT_COLUMNS], y_fold_train)
        old_predictions = _clip_price_predictions(
            old_model.predict(raw_fold_valid[RAW_INPUT_COLUMNS])
        )
        elapsed = time.perf_counter() - started
        old_metrics = evaluate_price_predictions(
            y_fold_valid,
            old_predictions,
            previous_fold_valid,
        )
        _append_result(
            fold_results_by_model["기존 RF + 기존 입력"],
            "기존 RF + 기존 입력",
            fold_number,
            {**old_metrics, "precision": np.nan, "recall": np.nan, "f1": np.nan},
            LEGACY_RF_PARAMS,
            elapsed,
        )
        del old_model, old_predictions
        gc.collect()

        # 범주 사전과 중간값은 이 fold의 학습 행에서만 학습합니다.
        print("fold 전용 확장 인코더와 결측값 대체기를 fit합니다.")
        feature_encoder = FoldAwareCategoryEncoder().fit(
            expanded_rows.iloc[train_indices]
        )
        expanded_fold_train = feature_encoder.transform(
            expanded_rows.iloc[train_indices]
        )
        expanded_fold_valid = feature_encoder.transform(
            expanded_rows.iloc[valid_indices]
        )
        imputer = FoldMedianImputer().fit(expanded_fold_train)
        matrix_train = imputer.transform(expanded_fold_train)
        matrix_valid = imputer.transform(expanded_fold_valid)
        if not np.isfinite(matrix_train).all() or not np.isfinite(matrix_valid).all():
            raise ValueError("확장 특성 행렬에 유한하지 않은 값이 남아 있습니다.")
        if fold_number == 1:
            category_counts = [
                {
                    "fold": fold_number,
                    "major_tags": len(feature_encoder.tag_labels_),
                    "genres": len(feature_encoder.genre_labels_),
                    "categories": len(feature_encoder.category_labels_),
                    "frequent_developers": len(
                        feature_encoder.developer_frequencies_
                    ),
                    "frequent_publishers": len(
                        feature_encoder.publisher_frequencies_
                    ),
                    "numeric_features_before_missing_indicators": len(
                        feature_encoder.numeric_columns_
                    ),
                    "expanded_matrix_columns": matrix_train.shape[1],
                }
            ]
        else:
            category_counts.append(
                {
                    "fold": fold_number,
                    "major_tags": len(feature_encoder.tag_labels_),
                    "genres": len(feature_encoder.genre_labels_),
                    "categories": len(feature_encoder.category_labels_),
                    "frequent_developers": len(
                        feature_encoder.developer_frequencies_
                    ),
                    "frequent_publishers": len(
                        feature_encoder.publisher_frequencies_
                    ),
                    "numeric_features_before_missing_indicators": len(
                        feature_encoder.numeric_columns_
                    ),
                    "expanded_matrix_columns": matrix_train.shape[1],
                }
            )

        direct_models = [
            (
                "확장 RandomForest",
                RandomForestRegressor(**MODEL_CONFIGS["확장 RandomForest"]),
                MODEL_CONFIGS["확장 RandomForest"],
            ),
            (
                "확장 ExtraTrees",
                ExtraTreesRegressor(**MODEL_CONFIGS["확장 ExtraTrees"]),
                MODEL_CONFIGS["확장 ExtraTrees"],
            ),
            (
                "확장 HistGradientBoosting",
                HistGradientBoostingRegressor(
                    **MODEL_CONFIGS["확장 HistGradientBoosting"]
                ),
                MODEL_CONFIGS["확장 HistGradientBoosting"],
            ),
        ]
        for model_name, model, parameters in direct_models:
            print(f"{model_name} 학습·예측 중...")
            started = time.perf_counter()
            model.fit(matrix_train, y_fold_train)
            predictions = _clip_price_predictions(model.predict(matrix_valid))
            elapsed = time.perf_counter() - started
            metrics = evaluate_price_predictions(
                y_fold_valid,
                predictions,
                previous_fold_valid,
            )
            _append_result(
                fold_results_by_model[model_name],
                model_name,
                fold_number,
                {**metrics, "precision": np.nan, "recall": np.nan, "f1": np.nan},
                parameters,
                elapsed,
            )
            del model, predictions
            gc.collect()

        print("가격 변화량 ExtraTrees 학습·예측 중...")
        delta_model = ExtraTreesRegressor(
            **MODEL_CONFIGS["가격 변화량 ExtraTrees"]
        )
        started = time.perf_counter()
        delta_model.fit(matrix_train, delta_fold_train)
        predicted_delta = delta_model.predict(matrix_valid)
        delta_predictions = _clip_price_predictions(
            previous_fold_valid + predicted_delta
        )
        elapsed = time.perf_counter() - started
        delta_metrics = evaluate_price_predictions(
            y_fold_valid,
            delta_predictions,
            previous_fold_valid,
        )
        _append_result(
            fold_results_by_model["가격 변화량 ExtraTrees"],
            "가격 변화량 ExtraTrees",
            fold_number,
            {
                **delta_metrics,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
            },
            MODEL_CONFIGS["가격 변화량 ExtraTrees"],
            elapsed,
        )
        del delta_model, predicted_delta, delta_predictions
        gc.collect()

        print("변화 분류 + 변화량 회귀 2단계 모델 학습·예측 중...")
        two_stage_parameters = MODEL_CONFIGS["변화 분류 + 변화량 회귀"]
        classifier = RandomForestClassifier(
            **two_stage_parameters["classifier"]
        )
        regressor = ExtraTreesRegressor(
            **two_stage_parameters["regressor"]
        )
        changed_fold_train = delta_fold_train != 0
        changed_fold_valid = y_fold_valid != previous_fold_valid
        change_labels_train = changed_fold_train.astype(int)
        change_labels_valid = changed_fold_valid.astype(int)
        started = time.perf_counter()
        classifier.fit(matrix_train, change_labels_train)
        predicted_change_labels = classifier.predict(matrix_valid).astype(int)

        if changed_fold_train.any():
            regressor.fit(
                matrix_train[changed_fold_train],
                delta_fold_train[changed_fold_train],
            )
            predicted_deltas = regressor.predict(matrix_valid)
        else:
            # 학습 fold에 변화 사례가 전혀 없으면 변화량 0을 사용합니다.
            predicted_deltas = np.zeros(len(valid_indices), dtype=float)

        two_stage_delta = np.where(
            predicted_change_labels == 1,
            predicted_deltas,
            0.0,
        )
        two_stage_predictions = _clip_price_predictions(
            previous_fold_valid + two_stage_delta
        )
        elapsed = time.perf_counter() - started
        two_stage_metrics = evaluate_price_predictions(
            y_fold_valid,
            two_stage_predictions,
            previous_fold_valid,
        )
        two_stage_metrics.update(
            {
                "precision": float(
                    precision_score(
                        change_labels_valid,
                        predicted_change_labels,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        change_labels_valid,
                        predicted_change_labels,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        change_labels_valid,
                        predicted_change_labels,
                        zero_division=0,
                    )
                ),
            }
        )
        _append_result(
            fold_results_by_model["변화 분류 + 변화량 회귀"],
            "변화 분류 + 변화량 회귀",
            fold_number,
            two_stage_metrics,
            two_stage_parameters,
            elapsed,
        )
        del classifier, regressor, predicted_change_labels, predicted_deltas
        del two_stage_predictions, two_stage_delta
        del feature_encoder, expanded_fold_train, expanded_fold_valid
        del imputer, matrix_train, matrix_valid
        gc.collect()

    summary_rows = []
    for model_name in model_names:
        if model_name == "Persistence Baseline":
            parameters = {"prediction": "price_2024; no fitting"}
        elif model_name == "기존 RF + 기존 입력":
            parameters = LEGACY_RF_PARAMS
        else:
            parameters = MODEL_CONFIGS[model_name]
        summary_rows.append(
            _summary_row(
                model_name,
                fold_results_by_model[model_name],
                parameters,
            )
        )

    comparison_rows = [
        _fold_row(result)
        for model_name in model_names
        for result in fold_results_by_model[model_name]
    ]
    comparison_rows.extend(summary_rows)
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    best_row = max(summary_rows, key=lambda row: row["r2_mean"])
    best_params = {
        "selection_metric": "training-only 5-fold mean R2",
        "selected_model": best_row["model"],
        "selected_parameters": json.loads(best_row["parameters"]),
        "cross_validation_metrics": {
            metric: {
                "mean": best_row[f"{metric}_mean"],
                "std": best_row[f"{metric}_std"],
            }
            for metric in METRIC_NAMES
        },
        "r2_goal": R2_GOAL,
        "r2_goal_reached_in_cross_validation": bool(
            best_row["reaches_r2_goal"]
        ),
        "split": {
            "train_rows": split_summary["train_rows"],
            "holdout_rows": split_summary["holdout_rows"],
            "random_state": RANDOM_STATE,
            "appid_split_matches_reference": split_summary[
                "appid_split_matches"
            ],
            "holdout_used_for_model_selection_or_evaluation": False,
        },
        "all_regression_predictions_clipped_at_zero": True,
        "final_model_saved": False,
    }
    BEST_PARAMS_PATH.write_text(
        json.dumps(
            _json_safe(best_params),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    elapsed_total = time.perf_counter() - start_total
    report = _build_report(
        split_summary,
        fold_results_by_model,
        summary_rows,
        category_counts,
        elapsed_total,
    )
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    return comparison, best_params


def main():
    """확장 입력 모델 실험을 실행합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_experiments()


if __name__ == "__main__":
    main()
