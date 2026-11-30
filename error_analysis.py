"""학습 데이터의 out-of-fold 가격 예측 오차를 분석합니다."""

import gc
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from expanded_price_features import (
    EXTRA_INPUT_COLUMNS,
    FoldAwareCategoryEncoder,
    FoldMedianImputer,
    build_expanded_feature_frame,
)
from price_features import (
    DEFAULT_REFERENCE_DATE,
    RAW_INPUT_COLUMNS,
    make_price_pipeline,
    parse_string_list,
)
from train_expanded_price import (
    EXPECTED_HOLDOUT_ROWS,
    EXPECTED_TRAIN_ROWS,
    LEGACY_RF_PARAMS,
    MODEL_CONFIGS,
    N_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    assert_no_leakage,
    find_column,
    load_training_data,
    normalize_appid,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
ENSEMBLE_PARAMS_PATH = PROJECT_FOLDER / "ensemble_best_params.json"
ENSEMBLE_RESULT_PATH = PROJECT_FOLDER / "ensemble_result.txt"
REPORT_PATH = PROJECT_FOLDER / "error_analysis_result.txt"
GROUP_SUMMARY_PATH = PROJECT_FOLDER / "error_group_summary.csv"
OOF_PATH = PROJECT_FOLDER / "oof_price_predictions.csv"
LARGEST_ERRORS_PATH = PROJECT_FOLDER / "largest_price_errors.csv"

DELTA_ET_PARAMS = dict(MODEL_CONFIGS["가격 변화량 ExtraTrees"])
RF_WEIGHT = 0.5
DELTA_ET_WEIGHT = 0.5
MIN_COMPANY_GAMES = 20
LARGEST_ERROR_COUNT = 30
CONCENTRATION_RATES = (0.001, 0.01, 0.05, 0.10)
REFERENCE_DATE = pd.Timestamp(DEFAULT_REFERENCE_DATE)

MODEL_PREDICTION_COLUMNS = {
    "Persistence Baseline": "persistence_predicted_price",
    "기존 RandomForest": "random_forest_predicted_price",
    "가격 변화량 ExtraTrees": "delta_extra_trees_predicted_price",
    "기존 50:50 앙상블": "ensemble_predicted_price",
}

BASE_OOF_COLUMNS = [
    "appid",
    "game_name",
    "price_2024",
    "actual_price_2025",
    "persistence_predicted_price",
    "random_forest_predicted_price",
    "delta_extra_trees_predicted_price",
    "ensemble_predicted_price",
    "actual_price_change",
    "ensemble_predicted_price_change",
    "prediction_error",
    "absolute_error",
    "squared_error",
    "fold",
    "oof_protocol_signature",
]


def _sha256_appids(appids):
    """AppID 순서를 해시해 기존 학습 분할과 대조합니다."""
    content = "\n".join(str(appid) for appid in appids)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _sha256_json(value):
    """정렬된 JSON으로 모델 설정의 고정 서명을 만듭니다."""
    content = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _load_expected_split_hashes():
    """기존 앙상블 실험 기록에서 AppID 체크섬을 읽습니다."""
    report = ENSEMBLE_RESULT_PATH.read_text(encoding="utf-8")
    hashes = {}
    for key, label in (
        ("train_appid_sha256", "학습 AppID SHA-256"),
        ("holdout_appid_sha256", "holdout AppID SHA-256"),
    ):
        match = re.search(
            rf"{re.escape(label)}:\s*([0-9a-f]{{64}})",
            report,
        )
        if match is None:
            raise ValueError(f"기존 앙상블 결과에서 {label}을 찾지 못했습니다.")
        hashes[key] = match.group(1)
    return hashes


def _load_and_validate_configuration():
    """기존 50:50 비중·하이퍼파라미터·분할 설정을 검증합니다."""
    with ENSEMBLE_PARAMS_PATH.open("r", encoding="utf-8") as file:
        selected = json.load(file)

    components = selected.get("component_parameters", {})
    expected_rf = components.get("random_forest")
    expected_delta = components.get("delta_extra_trees")
    if selected.get("selected_rf_weight_percent") != 50:
        raise ValueError("기존 앙상블 RandomForest 비중이 50%가 아닙니다.")
    if selected.get("selected_delta_et_weight_percent") != 50:
        raise ValueError("기존 앙상블 ExtraTrees 비중이 50%가 아닙니다.")
    if selected.get("selected_model") != "RF 50% + 변화량 ExtraTrees 50%":
        raise ValueError("기존 앙상블 실험에서 선택한 모델 이름이 다릅니다.")
    if N_SPLITS != 5:
        raise ValueError("기존 실험과 같은 5-fold 설정이 아닙니다.")
    if expected_rf != LEGACY_RF_PARAMS:
        raise ValueError("RandomForest 설정이 기존 학습 실험과 다릅니다.")
    if expected_delta != DELTA_ET_PARAMS:
        raise ValueError("ExtraTrees 설정이 기존 학습 실험과 다릅니다.")

    split = selected.get("split", {})
    if (
        split.get("train_rows") != EXPECTED_TRAIN_ROWS
        or split.get("holdout_rows") != EXPECTED_HOLDOUT_ROWS
        or split.get("random_state") != RANDOM_STATE
        or split.get("appid_split_matches_reference") is not True
    ):
        raise ValueError("기존 앙상블 실험의 데이터 분할 설정이 예상과 다릅니다.")

    return selected, expected_rf, expected_delta


def _metadata_columns(headers, expected_names):
    """대소문자만 다른 CSV 열 이름도 실제 이름으로 찾아냅니다."""
    columns = {}
    for expected in expected_names:
        actual = find_column(headers, expected)
        if actual is None:
            raise KeyError(f"원본 CSV에 필요한 열이 없습니다: {expected}")
        columns[expected] = actual
    return columns


def _load_training_metadata(raw_train, y_train, split_summary, expected_hashes):
    """학습 split에 대응하는 이름·AppID와 사후 분석 그룹 변수를 가져옵니다."""
    may_headers = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_headers = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_columns = _metadata_columns(
        may_headers,
        [
            "appid",
            "name",
            "price",
            "release_date",
            "developers",
            "publishers",
            "genres",
            "num_reviews_total",
            "dlc_count",
        ],
    )
    march_columns = _metadata_columns(march_headers, ["appid", "price"])

    may_data = pd.read_csv(
        MAY_PATH,
        usecols=list(dict.fromkeys(may_columns.values())),
        low_memory=False,
    ).rename(
        columns={
            may_columns["appid"]: "appid",
            may_columns["name"]: "game_name",
            may_columns["price"]: "price_2024",
            may_columns["release_date"]: "release_date",
            may_columns["developers"]: "developers",
            may_columns["publishers"]: "publishers",
            may_columns["genres"]: "genres",
            may_columns["num_reviews_total"]: "num_reviews_total",
            may_columns["dlc_count"]: "dlc_count",
        }
    )
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=[march_columns["appid"], march_columns["price"]],
        low_memory=False,
    ).rename(
        columns={
            march_columns["appid"]: "appid",
            march_columns["price"]: "actual_price_2025",
        }
    )

    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])
    duplicate_counts = {
        "may": int(may_data["appid"].dropna().duplicated().sum()),
        "march": int(march_data["appid"].dropna().duplicated().sum()),
    }
    if any(duplicate_counts.values()):
        raise ValueError(f"AppID 중복으로 기존 split을 재현할 수 없습니다: {duplicate_counts}")

    may_data = may_data.loc[may_data["appid"].notna()].copy()
    march_data = march_data.loc[march_data["appid"].notna()].copy()
    joined = may_data.merge(
        march_data[["appid", "actual_price_2025"]],
        on="appid",
        how="inner",
        validate="one_to_one",
    )
    joined["price_2024"] = pd.to_numeric(
        joined["price_2024"],
        errors="coerce",
    )
    joined["actual_price_2025"] = pd.to_numeric(
        joined["actual_price_2025"],
        errors="coerce",
    )
    candidates = joined.loc[joined["price_2024"].gt(0)].copy()
    candidates = candidates.loc[
        candidates["actual_price_2025"].notna()
        & candidates["actual_price_2025"].ge(0)
    ].copy()

    if len(candidates) != split_summary["candidate_rows"]:
        raise ValueError("분석용 메타데이터의 학습 후보 수가 기존 결과와 다릅니다.")

    # 인덱스만 같은 random split으로 나누어 학습 행의 순서를 재현합니다.
    train_positions, _ = train_test_split(
        np.arange(len(candidates)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    training_metadata = candidates.iloc[train_positions].reset_index(drop=True)
    del joined, candidates, may_data, march_data

    actual_train_hash = _sha256_appids(training_metadata["appid"])
    if actual_train_hash != expected_hashes["train_appid_sha256"]:
        raise AssertionError("재현한 학습 AppID 순서가 기존 체크섬과 다릅니다.")
    if split_summary["train_appid_sha256"] != actual_train_hash:
        raise AssertionError("학습 데이터 로더와 메타데이터의 AppID 순서가 다릅니다.")
    if split_summary["holdout_appid_sha256"] != expected_hashes["holdout_appid_sha256"]:
        raise AssertionError("기존 holdout AppID 체크섬이 기록과 다릅니다.")
    if len(training_metadata) != EXPECTED_TRAIN_ROWS:
        raise AssertionError("분석용 학습 메타데이터의 행 수가 예상과 다릅니다.")

    base_prices = training_metadata["price_2024"].to_numpy(dtype=float)
    actual_prices = training_metadata["actual_price_2025"].to_numpy(dtype=float)
    if not np.allclose(
        base_prices,
        raw_train["price_2024"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("분석용 기준 가격이 모델 학습 입력 순서와 다릅니다.")
    if not np.allclose(
        actual_prices,
        np.asarray(y_train, dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("분석용 목표 가격이 학습 target 순서와 다릅니다.")
    return training_metadata, duplicate_counts


def _protocol_signature(train_appid_hash, rf_params, delta_params):
    """현재 OOF 설정을 나타내며 재사용 OOF 검증에 쓰는 서명입니다."""
    protocol = {
        "schema": "playworth-oof-error-analysis-v1",
        "train_appid_sha256": train_appid_hash,
        "input_columns": [*RAW_INPUT_COLUMNS, *EXTRA_INPUT_COLUMNS],
        "target": "price_2025",
        "folds": N_SPLITS,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "random_forest_weight": RF_WEIGHT,
        "delta_extra_trees_weight": DELTA_ET_WEIGHT,
        "random_forest_parameters": rf_params,
        "delta_extra_trees_parameters": delta_params,
    }
    return _sha256_json(protocol)


def _clip_prices(values, model_name):
    """가격 예측에서 무한값을 거부하고 음수는 0으로 제한합니다."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{model_name} 예측에 유한하지 않은 값이 있습니다.")
    return np.maximum(values, 0.0)


def _expected_fold_numbers(row_count):
    """각 학습 행에 해당하는 검증 fold 번호를 만듭니다."""
    fold_numbers = np.zeros(row_count, dtype=np.int8)
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(np.arange(row_count)),
        start=1,
    ):
        if np.any(fold_numbers[validation_indices] != 0):
            raise AssertionError("한 행에 둘 이상의 OOF fold가 지정되었습니다.")
        fold_numbers[validation_indices] = fold_number
    if not np.all(fold_numbers > 0):
        raise AssertionError("OOF fold 번호가 지정되지 않은 행이 있습니다.")
    counts = np.bincount(fold_numbers, minlength=N_SPLITS + 1)[1:]
    if counts.sum() != row_count or np.any(counts == 0):
        raise AssertionError("각 행이 정확히 한 번씩 검증 예측을 받지 않았습니다.")
    return fold_numbers


def _generate_oof_predictions(raw_train, y_train, metadata, fold_numbers):
    """각 fold의 학습 자료 안에서 전처리와 두 모델을 fit합니다."""
    print("확장 특성의 비학습형 변환을 준비합니다.")
    expanded_rows = build_expanded_feature_frame(raw_train)
    if len(expanded_rows) != len(raw_train):
        raise AssertionError("확장 특성 생성 중 행 수가 달라졌습니다.")
    assert_no_leakage(raw_train.columns)

    y_train = np.asarray(y_train, dtype=float)
    previous_prices = raw_train["price_2024"].to_numpy(dtype=float)
    delta_targets = y_train - previous_prices
    predictions = {
        "random_forest": np.full(len(raw_train), np.nan, dtype=float),
        "delta_extra_trees": np.full(len(raw_train), np.nan, dtype=float),
    }

    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for fold_number, (train_indices, validation_indices) in enumerate(
        splitter.split(raw_train),
        start=1,
    ):
        print(
            f"Fold {fold_number}/{N_SPLITS}: "
            f"학습 {len(train_indices):,}행, 검증 {len(validation_indices):,}행"
        )
        if np.any(fold_numbers[validation_indices] != fold_number):
            raise AssertionError("OOF 결과와 KFold 검증 행 번호가 다릅니다.")

        raw_fold_train = raw_train.iloc[train_indices]
        raw_fold_valid = raw_train.iloc[validation_indices]
        y_fold_train = y_train[train_indices]
        delta_fold_train = delta_targets[train_indices]

        print("  기존 입력 RandomForest 학습 및 검증 예측")
        rf_model = make_price_pipeline(
            RandomForestRegressor(**LEGACY_RF_PARAMS),
            reference_date=DEFAULT_REFERENCE_DATE,
        )
        rf_predictions = _clip_prices(
            rf_model.fit(
                raw_fold_train[RAW_INPUT_COLUMNS],
                y_fold_train,
            ).predict(raw_fold_valid[RAW_INPUT_COLUMNS]),
            "RandomForest",
        )

        print("  fold 전용 전처리와 변화량 ExtraTrees 학습 및 예측")
        fold_encoder = FoldAwareCategoryEncoder().fit(
            expanded_rows.iloc[train_indices]
        )
        encoded_train = fold_encoder.transform(
            expanded_rows.iloc[train_indices]
        )
        encoded_valid = fold_encoder.transform(
            expanded_rows.iloc[validation_indices]
        )
        fold_imputer = FoldMedianImputer().fit(encoded_train)
        matrix_train = fold_imputer.transform(encoded_train)
        matrix_valid = fold_imputer.transform(encoded_valid)
        if not np.isfinite(matrix_train).all() or not np.isfinite(matrix_valid).all():
            raise ValueError("fold 특성 행렬에 유한하지 않은 값이 있습니다.")

        delta_model = ExtraTreesRegressor(**DELTA_ET_PARAMS)
        delta_model.fit(matrix_train, delta_fold_train)
        predicted_delta = delta_model.predict(matrix_valid)
        delta_prices = _clip_prices(
            raw_fold_valid["price_2024"].to_numpy(dtype=float) + predicted_delta,
            "가격 변화량 ExtraTrees",
        )

        if (
            np.isfinite(predictions["random_forest"][validation_indices]).any()
            or np.isfinite(
                predictions["delta_extra_trees"][validation_indices]
            ).any()
        ):
            raise AssertionError("같은 행에 중복 OOF 예측을 기록하려고 합니다.")
        predictions["random_forest"][validation_indices] = rf_predictions
        predictions["delta_extra_trees"][validation_indices] = delta_prices

        del (
            rf_model,
            fold_encoder,
            fold_imputer,
            delta_model,
            encoded_train,
            encoded_valid,
            matrix_train,
            matrix_valid,
            rf_predictions,
            delta_prices,
            predicted_delta,
            raw_fold_train,
            raw_fold_valid,
        )
        gc.collect()

    for name, values in predictions.items():
        if not np.isfinite(values).all():
            raise AssertionError(f"{name} OOF 예측이 모두 채워지지 않았습니다.")

    predictions["persistence"] = _clip_prices(previous_prices, "Persistence Baseline")
    predictions["ensemble"] = _clip_prices(
        RF_WEIGHT * predictions["random_forest"]
        + DELTA_ET_WEIGHT * predictions["delta_extra_trees"],
        "50:50 앙상블",
    )
    return predictions


def _attach_error_columns(frame):
    """모델별 잔차·절대 오차·제곱 오차를 일관된 방향으로 계산합니다."""
    actual = frame["actual_price_2025"].to_numpy(dtype=float)
    for model_key, prediction_column in MODEL_PREDICTION_COLUMNS.items():
        prefix = {
            "Persistence Baseline": "persistence",
            "기존 RandomForest": "random_forest",
            "가격 변화량 ExtraTrees": "delta_extra_trees",
            "기존 50:50 앙상블": "ensemble",
        }[model_key]
        errors = frame[prediction_column].to_numpy(dtype=float) - actual
        frame[f"{prefix}_error"] = errors
        frame[f"{prefix}_absolute_error"] = np.abs(errors)
        frame[f"{prefix}_squared_error"] = np.square(errors)

    frame["actual_price_change"] = (
        frame["actual_price_2025"] - frame["price_2024"]
    )
    frame["ensemble_predicted_price_change"] = (
        frame["ensemble_predicted_price"] - frame["price_2024"]
    )
    frame["prediction_error"] = frame["ensemble_error"]
    frame["absolute_error"] = frame["ensemble_absolute_error"]
    frame["squared_error"] = frame["ensemble_squared_error"]
    return frame


def _make_oof_frame(metadata, predictions, fold_numbers, protocol_signature):
    """예측과 게임 식별·목표 정보를 저장할 OOF 표를 구성합니다."""
    frame = pd.DataFrame(
        {
            "appid": metadata["appid"].astype("string"),
            "game_name": metadata["game_name"].astype("string"),
            "price_2024": metadata["price_2024"].to_numpy(dtype=float),
            "actual_price_2025": metadata[
                "actual_price_2025"
            ].to_numpy(dtype=float),
            "persistence_predicted_price": predictions["persistence"],
            "random_forest_predicted_price": predictions["random_forest"],
            "delta_extra_trees_predicted_price": predictions[
                "delta_extra_trees"
            ],
            "ensemble_predicted_price": predictions["ensemble"],
            "fold": fold_numbers.astype(int),
            "oof_protocol_signature": protocol_signature,
        }
    )
    return _attach_error_columns(frame)


def _load_and_validate_existing_oof(
    metadata,
    raw_train,
    y_train,
    expected_folds,
    protocol_signature,
):
    """이미 저장된 OOF를 읽고 split·fold·모델 설정·목표값을 검증합니다."""
    cached = pd.read_csv(OOF_PATH, dtype={"appid": "string"})
    required = set(BASE_OOF_COLUMNS)
    missing = sorted(required - set(cached.columns))
    if missing:
        raise ValueError(
            f"기존 OOF 파일에 검증에 필요한 열이 없습니다: {missing}. "
            "파일을 덮어쓰지 않습니다."
        )
    if len(cached) != len(metadata):
        raise ValueError(
            "기존 OOF 행 수가 현재 학습 데이터와 다릅니다. 덮어쓰지 않습니다."
        )
    if not cached["oof_protocol_signature"].eq(protocol_signature).all():
        raise ValueError(
            "기존 OOF의 모델·fold·AppID split 설정이 일치하지 않습니다. "
            "파일을 덮어쓰지 않습니다."
        )
    if not cached["appid"].astype(str).equals(
        metadata["appid"].astype(str).reset_index(drop=True)
    ):
        raise ValueError(
            "기존 OOF의 AppID 순서가 현재 학습 split과 다릅니다. 덮어쓰지 않습니다."
        )
    if not cached["game_name"].astype(str).equals(
        metadata["game_name"].astype(str).reset_index(drop=True)
    ):
        raise ValueError("기존 OOF의 게임 이름이 현재 데이터와 다릅니다.")

    numeric_checks = {
        "price_2024": metadata["price_2024"].to_numpy(dtype=float),
        "actual_price_2025": np.asarray(y_train, dtype=float),
    }
    for column, expected_values in numeric_checks.items():
        observed = pd.to_numeric(cached[column], errors="coerce").to_numpy(
            dtype=float
        )
        if (
            not np.isfinite(observed).all()
            or not np.allclose(observed, expected_values, rtol=0.0, atol=1e-10)
        ):
            raise ValueError(f"기존 OOF의 {column}이 현재 학습 데이터와 다릅니다.")

    observed_folds = pd.to_numeric(cached["fold"], errors="coerce").to_numpy()
    if not np.array_equal(observed_folds, expected_folds):
        raise ValueError(
            "기존 OOF의 fold 지정이 현재 5-fold split과 다릅니다. "
            "파일을 덮어쓰지 않습니다."
        )

    for column in MODEL_PREDICTION_COLUMNS.values():
        values = pd.to_numeric(cached[column], errors="coerce").to_numpy(
            dtype=float
        )
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"기존 OOF의 {column} 값이 유효하지 않습니다.")
    rf_values = cached["random_forest_predicted_price"].to_numpy(dtype=float)
    delta_values = cached["delta_extra_trees_predicted_price"].to_numpy(
        dtype=float
    )
    ensemble_values = cached["ensemble_predicted_price"].to_numpy(dtype=float)
    if not np.allclose(
        ensemble_values,
        RF_WEIGHT * rf_values + DELTA_ET_WEIGHT * delta_values,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("기존 OOF의 앙상블 값이 50:50 결합 결과와 다릅니다.")
    if not np.allclose(
        cached["persistence_predicted_price"].to_numpy(dtype=float),
        raw_train["price_2024"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("기존 OOF의 Persistence 예측이 2024년 가격과 다릅니다.")

    cached = cached.reset_index(drop=True)
    _attach_error_columns(cached)
    print("기존 OOF 예측을 검증했습니다. 같은 fold 설정이므로 재사용합니다.")
    return cached


def _r2_value(actual, predicted):
    """분산이 없는 그룹에서는 R²를 계산하지 않습니다."""
    if len(actual) < 2:
        return np.nan, False, "표본 수가 2개 미만"
    if np.var(actual) == 0:
        return np.nan, False, "목표 가격 분산이 0"
    return float(r2_score(actual, predicted)), True, ""


def _model_metrics(subset, prediction_column, total_sse):
    """한 표본 그룹에서 회귀 지표와 전체 오차 기여도를 계산합니다."""
    actual = subset["actual_price_2025"].to_numpy(dtype=float)
    predicted = subset[prediction_column].to_numpy(dtype=float)
    if not len(actual):
        return {
            "n_games": 0,
            "r2": np.nan,
            "r2_interpretable": False,
            "r2_note": "표본 없음",
            "mae": np.nan,
            "rmse": np.nan,
            "squared_error_sum": 0.0,
            "squared_error_share_total": np.nan,
            "top_1pct_squared_error_share_within_group": np.nan,
            "actual_price_mean": np.nan,
            "actual_price_median": np.nan,
            "actual_price_std": np.nan,
            "actual_price_min": np.nan,
            "actual_price_max": np.nan,
            "base_price_mean": np.nan,
            "actual_price_change_mean": np.nan,
        }

    errors = predicted - actual
    squared_errors = np.square(errors)
    squared_error_sum = float(squared_errors.sum())
    r2, interpretable, note = _r2_value(actual, predicted)
    top_count = max(1, math.ceil(len(actual) * 0.01))
    top_indices = np.argsort(squared_errors, kind="stable")[-top_count:]
    group_top_sse = float(squared_errors[top_indices].sum())
    group_top_share = (
        group_top_sse / squared_error_sum if squared_error_sum > 0 else 0.0
    )
    return {
        "n_games": int(len(actual)),
        "r2": r2,
        "r2_interpretable": interpretable,
        "r2_note": note,
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "squared_error_sum": squared_error_sum,
        "squared_error_share_total": (
            squared_error_sum / total_sse if total_sse > 0 else np.nan
        ),
        "top_1pct_squared_error_share_within_group": float(group_top_share),
        "actual_price_mean": float(np.mean(actual)),
        "actual_price_median": float(np.median(actual)),
        "actual_price_std": float(np.std(actual)),
        "actual_price_min": float(np.min(actual)),
        "actual_price_max": float(np.max(actual)),
        "base_price_mean": float(subset["price_2024"].mean()),
        "actual_price_change_mean": float(
            subset["actual_price_change"].mean()
        ),
    }


def _single_value_groups(group_type, values, ordered_labels=None):
    """한 게임이 한 그룹에 속하는 분류의 행 위치를 만듭니다."""
    values = np.asarray(values, dtype=object)
    if ordered_labels is None:
        labels = sorted({str(value) for value in values})
    else:
        labels = list(ordered_labels)
    groups = {}
    for label in labels:
        groups[str(label)] = np.flatnonzero(values == label)
    return group_type, groups


def _multi_value_groups(group_type, values_by_row):
    """장르·회사처럼 한 게임이 여러 값에 속하는 분류를 만듭니다."""
    groups = {}
    for row_index, labels in enumerate(values_by_row):
        for label in set(labels):
            groups.setdefault(str(label), []).append(row_index)
    return group_type, {
        label: np.asarray(indices, dtype=int)
        for label, indices in sorted(groups.items())
    }


def _company_labels(values_by_row):
    """소속 게임 수가 적은 회사 이름을 하나의 희귀 그룹으로 묶습니다."""
    normalized_rows = [
        sorted({str(value).strip() for value in values if str(value).strip()})
        for values in values_by_row
    ]
    counts = Counter(
        value
        for row in normalized_rows
        for value in set(row)
    )
    grouped_rows = []
    for row in normalized_rows:
        if not row:
            grouped_rows.append(["미기록"])
            continue
        grouped_rows.append(
            [
                value if counts[value] >= MIN_COMPANY_GAMES else
                f"저빈도 회사(게임 {MIN_COMPANY_GAMES}개 미만)"
                for value in row
            ]
        )
    return grouped_rows, len(counts)


def _build_group_assignments(oof, metadata):
    """요청된 가격·변화·출시·회사·리뷰·장르 조건별 행 그룹을 구성합니다."""
    group_assignments = [
        ("전체", {"전체": np.arange(len(oof), dtype=int)})
    ]
    group_assignments.append(
        _single_value_groups(
            "fold",
            oof["fold"].to_numpy(dtype=int),
            ordered_labels=list(range(1, N_SPLITS + 1)),
        )
    )

    base_price = oof["price_2024"].to_numpy(dtype=float)
    price_bin_labels = [
        "(0, 5)",
        "[5, 10)",
        "[10, 20)",
        "[20, 40)",
        "[40, 60)",
        "[60, 100)",
        "[100, +inf)",
    ]
    price_bins = pd.cut(
        base_price,
        bins=[0, 5, 10, 20, 40, 60, 100, np.inf],
        labels=price_bin_labels,
        right=False,
    ).astype(object)
    group_assignments.append(
        _single_value_groups(
            "2024년 기준 가격 구간",
            price_bins,
            ordered_labels=price_bin_labels,
        )
    )

    actual_change = oof["actual_price_change"].to_numpy(dtype=float)
    directions = np.where(
        actual_change > 0,
        "상승",
        np.where(actual_change < 0, "하락", "유지"),
    )
    group_assignments.append(
        _single_value_groups(
            "실제 가격 변화 방향",
            directions,
            ordered_labels=["유지", "상승", "하락"],
        )
    )

    release_dates = pd.to_datetime(
        metadata["release_date"],
        errors="coerce",
    )
    days_since_release = (REFERENCE_DATE - release_dates).dt.days.to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    release_labels = np.full(len(oof), "날짜 없음/해석 불가", dtype=object)
    release_labels[days_since_release < 0] = "출시 예정(기준일 이후)"
    age_years = days_since_release / 365.25
    valid_age = np.isfinite(age_years) & (age_years >= 0)
    release_ranges = [
        (0, 1, "<1년"),
        (1, 3, "1~<3년"),
        (3, 5, "3~<5년"),
        (5, 10, "5~<10년"),
    ]
    for lower, upper, label in release_ranges:
        release_labels[valid_age & (age_years >= lower) & (age_years < upper)] = label
    release_labels[valid_age & (age_years >= 10)] = "10년 이상"
    group_assignments.append(
        _single_value_groups(
            "2024년 5월 기준 출시 경과 기간",
            release_labels,
            ordered_labels=[
                "출시 예정(기준일 이후)",
                "<1년",
                "1~<3년",
                "3~<5년",
                "5~<10년",
                "10년 이상",
                "날짜 없음/해석 불가",
            ],
        )
    )

    review_counts = pd.to_numeric(
        metadata["num_reviews_total"],
        errors="coerce",
    ).to_numpy(dtype=float)
    review_labels = np.full(len(oof), "0/미기록/유효하지 않음", dtype=object)
    review_labels[(review_counts >= 1) & (review_counts <= 10)] = "1~10"
    review_labels[(review_counts > 10) & (review_counts <= 100)] = "11~100"
    review_labels[(review_counts > 100) & (review_counts <= 1000)] = "101~1,000"
    review_labels[review_counts > 1000] = "1,001 이상"
    group_assignments.append(
        _single_value_groups(
            "2024년 총 리뷰 수",
            review_labels,
            ordered_labels=[
                "0/미기록/유효하지 않음",
                "1~10",
                "11~100",
                "101~1,000",
                "1,001 이상",
            ],
        )
    )

    dlc_counts = pd.to_numeric(metadata["dlc_count"], errors="coerce").to_numpy(
        dtype=float
    )
    dlc_labels = np.full(len(oof), "결측/유효하지 않음", dtype=object)
    dlc_labels[dlc_counts == 0] = "DLC 없음"
    dlc_labels[dlc_counts > 0] = "DLC 있음"
    group_assignments.append(
        _single_value_groups(
            "DLC 여부",
            dlc_labels,
            ordered_labels=["DLC 없음", "DLC 있음", "결측/유효하지 않음"],
        )
    )

    free_conversion = np.where(
        oof["actual_price_2025"].to_numpy(dtype=float) == 0,
        "무료 전환",
        "무료 전환 아님",
    )
    group_assignments.append(
        _single_value_groups(
            "2025년 무료 전환 여부(사후 분석)",
            free_conversion,
            ordered_labels=["무료 전환", "무료 전환 아님"],
        )
    )

    genre_rows = []
    for value in metadata["genres"]:
        labels, _ = parse_string_list(value)
        genre_rows.append(labels or ["장르 미기록"])
    group_assignments.append(_multi_value_groups("2024년 주요 장르", genre_rows))

    developer_rows = []
    publisher_rows = []
    for value in metadata["developers"]:
        labels, _ = parse_string_list(value)
        developer_rows.append(labels)
    for value in metadata["publishers"]:
        labels, _ = parse_string_list(value)
        publisher_rows.append(labels)
    developer_rows, developer_unique_count = _company_labels(developer_rows)
    publisher_rows, publisher_unique_count = _company_labels(publisher_rows)
    group_assignments.append(
        _multi_value_groups("개발사(20개 미만 빈도 통합)", developer_rows)
    )
    group_assignments.append(
        _multi_value_groups("배급사(20개 미만 빈도 통합)", publisher_rows)
    )

    return group_assignments, {
        "developer_unique_count": developer_unique_count,
        "publisher_unique_count": publisher_unique_count,
        "company_min_games": MIN_COMPANY_GAMES,
    }


def _build_group_summary(oof, group_assignments):
    """모든 그룹·모델의 성능과 전체 제곱 오차 기여도를 계산합니다."""
    overall_sse = {}
    for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
        errors = (
            oof[prediction_column].to_numpy(dtype=float)
            - oof["actual_price_2025"].to_numpy(dtype=float)
        )
        overall_sse[model_name] = float(np.square(errors).sum())

    records = []
    for group_type, groups in group_assignments:
        for group_value, row_indices in groups.items():
            subset = oof.iloc[row_indices]
            for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
                records.append(
                    {
                        "group_type": group_type,
                        "group_value": group_value,
                        "model": model_name,
                        **_model_metrics(
                            subset,
                            prediction_column,
                            overall_sse[model_name],
                        ),
                    }
                )
    return pd.DataFrame(records)


def _error_concentration(oof):
    """오차 상위 게임이 모델별 전체 제곱 오차에서 차지하는 비율을 계산합니다."""
    total_games = len(oof)
    records = []
    actual = oof["actual_price_2025"].to_numpy(dtype=float)
    for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
        squared_errors = np.square(
            oof[prediction_column].to_numpy(dtype=float) - actual
        )
        total_sse = float(squared_errors.sum())
        ranked_indices = np.argsort(-squared_errors, kind="stable")
        for rate in CONCENTRATION_RATES:
            top_count = max(1, math.ceil(total_games * rate))
            top_sse = float(squared_errors[ranked_indices[:top_count]].sum())
            records.append(
                {
                    "group_type": "오차 상위 집중도",
                    "group_value": f"상위 {rate * 100:g}%",
                    "model": model_name,
                    "n_games": top_count,
                    "r2": np.nan,
                    "r2_interpretable": False,
                    "r2_note": "오차 집중도 항목",
                    "mae": np.nan,
                    "rmse": np.nan,
                    "squared_error_sum": top_sse,
                    "squared_error_share_total": (
                        top_sse / total_sse if total_sse > 0 else np.nan
                    ),
                    "top_1pct_squared_error_share_within_group": np.nan,
                    "actual_price_mean": np.nan,
                    "actual_price_median": np.nan,
                    "actual_price_std": np.nan,
                    "actual_price_min": np.nan,
                    "actual_price_max": np.nan,
                    "base_price_mean": np.nan,
                    "actual_price_change_mean": np.nan,
                }
            )
    return pd.DataFrame(records)


def _model_error_correlations(oof):
    """동일한 OOF 행에서 네 모델의 잔차 Pearson 상관행렬을 만듭니다."""
    error_columns = {}
    for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
        error_columns[model_name] = (
            oof[prediction_column].to_numpy(dtype=float)
            - oof["actual_price_2025"].to_numpy(dtype=float)
        )
    return pd.DataFrame(error_columns).corr(method="pearson")


def _summary_metrics(oof):
    """전체 OOF 성능과 각 fold별 성능을 계산합니다."""
    actual = oof["actual_price_2025"].to_numpy(dtype=float)
    total_metrics = {}
    for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
        predicted = oof[prediction_column].to_numpy(dtype=float)
        r2, valid, note = _r2_value(actual, predicted)
        total_metrics[model_name] = {
            "n_games": len(actual),
            "r2": r2,
            "r2_interpretable": valid,
            "r2_note": note,
            "mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "squared_error_sum": float(np.square(predicted - actual).sum()),
        }

    fold_metrics = {}
    for fold_number in range(1, N_SPLITS + 1):
        fold_rows = oof.loc[oof["fold"].eq(fold_number)]
        fold_metrics[fold_number] = {}
        for model_name, prediction_column in MODEL_PREDICTION_COLUMNS.items():
            actual_fold = fold_rows["actual_price_2025"].to_numpy(dtype=float)
            predicted_fold = fold_rows[prediction_column].to_numpy(dtype=float)
            r2, valid, note = _r2_value(actual_fold, predicted_fold)
            fold_metrics[fold_number][model_name] = {
                "n_games": len(actual_fold),
                "r2": r2,
                "r2_interpretable": valid,
                "r2_note": note,
                "mae": float(mean_absolute_error(actual_fold, predicted_fold)),
                "rmse": float(np.sqrt(mean_squared_error(actual_fold, predicted_fold))),
                "squared_error_sum": float(
                    np.square(predicted_fold - actual_fold).sum()
                ),
                "actual_price_mean": float(np.mean(actual_fold)),
                "actual_price_median": float(np.median(actual_fold)),
                "actual_price_std": float(np.std(actual_fold)),
                "actual_price_min": float(np.min(actual_fold)),
                "actual_price_max": float(np.max(actual_fold)),
            }
    return total_metrics, fold_metrics


def _top_error_table(oof, ranking_basis):
    """앙상블 절대 오차 또는 제곱 오차 상위 30개를 만듭니다."""
    if ranking_basis == "절대 오차":
        sort_column = "absolute_error"
    else:
        sort_column = "squared_error"
    ranked = oof.sort_values(
        [sort_column, "appid"],
        ascending=[False, True],
        kind="stable",
    ).head(LARGEST_ERROR_COUNT)
    output = ranked.copy()
    output.insert(0, "ranking_basis", ranking_basis)
    output.insert(1, "rank", np.arange(1, len(output) + 1))
    return output


def _write_new_file(path, writer):
    """새 파일만 단독 생성하고 기존 결과는 덮어쓰지 않습니다."""
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer(file)


def _format_number(value, digits=6):
    """보고서의 결측·비유한 값과 실수를 읽기 쉽게 표시합니다."""
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:.{digits}f}"


def _format_group_table(group_summary, group_type, models=None):
    """보고서에 간결한 그룹별 핵심 지표를 표 형태로 씁니다."""
    selected = group_summary.loc[group_summary["group_type"].eq(group_type)].copy()
    if models is not None:
        selected = selected.loc[selected["model"].isin(models)]
    if selected.empty:
        return ["(해당 그룹 데이터 없음)"]

    lines = [
        "그룹 | 모델 | 수 | R² | MAE | RMSE | 전체 SSE 기여율 | R² 참고"
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"{row['group_value']} | {row['model']} | {int(row['n_games'])} | "
            f"{_format_number(row['r2'])} | {_format_number(row['mae'])} | "
            f"{_format_number(row['rmse'])} | "
            f"{_format_number(row['squared_error_share_total'] * 100, 2)}% | "
            f"{row['r2_note'] or '정상'}"
        )
    return lines


def _best_model_by_group(group_summary, group_type, minimum_count=30):
    """각 그룹에서 OOF MAE가 가장 낮은 모델을 사후 비교용으로 요약합니다."""
    selected = group_summary.loc[
        group_summary["group_type"].eq(group_type)
        & group_summary["n_games"].ge(minimum_count)
    ].copy()
    if selected.empty:
        return []
    selected = selected.sort_values(
        ["group_value", "mae", "model"],
        kind="stable",
    )
    selected = selected.groupby("group_value", as_index=False).first()
    lines = []
    for _, row in selected.iterrows():
        lines.append(
            f"- {row['group_value']} (n={int(row['n_games'])}): "
            f"{row['model']}가 OOF MAE 최저 "
            f"({_format_number(row['mae'])})"
        )
    return lines


def _build_report(
    raw_train,
    y_train,
    split_summary,
    duplicate_counts,
    config,
    protocol_signature,
    oof,
    group_summary,
    error_concentration,
    correlations,
    total_metrics,
    fold_metrics,
    company_summary,
    elapsed_seconds,
):
    """실제 계산 결과와 분석 한계를 한국어 보고서로 정리합니다."""
    lines = [
        "PlayWorth 학습 데이터 OOF 예측 오차 분석",
        "=" * 78,
        "",
        "분석 범위 및 누출 방지",
        f"- 기존 학습 데이터: {len(raw_train):,}행",
        f"- 기존 holdout: {split_summary['holdout_rows']:,}행 "
        "(정답·예측·오차 지표는 분석하지 않음)",
        f"- random_state={RANDOM_STATE}, "
        f"KFold(n_splits={N_SPLITS}, shuffle=True)",
        "- 2025년 가격은 학습 목표로만 사용하고 모델 입력에는 포함하지 않았습니다.",
        "- 기존 AppID split의 행 수와 학습·holdout AppID 체크섬을 확인했습니다.",
        f"- 학습 AppID SHA-256: {split_summary['train_appid_sha256']}",
        f"- holdout AppID SHA-256(분할 확인용 식별자만): "
        f"{split_summary['holdout_appid_sha256']}",
        f"- 2024년 중복 AppID: {duplicate_counts['may']}, "
        f"2025년 중복 AppID: {duplicate_counts['march']}",
        "- holdout은 과거 평가에 이미 사용되었으며 새로운 독립 시험 데이터가 아닙니다.",
        "- 저장된 전체 학습 모델의 학습 데이터 예측은 사용하지 않았습니다.",
        "- OOF 예측은 매 fold의 학습 행에만 전처리기와 모델을 fit해 생성했습니다.",
        "- 결과 그룹의 실제 가격 변화 방향·무료 전환 여부는 사후 설명에만 사용했습니다.",
        "",
        "OOF 및 모델 설정",
        f"- OOF 행: {len(oof):,}, 검증 예측 횟수: "
        f"{int(oof['fold'].value_counts().sum()):,}",
        f"- fold별 행 수: {oof['fold'].value_counts().sort_index().to_dict()}",
        f"- OOF 재사용/신규 생성 프로토콜 서명: {protocol_signature}",
        f"- RandomForest 파라미터: {config['random_forest']}",
        f"- 변화량 ExtraTrees 파라미터: {config['delta_extra_trees']}",
        f"- 가격 예측 결합: RF {RF_WEIGHT:.0%} + "
        f"변화량 ExtraTrees {DELTA_ET_WEIGHT:.0%}",
        "",
        "전체 학습 데이터 OOF 성능 (가격 단위)",
        "이 표는 OOF 예측을 합친 pooled 지표입니다. fold별 평균과 구분합니다.",
        "모델 | n | OOF R² | OOF MAE | OOF RMSE | OOF 제곱 오차 합",
    ]
    for model_name, metrics in total_metrics.items():
        lines.append(
            f"{model_name} | {metrics['n_games']:,} | "
            f"{_format_number(metrics['r2'])} | "
            f"{_format_number(metrics['mae'])} | "
            f"{_format_number(metrics['rmse'])} | "
            f"{metrics['squared_error_sum']:.6f}"
        )

    selected_cv = config["selected_cross_validation_metrics"]
    ensemble_fold_r2 = [
        fold_metrics[fold]["기존 50:50 앙상블"]["r2"]
        for fold in fold_metrics
    ]
    ensemble_fold_mae = [
        fold_metrics[fold]["기존 50:50 앙상블"]["mae"]
        for fold in fold_metrics
    ]
    ensemble_fold_rmse = [
        fold_metrics[fold]["기존 50:50 앙상블"]["rmse"]
        for fold in fold_metrics
    ]
    lines.extend(
        [
            "",
            "기존 기록과 50:50 앙상블 fold 평균 비교",
            (
                "기존 ensemble_best_params.json CV R² 평균: "
                f"{_format_number(selected_cv['r2']['mean'])}; "
                "이번 재현 fold R² 평균: "
                f"{_format_number(np.mean(ensemble_fold_r2))}"
            ),
            (
                "이번 재현 fold MAE 평균: "
                f"{_format_number(np.mean(ensemble_fold_mae))}; "
                "RMSE 평균: "
                f"{_format_number(np.mean(ensemble_fold_rmse))}"
            ),
            (
                "기존 CV 점수와의 차이는 fold별 개별 수치와 함께 해석해야 하며, "
                "pooled OOF R²를 기존 fold 평균 R²와 혼동하지 않습니다."
            ),
            "",
            "모델별 OOF 잔차 상관관계 (Pearson)",
            correlations.to_string(float_format=lambda value: f"{value:.6f}"),
            "",
            "오차 집중도: 절대 오차 상위 게임의 전체 제곱 오차 비율",
            "상위 비율은 OOF 전체 게임 수에 올림(ceil)을 적용했습니다.",
        ]
    )
    for _, row in error_concentration.iterrows():
        lines.append(
            f"- {row['model']} / {row['group_value']}: "
            f"{int(row['n_games']):,}개, "
            f"전체 SSE의 {_format_number(row['squared_error_share_total'] * 100, 2)}%"
        )

    lines.extend(["", "Fold별 목표 가격 분포·성능·SSE 집중도"])
    for fold_number, models in fold_metrics.items():
        fold_rows = oof.loc[oof["fold"].eq(fold_number)]
        actual = fold_rows["actual_price_2025"]
        lines.append(
            f"Fold {fold_number}: n={len(fold_rows):,}, "
            f"목표 평균={actual.mean():.4f}, 중앙값={actual.median():.4f}, "
            f"표준편차={actual.std(ddof=0):.4f}, "
            f"최소={actual.min():.4f}, 최대={actual.max():.4f}"
        )
        for model_name, metrics in models.items():
            share = (
                metrics["squared_error_sum"]
                / total_metrics[model_name]["squared_error_sum"]
                if total_metrics[model_name]["squared_error_sum"] > 0
                else np.nan
            )
            group_row = group_summary.loc[
                group_summary["group_type"].eq("fold")
                & group_summary["group_value"].eq(str(fold_number))
                & group_summary["model"].eq(model_name)
            ]
            top_share = (
                group_row.iloc[0]["top_1pct_squared_error_share_within_group"]
                if not group_row.empty
                else np.nan
            )
            lines.append(
                f"  {model_name}: R²={_format_number(metrics['r2'])}, "
                f"MAE={_format_number(metrics['mae'])}, "
                f"RMSE={_format_number(metrics['rmse'])}, "
                f"전체 SSE 기여={_format_number(share * 100, 2)}%, "
                f"fold 내 상위 1% SSE={_format_number(top_share * 100, 2)}%"
            )

    lines.extend(
        [
            "",
            "기준 가격 구간별 성능 (각 구간에 속한 게임 수와 전체 SSE 기여율)",
            *_format_group_table(group_summary, "2024년 기준 가격 구간"),
            "",
            "실제 가격 변화 방향별 성능",
            *_format_group_table(group_summary, "실제 가격 변화 방향"),
            "",
            "출시 경과 기간별 성능",
            *_format_group_table(
                group_summary,
                "2024년 5월 기준 출시 경과 기간",
            ),
            "",
            "리뷰 수·DLC·무료 전환별 성능",
            *_format_group_table(group_summary, "2024년 총 리뷰 수"),
            *_format_group_table(group_summary, "DLC 여부"),
            *_format_group_table(
                group_summary,
                "2025년 무료 전환 여부(사후 분석)",
            ),
            "",
            "주요 장르별 성능 (게임은 여러 장르 그룹에 중복 포함될 수 있음)",
            *_format_group_table(group_summary, "2024년 주요 장르"),
            "",
            "그룹별 OOF MAE 최저 모델 (기술 통계이며 별도 모델 선택에 사용하지 않음)",
        ]
    )
    for group_type in (
        "2024년 기준 가격 구간",
        "실제 가격 변화 방향",
        "2024년 5월 기준 출시 경과 기간",
        "2024년 총 리뷰 수",
        "DLC 여부",
        "2025년 무료 전환 여부(사후 분석)",
        "2024년 주요 장르",
    ):
        lines.append(f"[{group_type}]")
        lines.extend(_best_model_by_group(group_summary, group_type))

    lines.extend(
        [
            "",
            "개발사·배급사 그룹 (20개 미만 출현 회사는 저빈도 그룹으로 통합)",
            f"- 학습 데이터 고유 개발사 수: {company_summary['developer_unique_count']:,}",
            f"- 학습 데이터 고유 배급사 수: {company_summary['publisher_unique_count']:,}",
            "- 한 게임에 여러 회사가 있으면 각 회사 그룹에 포함되므로 기여율 합이 100%를 넘을 수 있습니다.",
        ]
    )
    for group_type in (
        "개발사(20개 미만 빈도 통합)",
        "배급사(20개 미만 빈도 통합)",
    ):
        company_rows = group_summary.loc[
            group_summary["group_type"].eq(group_type)
            & group_summary["model"].eq("기존 50:50 앙상블")
        ]
        lines.append(f"[{group_type}: 표본 수 상위]")
        for _, row in company_rows.nlargest(10, "n_games").iterrows():
            lines.append(
                f"- {row['group_value']} (n={int(row['n_games'])}): "
                f"MAE={_format_number(row['mae'])}, "
                f"RMSE={_format_number(row['rmse'])}, "
                f"SSE 기여={_format_number(row['squared_error_share_total'] * 100, 2)}%"
            )
        lines.append(f"[{group_type}: 표본 20개 이상 중 SSE 기여율 상위]")
        for _, row in company_rows.loc[
            company_rows["n_games"].ge(MIN_COMPANY_GAMES)
        ].nlargest(10, "squared_error_share_total").iterrows():
            lines.append(
                f"- {row['group_value']} (n={int(row['n_games'])}): "
                f"MAE={_format_number(row['mae'])}, "
                f"SSE 기여={_format_number(row['squared_error_share_total'] * 100, 2)}%"
            )

    ensemble_sse = total_metrics["기존 50:50 앙상블"]["squared_error_sum"]
    price_groups = group_summary.loc[
        group_summary["group_type"].eq("2024년 기준 가격 구간")
        & group_summary["model"].eq("기존 50:50 앙상블")
        & group_summary["n_games"].gt(0)
    ].copy()
    if ensemble_sse > 0 and not price_groups.empty:
        price_groups["sample_share"] = price_groups["n_games"] / len(oof)
        price_groups["contribution_lift"] = (
            price_groups["squared_error_share_total"]
            / price_groups["sample_share"]
        )
        max_lift = price_groups.sort_values(
            "contribution_lift",
            ascending=False,
        ).iloc[0]
        high_price_group = price_groups.loc[
            price_groups["group_value"].eq("[100, +inf)")
        ]
        lines.extend(
            [
                "",
                "고가·가격 급변 게임의 성능 영향",
                (
                    f"- 2024년 가격 구간 중 표본 비율 대비 SSE 기여율이 가장 큰 구간: "
                    f"{max_lift['group_value']} (기여율/표본비 "
                    f"{_format_number(max_lift['contribution_lift'], 2)}배)"
                ),
            ]
        )
        if not high_price_group.empty:
            row = high_price_group.iloc[0]
            lines.append(
                f"- 기준 가격 100 이상: n={int(row['n_games'])}, "
                f"평균 절대 오차={_format_number(row['mae'])}, "
                f"SSE 기여={_format_number(row['squared_error_share_total'] * 100, 2)}%"
            )
    top_actual_move = oof.loc[
        oof["actual_price_change"].abs().idxmax()
    ]
    lines.extend(
        [
            (
                f"- 학습 OOF 대상에서 절대 가격 변화량 최대 사례: "
                f"{top_actual_move['game_name']} (AppID {top_actual_move['appid']}), "
                f"{top_actual_move['price_2024']:.2f} → "
                f"{top_actual_move['actual_price_2025']:.2f} "
                f"(변화 {top_actual_move['actual_price_change']:+.2f}, "
                f"앙상블 절대 오차 "
                f"{top_actual_move['absolute_error']:.2f})"
            ),
            "- 이상치 의심 행은 삭제하거나 수정하지 않았습니다.",
            "",
            "절대 오차 상위 게임 30개",
            "순위 | AppID | 게임 | 2024 기준 | 2025 실제 | 앙상블 예측 | 오차 | 실제 변화",
        ]
    )
    for rank, (_, row) in enumerate(
        oof.sort_values(
            ["absolute_error", "appid"],
            ascending=[False, True],
            kind="stable",
        ).head(LARGEST_ERROR_COUNT).iterrows(),
        start=1,
    ):
        lines.append(
            f"{rank} | {row['appid']} | {row['game_name']} | "
            f"{row['price_2024']:.2f} | {row['actual_price_2025']:.2f} | "
            f"{row['ensemble_predicted_price']:.2f} | "
            f"{row['prediction_error']:+.2f} | "
            f"{row['actual_price_change']:+.2f}"
        )
    lines.extend(
        [
            "",
            "제곱 오차 상위 게임 30개",
            "순위 | AppID | 게임 | 2024 기준 | 2025 실제 | 앙상블 예측 | 제곱 오차",
        ]
    )
    for rank, (_, row) in enumerate(
        oof.sort_values(
            ["squared_error", "appid"],
            ascending=[False, True],
            kind="stable",
        ).head(LARGEST_ERROR_COUNT).iterrows(),
        start=1,
    ):
        lines.append(
            f"{rank} | {row['appid']} | {row['game_name']} | "
            f"{row['price_2024']:.2f} | {row['actual_price_2025']:.2f} | "
            f"{row['ensemble_predicted_price']:.2f} | {row['squared_error']:.4f}"
        )

    lines.extend(
        [
            "",
            "해석 한계",
            "- 그룹 표본이 2개 미만이거나 실제 목표 가격 분산이 0이면 R²는 N/A로 기록했습니다.",
            "- 개발사·배급사·장르는 복수 소속 그룹이므로 이 그룹들의 SSE 기여율은 서로 겹칩니다.",
            "- 실제 변화 방향과 무료 전환은 예측 후 그룹 분석에만 사용했습니다.",
            "- OOF 결과는 학습 데이터의 교차검증 진단이며 신규 독립 시험 성능이 아닙니다.",
            "",
            "기존 시도와 추가 개선 방향",
            (
                "- 이미 시도: Persistence, 기존 입력 RandomForest, 확장 RandomForest/"
                "ExtraTrees/HistGradientBoosting, 가격 변화량 ExtraTrees, "
                "변화 분류 후 변화량 회귀, 50:50 앙상블."
            ),
            (
                "- 변화 분류+변화량 회귀는 기존 5-fold 평균 recall이 "
                "0.056661, R²가 0.615775로 기록되어 있습니다. "
                "따라서 단순 hard gate를 반복하기보다 확률형 soft gate를 "
                "실험할 근거가 있습니다."
            ),
            (
                "- 개발사·배급사는 고유 범주가 많은 입력입니다. 현재 모델은 "
                "fold별 빈도 인코딩을 사용하므로, CatBoost 범주 처리 비교는 "
                "타당한 신규 가설이지만 개선을 보장하지 않습니다."
            ),
            (
                "- LightGBM은 이번 분석과 기존 비교 기록에서 학습하지 않았습니다. "
                "추가 설치나 학습은 하지 않았으며, 같은 fold·같은 OOF 행으로 "
                "벤치마크할 후보입니다."
            ),
            (
                "- soft gating은 2024년 입력에서 가격 유지 확률을 추정하고 "
                "그 확률과 조건부 변화량 예측을 결합할 수 있습니다. "
                "gate·회귀기·임계 설정은 fold 내부에서 학습해야 하며, "
                "실제 2025년 변화 방향을 입력으로 사용하면 안 됩니다."
            ),
            (
                "- 입력 특성 기반 앙상블은 두 구성 모델의 OOF 잔차 상관과 "
                "그룹별 우열을 참고해 탐색할 수 있습니다. 가중치 학습은 "
                "nested CV 또는 별도 meta-fold로 분리해 OOF 평가 낙관 편향을 막아야 합니다."
            ),
            (
                "- 고가·급변 그룹이 SSE를 지배하는 경우에도 행을 삭제하지 않습니다. "
                "원가격 단위의 가중 손실·강건 손실·가격 변화량 분포 모델을 "
                "검토하되, 최종 지표는 동일 OOF 조건의 실제 가격 단위로 비교해야 합니다."
            ),
            "- 이번 단계에서는 새 알고리즘 학습·라이브러리 설치·holdout 성능 평가를 수행하지 않았습니다.",
            "",
            "저장 결과",
            f"- {OOF_PATH.name}: 학습 데이터의 OOF 예측 및 게임별 오차",
            f"- {GROUP_SUMMARY_PATH.name}: 전체·fold·그룹별 성능과 SSE 기여도",
            f"- {LARGEST_ERRORS_PATH.name}: 절대 오차/제곱 오차 상위 각 30개",
            f"- {REPORT_PATH.name}: 분석 방법과 계산 결과",
            f"- 전체 분석 경과 시간: {elapsed_seconds:.1f}초",
        ]
    )
    return "\n".join(lines)


def _check_output_paths():
    """기존 결과를 덮어쓰지 않도록 충돌을 실행 전에 확인합니다."""
    protected_paths = [REPORT_PATH, GROUP_SUMMARY_PATH, LARGEST_ERRORS_PATH]
    existing = [path for path in protected_paths if path.exists()]
    if existing and not OOF_PATH.exists():
        raise FileExistsError(
            "기존 분석 결과는 덮어쓰지 않습니다. 다른 경로로 이동하거나 "
            "별도 사본을 만든 뒤 다시 실행해 주세요: "
            + ", ".join(path.name for path in existing)
        )
    return existing


def run_analysis():
    """기존 학습 데이터의 OOF 오차를 분석하고 지정 파일만 생성합니다."""
    existing_result_paths = _check_output_paths()
    start_time = time.perf_counter()
    config, rf_params, delta_params = _load_and_validate_configuration()
    expected_hashes = _load_expected_split_hashes()

    print("기존 학습 데이터 split과 AppID 체크섬을 검증합니다.")
    raw_train, y_train_series, split_summary = load_training_data()
    if (
        len(raw_train) != EXPECTED_TRAIN_ROWS
        or split_summary["holdout_rows"] != EXPECTED_HOLDOUT_ROWS
        or split_summary["appid_split_matches"] is not True
    ):
        raise AssertionError("기존 학습/holdout split을 재현하지 못했습니다.")
    for key, expected_value in expected_hashes.items():
        if split_summary[key] != expected_value:
            raise AssertionError(f"기존 AppID 체크섬과 다릅니다: {key}")
    assert_no_leakage(raw_train.columns)
    if set(raw_train.columns) != set([*RAW_INPUT_COLUMNS, *EXTRA_INPUT_COLUMNS]):
        raise AssertionError("모델 입력 열 구성이 기존 28개 열과 다릅니다.")

    y_train = y_train_series.to_numpy(dtype=float)
    print("학습 행과 일치하는 게임명·AppID 및 사후 그룹 변수를 정렬합니다.")
    metadata, duplicate_counts = _load_training_metadata(
        raw_train,
        y_train,
        split_summary,
        expected_hashes,
    )
    train_hash = split_summary["train_appid_sha256"]
    protocol_signature = _protocol_signature(train_hash, rf_params, delta_params)
    fold_numbers = _expected_fold_numbers(len(raw_train))

    if OOF_PATH.exists():
        oof = _load_and_validate_existing_oof(
            metadata,
            raw_train,
            y_train,
            fold_numbers,
            protocol_signature,
        )
        reused_oof = True
    else:
        print("저장된 OOF가 없어 동일한 5-fold 모델 설정으로 새 예측을 만듭니다.")
        predictions = _generate_oof_predictions(
            raw_train,
            y_train,
            metadata,
            fold_numbers,
        )
        oof = _make_oof_frame(
            metadata,
            predictions,
            fold_numbers,
            protocol_signature,
        )
        reused_oof = False

    if oof["appid"].nunique() != EXPECTED_TRAIN_ROWS:
        raise AssertionError("학습 행별 AppID가 고유하지 않습니다.")
    if not oof["fold"].value_counts().sum() == EXPECTED_TRAIN_ROWS:
        raise AssertionError("OOF fold 표본 수 합이 학습 행 수와 다릅니다.")
    if not np.isfinite(oof["ensemble_predicted_price"]).all():
        raise AssertionError("앙상블 OOF 예측에 유효하지 않은 값이 있습니다.")

    if existing_result_paths:
        if len(existing_result_paths) != 3:
            raise FileExistsError(
                "OOF는 검증했지만 일부 결과 파일이 이미 있어 덮어쓰지 않습니다: "
                + ", ".join(path.name for path in existing_result_paths)
            )
        print("기존 OOF와 모든 분석 결과 파일을 확인했습니다. 덮어쓰지 않습니다.")
        return (
            oof,
            pd.read_csv(GROUP_SUMMARY_PATH),
            pd.read_csv(LARGEST_ERRORS_PATH),
        )

    print("모델별 OOF 지표와 잔차 상관관계를 계산합니다.")
    total_metrics, fold_metrics = _summary_metrics(oof)
    correlations = _model_error_correlations(oof)
    concentration = _error_concentration(oof)
    print("가격·변화 방향·출시·회사·리뷰·장르 그룹을 분석합니다.")
    group_assignments, company_summary = _build_group_assignments(oof, metadata)
    group_summary = _build_group_summary(oof, group_assignments)
    concentration_rows = _error_concentration(oof)
    group_summary = pd.concat(
        [group_summary, concentration_rows],
        ignore_index=True,
    )
    largest_errors = pd.concat(
        [
            _top_error_table(oof, "절대 오차"),
            _top_error_table(oof, "제곱 오차"),
        ],
        ignore_index=True,
    )
    elapsed_seconds = time.perf_counter() - start_time
    report = _build_report(
        raw_train,
        y_train,
        split_summary,
        duplicate_counts,
        {
            "random_forest": rf_params,
            "delta_extra_trees": delta_params,
            "selected_cross_validation_metrics": config[
                "selected_cross_validation_metrics"
            ],
        },
        protocol_signature,
        oof,
        group_summary,
        concentration,
        correlations,
        total_metrics,
        fold_metrics,
        company_summary,
        elapsed_seconds,
    )

    if not reused_oof:
        print(f"OOF 예측을 {OOF_PATH.name}에 저장합니다.")
        _write_new_file(
            OOF_PATH,
            lambda file: oof.to_csv(file, index=False),
        )
    print(f"그룹 요약을 {GROUP_SUMMARY_PATH.name}에 저장합니다.")
    _write_new_file(
        GROUP_SUMMARY_PATH,
        lambda file: group_summary.to_csv(file, index=False),
    )
    print(f"상위 오차 목록을 {LARGEST_ERRORS_PATH.name}에 저장합니다.")
    _write_new_file(
        LARGEST_ERRORS_PATH,
        lambda file: largest_errors.to_csv(file, index=False),
    )
    _write_new_file(REPORT_PATH, lambda file: file.write(report))

    print("\n" + report)
    print("\n분석 결과 파일 4개를 생성했습니다.")
    return oof, group_summary, largest_errors


def main():
    """터미널에서 실행할 진입점입니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_analysis()


if __name__ == "__main__":
    main()
