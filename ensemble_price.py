"""두 가격 모델의 fold 예측을 재사용해 앙상블 비중을 비교합니다."""

import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

from expanded_price_features import (
    FoldAwareCategoryEncoder,
    FoldMedianImputer,
    build_expanded_feature_frame,
)
from price_features import (
    DEFAULT_REFERENCE_DATE,
    RAW_INPUT_COLUMNS,
    make_price_pipeline,
)
from train_expanded_price import (
    EXPECTED_HOLDOUT_ROWS,
    EXPECTED_TRAIN_ROWS,
    LEGACY_RF_PARAMS,
    MODEL_CONFIGS,
    N_SPLITS,
    RANDOM_STATE,
    assert_no_leakage,
    load_training_data,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
REFERENCE_RESULT_PATH = PROJECT_FOLDER / "expanded_training_result.txt"
REFERENCE_PARAMS_PATH = PROJECT_FOLDER / "expanded_best_params.json"
TEXT_RESULT_PATH = PROJECT_FOLDER / "ensemble_result.txt"
COMPARISON_PATH = PROJECT_FOLDER / "ensemble_comparison.csv"
BEST_PARAMS_PATH = PROJECT_FOLDER / "ensemble_best_params.json"

R2_GOAL = 0.80
RF_PERCENTAGES = list(range(100, -1, -10))
METRICS = ("r2", "mae", "rmse", "changed_mae", "unchanged_mae")
DELTA_ET_PARAMS = dict(MODEL_CONFIGS["가격 변화량 ExtraTrees"])


def _read_reference_split():
    """기존 결과물의 행 수·분할 설정과 AppID 체크섬을 읽습니다."""
    with REFERENCE_PARAMS_PATH.open("r", encoding="utf-8") as file:
        reference_params = json.load(file)
    split = reference_params.get("split", {})
    if (
        split.get("train_rows") != EXPECTED_TRAIN_ROWS
        or split.get("holdout_rows") != EXPECTED_HOLDOUT_ROWS
        or split.get("random_state") != RANDOM_STATE
        or split.get("appid_split_matches_reference") is not True
    ):
        raise ValueError("기존 실험 메타데이터의 split 설정이 예상과 다릅니다.")

    report = REFERENCE_RESULT_PATH.read_text(encoding="utf-8")
    expected_hashes = {}
    for key, label in (
        ("train_appid_sha256", "학습 AppID SHA-256"),
        ("holdout_appid_sha256", "holdout AppID SHA-256"),
    ):
        match = re.search(
            rf"{re.escape(label)}:\s*([0-9a-f]{{64}})",
            report,
        )
        if match is None:
            raise ValueError(f"기존 결과에서 {label} 체크섬을 찾을 수 없습니다.")
        expected_hashes[key] = match.group(1)
    return expected_hashes


def _clip_price_predictions(predictions):
    """실제 가격 단위 예측을 유한한 0 이상 값으로 제한합니다."""
    predictions = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("모델에서 유한하지 않은 가격 예측값이 발생했습니다.")
    return np.maximum(predictions, 0.0)


def _evaluate(actual, predicted, previous_prices):
    """전체 가격과 가격 변경·유지 그룹의 fold 지표를 계산합니다."""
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


def _mean_and_std(values):
    """유효한 fold 값의 평균과 표본 표준편차를 계산합니다."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    standard_deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return float(np.mean(values)), standard_deviation


def _error_correlation(left_errors, right_errors):
    """동일 검증 게임에서 두 모델 오차의 Pearson 상관계수를 계산합니다."""
    left_errors = np.asarray(left_errors, dtype=float)
    right_errors = np.asarray(right_errors, dtype=float)
    if (
        len(left_errors) < 2
        or np.std(left_errors) == 0
        or np.std(right_errors) == 0
    ):
        return np.nan
    return float(np.corrcoef(left_errors, right_errors)[0, 1])


def _json_safe(value):
    """JSON에 허용되지 않는 비유한 수를 null로 변환합니다."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _blend_name(rf_percentage):
    return f"RF {rf_percentage}% + 변화량 ExtraTrees {100 - rf_percentage}%"


def _fold_row(model_name, fold_number, metrics, rf_percentage, error_corr, seconds):
    return {
        "model": model_name,
        "result_type": "fold",
        "fold": fold_number,
        "rf_weight_percent": rf_percentage,
        "delta_et_weight_percent": (
            100 - rf_percentage if rf_percentage is not None else None
        ),
        **metrics,
        "component_error_correlation_fold": error_corr,
        "fit_predict_seconds": seconds,
    }


def _summary_row(model_name, fold_results, rf_percentage, overall_error_corr):
    row = {
        "model": model_name,
        "result_type": "5-fold 평균",
        "fold": "",
        "rf_weight_percent": rf_percentage,
        "delta_et_weight_percent": (
            100 - rf_percentage if rf_percentage is not None else None
        ),
        "fit_predict_seconds": sum(
            item["fit_predict_seconds"] for item in fold_results
        ),
        "component_error_correlation_oof": overall_error_corr,
    }
    for metric in METRICS:
        average, standard_deviation = _mean_and_std(
            [item[metric] for item in fold_results]
        )
        row[f"{metric}_mean"] = average
        row[f"{metric}_std"] = standard_deviation
    row["reaches_r2_goal"] = bool(row["r2_mean"] >= R2_GOAL)
    return row


def _format_metric(value):
    return "N/A" if not np.isfinite(value) else f"{value:.6f}"


def _build_report(
    split_summary,
    expected_hashes,
    baseline_results,
    blend_summaries,
    overall_error_corr,
    fold_error_correlations,
    elapsed_seconds,
):
    """분할 검증·fold별 점수·앙상블 선택 한계를 결과 보고서로 만듭니다."""
    best = max(blend_summaries, key=lambda row: row["r2_mean"])
    lines = [
        "PlayWorth 두 모델 앙상블 교차검증 결과",
        "=" * 76,
        "",
        "데이터 및 split 검증",
        f"학습 행: {split_summary['train_rows']:,}",
        f"기존 holdout 행(평가·선택에 미사용): {split_summary['holdout_rows']:,}",
        f"random_state: {RANDOM_STATE}",
        f"기존 split AppID 순서 일치: {split_summary['appid_split_matches']}",
        f"학습 AppID SHA-256 일치: "
        f"{split_summary['train_appid_sha256'] == expected_hashes['train_appid_sha256']}",
        f"holdout AppID SHA-256 일치: "
        f"{split_summary['holdout_appid_sha256'] == expected_hashes['holdout_appid_sha256']}",
        f"학습 AppID SHA-256: {split_summary['train_appid_sha256']}",
        f"holdout AppID SHA-256: {split_summary['holdout_appid_sha256']}",
        (
            "기존 holdout은 동일한 후보 집합과 AppID split을 재현하기 위한 "
            "행 수·체크섬 확인에만 사용했습니다. 가격 성능을 평가하거나 "
            "앙상블 비중을 선택하는 데 사용하지 않았습니다."
        ),
        (
            "기존 holdout은 과거 평가에 이미 사용되었으므로 새로운 독립 시험 "
            "데이터가 아닙니다."
        ),
        "",
        "모델 설정 및 실행 방식",
        f"- 기존 입력 RandomForest: {LEGACY_RF_PARAMS}",
        f"- 확장 입력 가격 변화량 ExtraTrees: {DELTA_ET_PARAMS}",
        "- 각 fold에서 두 모델을 각각 한 번 학습하고 실제 가격으로 역변환했습니다.",
        "- 11개 비중은 해당 fold의 두 검증 예측값을 재사용해 계산했습니다.",
        (
            f"- KFold(n_splits={N_SPLITS}, shuffle=True, "
            f"random_state={RANDOM_STATE})를 사용했습니다."
        ),
        "- 확장 범주 인코더와 결측값 대체기는 각 fold 학습 행에서만 fit했습니다.",
        "- 모든 최종 가격 예측은 0 이상으로 제한했습니다.",
        "",
        "모델 오차 상관",
        f"전체 OOF 오차 Pearson 상관계수: {_format_metric(overall_error_corr)}",
        "Fold별 오차 상관계수: "
        + ", ".join(_format_metric(value) for value in fold_error_correlations),
        "",
        "Persistence Baseline (2024년 가격 그대로 사용)",
    ]
    for result in baseline_results:
        lines.append(
            f"fold {result['fold']}: "
            f"R²={_format_metric(result['r2'])}, "
            f"MAE={_format_metric(result['mae'])}, "
            f"RMSE={_format_metric(result['rmse'])}, "
            f"가격 변경 MAE={_format_metric(result['changed_mae'])}, "
            f"가격 유지 MAE={_format_metric(result['unchanged_mae'])}"
        )
    baseline_summary = _summary_row(
        "Persistence Baseline",
        baseline_results,
        None,
        np.nan,
    )
    lines.append(
        "평균 ± 표준편차: "
        f"R²={_format_metric(baseline_summary['r2_mean'])} ± "
        f"{_format_metric(baseline_summary['r2_std'])}, "
        f"MAE={_format_metric(baseline_summary['mae_mean'])} ± "
        f"{_format_metric(baseline_summary['mae_std'])}, "
        f"RMSE={_format_metric(baseline_summary['rmse_mean'])} ± "
        f"{_format_metric(baseline_summary['rmse_std'])}"
    )

    lines.extend(["", "앙상블 비중별 5-fold 결과"])
    for row in blend_summaries:
        lines.append(
            f"- {_blend_name(row['rf_weight_percent'])}: "
            f"R²={_format_metric(row['r2_mean'])} ± "
            f"{_format_metric(row['r2_std'])}, "
            f"MAE={_format_metric(row['mae_mean'])} ± "
            f"{_format_metric(row['mae_std'])}, "
            f"RMSE={_format_metric(row['rmse_mean'])} ± "
            f"{_format_metric(row['rmse_std'])}, "
            f"변경 MAE={_format_metric(row['changed_mae_mean'])} ± "
            f"{_format_metric(row['changed_mae_std'])}, "
            f"유지 MAE={_format_metric(row['unchanged_mae_mean'])} ± "
            f"{_format_metric(row['unchanged_mae_std'])}"
        )
    lines.extend(
        [
            "",
            "결론",
            (
                f"평균 R²가 가장 높은 비중: "
                f"{_blend_name(best['rf_weight_percent'])}"
            ),
            (
                f"선택 비중의 CV 평균 R²: {_format_metric(best['r2_mean'])} "
                f"± {_format_metric(best['r2_std'])}"
            ),
            f"CV 평균 R² 0.80 목표: {'달성' if best['reaches_r2_goal'] else '미달성'}",
            (
                "동일한 5-fold 교차검증 결과에서 비중을 고르고 그 점수를 "
                "보고했으므로, 선택된 비중의 성능에는 낙관적 편향이 있을 수 "
                "있습니다. 이 결과는 새로운 독립 시험 성능이 아닙니다."
            ),
            "최종 모델 저장은 수행하지 않았습니다.",
            f"총 실행 시간: {elapsed_seconds:.1f}초",
            "",
            "저장 파일",
            str(TEXT_RESULT_PATH),
            str(COMPARISON_PATH),
            str(BEST_PARAMS_PATH),
        ]
    )
    return "\n".join(lines)


def run_experiment():
    """두 모델의 OOF 예측을 만들고 모든 비중을 한 번씩 비교합니다."""
    started_total = time.perf_counter()
    expected_hashes = _read_reference_split()

    print("기존 split과 학습 데이터만 불러옵니다.")
    raw_train, y_train_series, split_summary = load_training_data()
    if (
        split_summary["train_rows"] != EXPECTED_TRAIN_ROWS
        or split_summary["holdout_rows"] != EXPECTED_HOLDOUT_ROWS
        or split_summary["appid_split_matches"] is not True
    ):
        raise AssertionError("기존 학습/holdout 분할을 재현하지 못했습니다.")
    for key, expected_hash in expected_hashes.items():
        if split_summary[key] != expected_hash:
            raise AssertionError(f"기존 AppID 체크섬과 일치하지 않습니다: {key}")
    assert_no_leakage(raw_train.columns)

    y_train = y_train_series.to_numpy(dtype=float)
    previous_prices = raw_train["price_2024"].to_numpy(dtype=float)
    delta_train = y_train - previous_prices
    expanded_rows = build_expanded_feature_frame(raw_train)
    if len(expanded_rows) != len(raw_train):
        raise AssertionError("확장 특성 생성 중 학습 행 수가 달라졌습니다.")

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    blend_results = {
        _blend_name(rf_percentage): []
        for rf_percentage in RF_PERCENTAGES
    }
    baseline_results = []
    blend_rows = []
    baseline_rows = []
    rf_oof = np.full(len(raw_train), np.nan, dtype=float)
    delta_et_oof = np.full(len(raw_train), np.nan, dtype=float)
    fold_error_correlations = []

    for fold_number, (train_indices, valid_indices) in enumerate(
        cv.split(raw_train),
        start=1,
    ):
        print(f"\n===== Fold {fold_number}/{N_SPLITS} =====")
        raw_fold_train = raw_train.iloc[train_indices]
        raw_fold_valid = raw_train.iloc[valid_indices]
        y_fold_train = y_train[train_indices]
        y_fold_valid = y_train[valid_indices]
        delta_fold_train = delta_train[train_indices]
        previous_fold_valid = previous_prices[valid_indices]

        print("기존 입력 RandomForest를 학습·예측합니다.")
        rf_model = make_price_pipeline(
            RandomForestRegressor(**LEGACY_RF_PARAMS),
            reference_date=DEFAULT_REFERENCE_DATE,
        )
        fold_started = time.perf_counter()
        rf_predictions = _clip_price_predictions(
            rf_model.fit(
                raw_fold_train[RAW_INPUT_COLUMNS],
                y_fold_train,
            ).predict(raw_fold_valid[RAW_INPUT_COLUMNS])
        )
        rf_seconds = time.perf_counter() - fold_started
        del rf_model
        gc.collect()

        print("fold 전용 확장 전처리와 가격 변화량 ExtraTrees를 실행합니다.")
        encoder = FoldAwareCategoryEncoder().fit(
            expanded_rows.iloc[train_indices]
        )
        expanded_fold_train = encoder.transform(
            expanded_rows.iloc[train_indices]
        )
        expanded_fold_valid = encoder.transform(
            expanded_rows.iloc[valid_indices]
        )
        imputer = FoldMedianImputer().fit(expanded_fold_train)
        matrix_train = imputer.transform(expanded_fold_train)
        matrix_valid = imputer.transform(expanded_fold_valid)
        if not np.isfinite(matrix_train).all() or not np.isfinite(matrix_valid).all():
            raise ValueError("확장 특성 행렬에 유한하지 않은 값이 남아 있습니다.")

        delta_model = ExtraTreesRegressor(**DELTA_ET_PARAMS)
        delta_started = time.perf_counter()
        delta_model.fit(matrix_train, delta_fold_train)
        predicted_delta = delta_model.predict(matrix_valid)
        delta_predictions = _clip_price_predictions(
            previous_fold_valid + predicted_delta
        )
        delta_seconds = time.perf_counter() - delta_started
        del delta_model, predicted_delta
        gc.collect()

        if (
            np.isfinite(rf_oof[valid_indices]).any()
            or np.isfinite(delta_et_oof[valid_indices]).any()
        ):
            raise AssertionError("OOF 검증 행에 중복 예측값을 저장하려고 합니다.")
        rf_oof[valid_indices] = rf_predictions
        delta_et_oof[valid_indices] = delta_predictions
        fold_error_corr = _error_correlation(
            rf_predictions - y_fold_valid,
            delta_predictions - y_fold_valid,
        )
        fold_error_correlations.append(fold_error_corr)

        baseline_predictions = _clip_price_predictions(previous_fold_valid)
        baseline_metrics = _evaluate(
            y_fold_valid,
            baseline_predictions,
            previous_fold_valid,
        )
        baseline_result = {
            "fold": fold_number,
            **baseline_metrics,
            "fit_predict_seconds": 0.0,
        }
        baseline_results.append(baseline_result)
        baseline_rows.append(
            _fold_row(
                "Persistence Baseline",
                fold_number,
                baseline_metrics,
                None,
                np.nan,
                0.0,
            )
        )

        # 검증 예측을 재사용해 비중별 값을 만들고, 모델은 다시 학습하지 않습니다.
        for rf_percentage in RF_PERCENTAGES:
            rf_weight = rf_percentage / 100.0
            delta_weight = 1.0 - rf_weight
            predictions = _clip_price_predictions(
                rf_weight * rf_predictions
                + delta_weight * delta_predictions
            )
            metrics = _evaluate(
                y_fold_valid,
                predictions,
                previous_fold_valid,
            )
            name = _blend_name(rf_percentage)
            result = {
                "fold": fold_number,
                **metrics,
                "fit_predict_seconds": rf_seconds + delta_seconds,
            }
            blend_results[name].append(result)
            blend_rows.append(
                _fold_row(
                    name,
                    fold_number,
                    metrics,
                    rf_percentage,
                    fold_error_corr,
                    rf_seconds + delta_seconds,
                )
            )

        del (
            raw_fold_train,
            raw_fold_valid,
            expanded_fold_train,
            expanded_fold_valid,
            matrix_train,
            matrix_valid,
            encoder,
            imputer,
            rf_predictions,
            delta_predictions,
        )
        gc.collect()

    if not np.isfinite(rf_oof).all() or not np.isfinite(delta_et_oof).all():
        raise AssertionError("모든 학습 행의 OOF 예측이 채워지지 않았습니다.")
    overall_error_corr = _error_correlation(
        rf_oof - y_train,
        delta_et_oof - y_train,
    )

    baseline_summary = _summary_row(
        "Persistence Baseline",
        baseline_results,
        None,
        np.nan,
    )
    blend_summaries = [
        _summary_row(
            name,
            results,
            rf_percentage,
            overall_error_corr,
        )
        for rf_percentage in RF_PERCENTAGES
        for name, results in blend_results.items()
        if name == _blend_name(rf_percentage)
    ]
    best = max(blend_summaries, key=lambda row: row["r2_mean"])
    summaries = [baseline_summary, *blend_summaries]
    comparison = pd.DataFrame([*baseline_rows, *blend_rows, *summaries])
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8-sig")

    best_params = {
        "selection_metric": "training-only 5-fold mean R2",
        "selected_rf_weight_percent": best["rf_weight_percent"],
        "selected_delta_et_weight_percent": best["delta_et_weight_percent"],
        "selected_model": _blend_name(best["rf_weight_percent"]),
        "component_parameters": {
            "random_forest": LEGACY_RF_PARAMS,
            "delta_extra_trees": DELTA_ET_PARAMS,
        },
        "selected_cross_validation_metrics": {
            metric: {
                "mean": best[f"{metric}_mean"],
                "std": best[f"{metric}_std"],
            }
            for metric in METRICS
        },
        "component_oof_error_correlation": overall_error_corr,
        "r2_goal": R2_GOAL,
        "r2_goal_reached_in_cross_validation": bool(
            best["reaches_r2_goal"]
        ),
        "weight_selection_uses_reported_cross_validation_folds": True,
        "reported_score_may_be_optimistically_biased": True,
        "split": {
            "train_rows": split_summary["train_rows"],
            "holdout_rows": split_summary["holdout_rows"],
            "random_state": RANDOM_STATE,
            "appid_split_matches_reference": split_summary[
                "appid_split_matches"
            ],
            "train_appid_sha256_matches_reference": True,
            "holdout_appid_sha256_matches_reference": True,
            "holdout_used_for_model_selection_or_evaluation": False,
        },
        "validation_predictions_reused_for_all_weights": True,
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

    elapsed_total = time.perf_counter() - started_total
    report = _build_report(
        split_summary,
        expected_hashes,
        baseline_results,
        blend_summaries,
        overall_error_corr,
        fold_error_correlations,
        elapsed_total,
    )
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    return comparison, best_params


def main():
    """실행 가능한 앙상블 실험 진입점입니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_experiment()


if __name__ == "__main__":
    main()
