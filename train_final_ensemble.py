"""고정된 앙상블을 학습하고 기존 holdout 및 저장 모델을 검증합니다."""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from ensemble_model import (
    EnsemblePriceModel,
    REQUIRED_INPUT_COLUMNS,
)
from expanded_price_features import EXTRA_INPUT_COLUMNS
from price_features import PREDICTOR_NAMES, RAW_INPUT_COLUMNS
from price_service import DATA_COLUMNS as SERVICE_DATA_COLUMNS
from train_expanded_price import (
    EXPECTED_HOLDOUT_ROWS,
    EXPECTED_TRAIN_ROWS,
    RANDOM_STATE,
    TEST_SIZE,
    find_column,
    normalize_appid,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
CV_RESULT_PATH = PROJECT_FOLDER / "ensemble_result.txt"
CV_PARAMS_PATH = PROJECT_FOLDER / "ensemble_best_params.json"
MODEL_PATH = PROJECT_FOLDER / "models" / "price_ensemble_model.joblib"
TEXT_RESULT_PATH = PROJECT_FOLDER / "final_ensemble_result.txt"
METRICS_PATH = PROJECT_FOLDER / "final_ensemble_metrics.json"

PRICE_METRICS = (
    "r2",
    "mae",
    "rmse",
    "changed_mae",
    "unchanged_mae",
)


def _sha256_appids(appids):
    """기존 분할의 AppID 순서를 SHA-256으로 요약합니다."""
    content = "\n".join(str(appid) for appid in appids)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _read_reference_hashes():
    """앙상블 CV 보고서에 기록된 기존 train·holdout 체크섬을 읽습니다."""
    report = CV_RESULT_PATH.read_text(encoding="utf-8")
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
            raise ValueError(f"기존 CV 결과에서 {label}을 찾을 수 없습니다.")
        hashes[key] = match.group(1)
    return hashes


def _load_selected_configuration():
    """선택된 50:50 비중과 두 구성 모델의 설정을 불러옵니다."""
    with CV_PARAMS_PATH.open("r", encoding="utf-8") as file:
        selected = json.load(file)

    if (
        selected.get("selected_rf_weight_percent") != 50
        or selected.get("selected_delta_et_weight_percent") != 50
    ):
        raise ValueError("앙상블 설정 파일의 최종 비중이 50:50이 아닙니다.")
    if selected.get("split", {}).get("random_state") != RANDOM_STATE:
        raise ValueError("앙상블 설정 파일의 random_state가 42가 아닙니다.")
    if selected.get("final_model_saved") is not False:
        raise ValueError("앙상블 CV 설정에 이미 저장된 최종 모델이 표시되어 있습니다.")

    components = selected.get("component_parameters", {})
    random_forest_params = components.get("random_forest")
    delta_extra_trees_params = components.get("delta_extra_trees")
    if not isinstance(random_forest_params, dict):
        raise ValueError("RandomForest 하이퍼파라미터가 설정 파일에 없습니다.")
    if not isinstance(delta_extra_trees_params, dict):
        raise ValueError("변화량 ExtraTrees 하이퍼파라미터가 설정 파일에 없습니다.")
    return selected, random_forest_params, delta_extra_trees_params


def load_train_and_holdout():
    """기존 결합·가격 필터·AppID 기준 train_test_split을 재현합니다."""
    may_headers = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_headers = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_id_column = find_column(may_headers, "appid")
    may_price_column = find_column(may_headers, "price")
    march_id_column = find_column(march_headers, "appid")
    march_price_column = find_column(march_headers, "price")

    if any(
        column is None
        for column in (
            may_id_column,
            may_price_column,
            march_id_column,
            march_price_column,
        )
    ):
        raise KeyError("두 연도 CSV에 AppID와 price 열이 필요합니다.")

    missing_columns = [
        column
        for column in [*PREDICTOR_NAMES, *EXTRA_INPUT_COLUMNS]
        if column not in may_headers
    ]
    if missing_columns:
        raise KeyError(f"2024년 데이터에 모델 입력 열이 없습니다: {missing_columns}")

    may_columns = list(
        dict.fromkeys(
            [
                may_id_column,
                may_price_column,
                *PREDICTOR_NAMES,
                *EXTRA_INPUT_COLUMNS,
            ]
        )
    )
    may_data = pd.read_csv(
        MAY_PATH,
        usecols=may_columns,
        low_memory=False,
    ).rename(
        columns={
            may_id_column: "appid",
            may_price_column: "price_2024",
        }
    )
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=[march_id_column, march_price_column],
        low_memory=False,
    ).rename(
        columns={
            march_id_column: "appid",
            march_price_column: "price_2025",
        }
    )
    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])

    duplicate_ids = {
        "may": int(may_data["appid"].dropna().duplicated().sum()),
        "march": int(march_data["appid"].dropna().duplicated().sum()),
    }
    if any(duplicate_ids.values()):
        raise ValueError(f"중복 AppID가 있어 기존 분할을 보장할 수 없습니다: {duplicate_ids}")

    may_data = may_data.loc[may_data["appid"].notna()].copy()
    march_data = march_data.loc[march_data["appid"].notna()].copy()
    joined = may_data.merge(
        march_data[["appid", "price_2025"]],
        on="appid",
        how="inner",
        validate="one_to_one",
    )
    joined["price_2024"] = pd.to_numeric(joined["price_2024"], errors="coerce")
    joined["price_2025"] = pd.to_numeric(joined["price_2025"], errors="coerce")

    candidates = joined.loc[joined["price_2024"].gt(0)].copy()
    candidates = candidates.loc[
        candidates["price_2025"].notna()
        & candidates["price_2025"].ge(0)
    ].copy()

    # 분할 순서는 기존 학습 스크립트와 동일하게 기존 입력 DataFrame을 기준으로 만듭니다.
    legacy_inputs = candidates[RAW_INPUT_COLUMNS].copy()
    target = candidates["price_2025"]
    X_train_legacy, X_holdout_legacy, y_train, y_holdout = train_test_split(
        legacy_inputs,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_appids = candidates.loc[X_train_legacy.index, "appid"].reset_index(
        drop=True
    )
    holdout_appids = candidates.loc[
        X_holdout_legacy.index,
        "appid",
    ].reset_index(drop=True)
    train_appids_direct, holdout_appids_direct = train_test_split(
        candidates["appid"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    appid_split_matches = (
        train_appids.equals(train_appids_direct.reset_index(drop=True))
        and holdout_appids.equals(holdout_appids_direct.reset_index(drop=True))
    )
    if not appid_split_matches:
        raise AssertionError("AppID 기준 분할이 기존 split과 일치하지 않습니다.")
    if set(train_appids).intersection(set(holdout_appids)):
        raise AssertionError("학습과 holdout에 중복 AppID가 있습니다.")
    if (
        len(X_train_legacy) != EXPECTED_TRAIN_ROWS
        or len(X_holdout_legacy) != EXPECTED_HOLDOUT_ROWS
    ):
        raise ValueError(
            "기존 분할 행 수와 다릅니다: "
            f"train={len(X_train_legacy)}, holdout={len(X_holdout_legacy)}"
        )

    model_columns = list(REQUIRED_INPUT_COLUMNS)
    X_train = candidates.loc[X_train_legacy.index, model_columns].reset_index(
        drop=True
    )
    X_holdout = candidates.loc[
        X_holdout_legacy.index,
        model_columns,
    ].reset_index(drop=True)
    y_train = y_train.reset_index(drop=True).to_numpy(dtype=float)
    y_holdout = y_holdout.reset_index(drop=True).to_numpy(dtype=float)

    split_summary = {
        "may_rows": len(may_data),
        "march_rows": len(march_data),
        "joined_rows": len(joined),
        "candidate_rows": len(candidates),
        "train_rows": len(X_train),
        "holdout_rows": len(X_holdout),
        "appid_split_matches": appid_split_matches,
        "train_appid_sha256": _sha256_appids(train_appids),
        "holdout_appid_sha256": _sha256_appids(holdout_appids),
        "duplicate_appids": duplicate_ids,
    }
    return X_train, y_train, X_holdout, y_holdout, split_summary


def evaluate_predictions(actual, predicted, previous_prices):
    """가격 단위 지표와 가격 변경·유지 그룹 MAE를 계산합니다."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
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
            else None
        ),
        "unchanged_mae": (
            float(mean_absolute_error(actual[unchanged], predicted[unchanged]))
            if unchanged.any()
            else None
        ),
        "changed_game_count": int(changed.sum()),
        "unchanged_game_count": int(unchanged.sum()),
    }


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


def _format_metric(value):
    return "N/A" if value is None else f"{value:.6f}"


def _service_compatibility():
    """기존 CLI가 공급하는 열과 새 모델 입력의 차이를 정리합니다."""
    service_model_inputs = list(RAW_INPUT_COLUMNS)
    missing_for_ensemble = [
        column
        for column in REQUIRED_INPUT_COLUMNS
        if column not in service_model_inputs
    ]
    return {
        "current_service_data_columns": list(SERVICE_DATA_COLUMNS),
        "current_service_model_input_columns": service_model_inputs,
        "ensemble_required_input_columns": list(REQUIRED_INPUT_COLUMNS),
        "additional_columns_required_by_ensemble": missing_for_ensemble,
        "integration_changes_needed": [
            "PriceService의 데이터 usecols에 추가 입력 열을 포함합니다.",
            "Game.raw_features에 추가 입력 열을 보관하고 예측 DataFrame에 전달합니다.",
            "서비스의 모델 경로·메타데이터 입력 계약을 앙상블 버전에 맞춥니다.",
            "앱 입력·검색 데이터에 필요한 열이 없을 때 안내하는 처리를 추가합니다.",
        ],
    }


def _build_report(
    selected_config,
    split_summary,
    reference_hashes,
    metrics,
    compatibility,
    runtime,
    model_size_bytes,
    prediction_match,
    max_prediction_difference,
):
    cv_metrics = selected_config["selected_cross_validation_metrics"]
    holdout = metrics["holdout_metrics"]
    lines = [
        "PlayWorth 최종 앙상블 학습 및 검증 결과",
        "=" * 76,
        "",
        "고정된 CV 설정",
        (
            f"RF {selected_config['selected_rf_weight_percent']}% + "
            f"변화량 ExtraTrees "
            f"{selected_config['selected_delta_et_weight_percent']}%"
        ),
        f"RandomForest 설정: {selected_config['component_parameters']['random_forest']}",
        f"변화량 ExtraTrees 설정: "
        f"{selected_config['component_parameters']['delta_extra_trees']}",
        (
            f"CV R²: {cv_metrics['r2']['mean']:.12f} "
            f"± {cv_metrics['r2']['std']:.12f}"
        ),
        (
            "CV 결과는 기존 학습 데이터 내부 5-fold 결과입니다. "
            "가중치를 선택한 CV 점수이므로 낙관적 편향이 있을 수 있습니다."
        ),
        "",
        "데이터 분할 검증",
        f"학습 행: {split_summary['train_rows']:,}",
        f"holdout 행: {split_summary['holdout_rows']:,}",
        f"random_state: {RANDOM_STATE}",
        f"AppID 분할 일치: {split_summary['appid_split_matches']}",
        (
            "학습 AppID 체크섬 일치: "
            f"{split_summary['train_appid_sha256'] == reference_hashes['train_appid_sha256']}"
        ),
        (
            "holdout AppID 체크섬 일치: "
            f"{split_summary['holdout_appid_sha256'] == reference_hashes['holdout_appid_sha256']}"
        ),
        f"학습 AppID SHA-256: {split_summary['train_appid_sha256']}",
        f"holdout AppID SHA-256: {split_summary['holdout_appid_sha256']}",
        (
            "기존 holdout은 과거 실험에서 이미 평가된 자료로, 새로운 독립 시험 "
            "데이터가 아닙니다. 이번에는 요청된 최종 후보 평가에 사용했으며, "
            "결과를 보고 가중치나 하이퍼파라미터를 조정하지 않았습니다."
        ),
        "",
        "최종 holdout 평가 (실제 가격 단위)",
    ]
    for label, model_metrics in (
        ("50:50 앙상블", holdout["ensemble"]),
        ("기존 RandomForest", holdout["random_forest"]),
        ("Persistence Baseline", holdout["persistence_baseline"]),
    ):
        lines.append(f"[{label}]")
        for metric in PRICE_METRICS:
            lines.append(f"{metric}: {_format_metric(model_metrics[metric])}")
        lines.append(
            f"가격 변경 게임: {model_metrics['changed_game_count']:,}, "
            f"가격 유지 게임: {model_metrics['unchanged_game_count']:,}"
        )

    lines.extend(
        [
            "",
            "CV와 holdout 지표 구분",
            f"CV 평균 R²: {cv_metrics['r2']['mean']:.12f}",
            f"holdout R² (앙상블): {holdout['ensemble']['r2']:.12f}",
            (
                "holdout 결과는 과거에 사용된 holdout 성능의 재평가이며 "
                "새로운 독립 시험 성능으로 해석하지 않습니다."
            ),
            "",
            "joblib 저장·재로딩 검증",
            f"저장 경로: {MODEL_PATH}",
            f"재로딩 후 예측 일치: {prediction_match}",
            f"저장 전후 최대 절대 예측 차이: {max_prediction_difference:.17g}",
            f"모델 파일 크기: {model_size_bytes:,} bytes",
            f"학습 시간: {runtime['fit_seconds']:.2f}초",
            f"holdout 예측 시간: {runtime['prediction_seconds']:.2f}초",
            f"joblib 저장 시간: {runtime['save_seconds']:.2f}초",
            f"joblib 재로딩·검증 시간: {runtime['reload_verify_seconds']:.2f}초",
            f"총 실행 시간: {runtime['total_seconds']:.2f}초",
            "",
            "모델 입력 및 기존 서비스 호환성",
            f"앙상블 원본 입력 열 수: {len(compatibility['ensemble_required_input_columns'])}",
            "앙상블 추가 요구 열: "
            + ", ".join(compatibility["additional_columns_required_by_ensemble"]),
            "현재 서비스가 공급하는 원본 입력: "
            + ", ".join(compatibility["current_service_model_input_columns"]),
            "서비스 적용 시 필요한 수정 사항:",
            *[f"- {change}" for change in compatibility["integration_changes_needed"]],
            "",
            "이번 단계에서는 기존 서비스에 앙상블을 연결하지 않았고, "
            "기존 price_model.joblib도 변경하지 않았습니다.",
            "",
            f"CV 목표 R² 0.80: "
            f"{'달성' if cv_metrics['r2']['mean'] >= 0.80 else '미달성'}",
            f"holdout R² 0.80: "
            f"{'달성' if holdout['ensemble']['r2'] >= 0.80 else '미달성'}",
            "",
            "생성 파일",
            str(TEXT_RESULT_PATH),
            str(METRICS_PATH),
            str(MODEL_PATH),
        ]
    )
    return "\n".join(lines)


def run_final_training():
    """고정한 후보를 전체 기존 train으로 학습하고 기존 holdout에서 평가합니다."""
    start_total = time.perf_counter()
    output_paths = (TEXT_RESULT_PATH, METRICS_PATH, MODEL_PATH)
    existing_outputs = [str(path) for path in output_paths if path.exists()]
    if existing_outputs:
        raise FileExistsError(
            "기존 결과를 덮어쓰지 않도록 실행을 중단했습니다: "
            + ", ".join(existing_outputs)
        )

    selected_config, rf_params, delta_params = _load_selected_configuration()
    reference_hashes = _read_reference_hashes()
    print("동일한 AppID 기준 train/holdout 분할을 재현합니다.")
    X_train, y_train, X_holdout, y_holdout, split_summary = (
        load_train_and_holdout()
    )
    if (
        split_summary["train_appid_sha256"]
        != reference_hashes["train_appid_sha256"]
        or split_summary["holdout_appid_sha256"]
        != reference_hashes["holdout_appid_sha256"]
    ):
        raise AssertionError("AppID 분할 체크섬이 기존 실험과 다릅니다.")
    print(
        f"분할 확인: 학습 {len(X_train):,}행, "
        f"holdout {len(X_holdout):,}행; 체크섬 일치"
    )

    model = EnsemblePriceModel(
        random_forest_params=rf_params,
        delta_extra_trees_params=delta_params,
    )
    print("50:50 앙상블을 기존 학습 데이터 전체로 학습합니다.")
    fit_started = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started

    print("기존 holdout에서 앙상블·구성 모델·Persistence를 평가합니다.")
    prediction_started = time.perf_counter()
    ensemble_prediction, rf_prediction, delta_prediction = (
        model.predict_with_components(X_holdout)
    )
    persistence_prediction = np.maximum(
        pd.to_numeric(X_holdout["price_2024"], errors="coerce").to_numpy(
            dtype=float
        ),
        0.0,
    )
    prediction_seconds = time.perf_counter() - prediction_started
    previous_holdout = X_holdout["price_2024"].to_numpy(dtype=float)
    holdout_metrics = {
        "ensemble": evaluate_predictions(
            y_holdout,
            ensemble_prediction,
            previous_holdout,
        ),
        "random_forest": evaluate_predictions(
            y_holdout,
            rf_prediction,
            previous_holdout,
        ),
        "delta_extra_trees": evaluate_predictions(
            y_holdout,
            delta_prediction,
            previous_holdout,
        ),
        "persistence_baseline": evaluate_predictions(
            y_holdout,
            persistence_prediction,
            previous_holdout,
        ),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"새 모델을 저장합니다: {MODEL_PATH}")
    save_started = time.perf_counter()
    joblib.dump(model, MODEL_PATH, compress=3)
    save_seconds = time.perf_counter() - save_started

    print("저장한 모델을 다시 불러와 예측을 대조합니다.")
    reload_started = time.perf_counter()
    reloaded_model = joblib.load(MODEL_PATH)
    reloaded_prediction = reloaded_model.predict(X_holdout)
    predictions_match = np.array_equal(
        ensemble_prediction,
        reloaded_prediction,
    )
    max_prediction_difference = float(
        np.max(np.abs(ensemble_prediction - reloaded_prediction))
    )
    reload_verify_seconds = time.perf_counter() - reload_started
    if not predictions_match:
        raise AssertionError(
            "joblib 저장 전후 예측값이 일치하지 않습니다: "
            f"최대 차이={max_prediction_difference}"
        )

    model_size_bytes = MODEL_PATH.stat().st_size
    total_seconds = time.perf_counter() - start_total
    runtime = {
        "fit_seconds": fit_seconds,
        "prediction_seconds": prediction_seconds,
        "save_seconds": save_seconds,
        "reload_verify_seconds": reload_verify_seconds,
        "total_seconds": total_seconds,
    }
    compatibility = _service_compatibility()
    cv_metrics = selected_config["selected_cross_validation_metrics"]
    metrics_document = {
        "selected_cv_metrics": cv_metrics,
        "holdout_metrics": holdout_metrics,
        "cv_and_holdout_are_reported_separately": True,
        "holdout_is_new_independent_test_data": False,
        "holdout_used_for_final_candidate_evaluation": True,
        "holdout_used_to_adjust_parameters_or_weights": False,
        "split": {
            **split_summary,
            "random_state": RANDOM_STATE,
            "train_appid_sha256_matches_reference": True,
            "holdout_appid_sha256_matches_reference": True,
        },
        "model": {
            "path": str(MODEL_PATH),
            "size_bytes": model_size_bytes,
            "random_forest_weight": 0.5,
            "delta_extra_trees_weight": 0.5,
            "random_forest_parameters": rf_params,
            "delta_extra_trees_parameters": delta_params,
            "required_input_columns": list(REQUIRED_INPUT_COLUMNS),
            "saved_model_predictions_match": predictions_match,
            "max_saved_prediction_difference": max_prediction_difference,
            "final_service_integration_performed": False,
        },
        "service_compatibility": compatibility,
        "runtime_seconds": runtime,
        "model_file_size_bytes": model_size_bytes,
        "final_model_saved": True,
    }
    report = _build_report(
        selected_config,
        split_summary,
        reference_hashes,
        metrics_document,
        compatibility,
        runtime,
        model_size_bytes,
        predictions_match,
        max_prediction_difference,
    )
    METRICS_PATH.write_text(
        json.dumps(
            _json_safe(metrics_document),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)
    return metrics_document


def main():
    """학습·holdout 평가·모델 저장 검증을 실행합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    run_final_training()


if __name__ == "__main__":
    main()
