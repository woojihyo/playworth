"""저장된 학습 데이터 OOF 예측으로 가중 앙상블을 탐색합니다."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble_price import _read_reference_split
from error_analysis import (
    _expected_fold_numbers,
    _load_and_validate_configuration,
    _load_expected_split_hashes,
    _protocol_signature,
)
from expanded_price_features import REQUIRED_INPUT_COLUMNS
from train_expanded_price import EXPECTED_HOLDOUT_ROWS, EXPECTED_TRAIN_ROWS, N_SPLITS, RANDOM_STATE


PROJECT_FOLDER = Path(__file__).resolve().parent
BOOSTING_OOF_PATH = PROJECT_FOLDER / "boosting_oof_predictions.csv"
BOOSTING_PARAMS_PATH = PROJECT_FOLDER / "boosting_model_params.json"
BASE_OOF_PATH = PROJECT_FOLDER / "oof_price_predictions.csv"
ENSEMBLE_PARAMS_PATH = PROJECT_FOLDER / "ensemble_best_params.json"

RESULT_PATH = PROJECT_FOLDER / "blend_optimization_result.txt"
COMPARISON_PATH = PROJECT_FOLDER / "blend_model_comparison.csv"
BEST_WEIGHTS_PATH = PROJECT_FOLDER / "blend_best_weights.json"
BLENDED_OOF_PATH = PROJECT_FOLDER / "blend_oof_predictions.csv"
OUTPUT_PATHS = (
    RESULT_PATH,
    COMPARISON_PATH,
    BEST_WEIGHTS_PATH,
    BLENDED_OOF_PATH,
)

ACTUAL_COLUMN = "actual_price_2025"
BASE_PRICE_COLUMN = "price_2024"
FOLD_COLUMN = "fold"
APPID_COLUMN = "appid"

BOOSTING_MODEL_RECORDS = {
    ("catboost", "delta"): "catboost_delta",
    ("lightgbm", "delta"): "lightgbm_delta",
}
INDIVIDUAL_COMPONENT_KEYS = {
    "RF": "RF",
    "ET": "ET",
    "CB": "B",
    "LGB": "C",
}

GRID_UNITS = 20
PRICE_THRESHOLD = 100.0
HIGH_PRICE_GAME_COUNT = 100


def _check_outputs_do_not_exist():
    """새 결과 파일이 하나라도 이미 있으면 즉시 중단합니다."""
    existing = [path.name for path in OUTPUT_PATHS if path.exists()]
    if existing:
        raise FileExistsError(
            "기존 결과를 덮어쓰지 않습니다. 다음 파일을 옮기거나 이름을 "
            "바꾼 뒤 실행하세요: " + ", ".join(existing)
        )


def _read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _appid_sha256(appids):
    ordered_ids = "\n".join(str(appid) for appid in appids)
    return hashlib.sha256(ordered_ids.encode("utf-8")).hexdigest()


def _numeric_column(frame, column, source_name):
    if column not in frame.columns:
        raise KeyError(f"{source_name}에 필요한 열이 없습니다: {column}")
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{source_name}의 {column}에 결측 또는 비유한 값이 있습니다.")
    return values


def _load_and_validate_oof_data():
    """기존 설정 및 두 OOF CSV의 AppID·fold·목표값·프로토콜을 대조합니다."""
    ensemble_params = _read_json(ENSEMBLE_PARAMS_PATH)
    booster_params = _read_json(BOOSTING_PARAMS_PATH)
    expected_hashes = _load_expected_split_hashes()
    reference_hashes = _read_reference_split()
    if expected_hashes != reference_hashes:
        raise ValueError("기존 실험 기록 사이의 AppID 체크섬이 일치하지 않습니다.")

    _, rf_params, delta_et_params = _load_and_validate_configuration()
    expected_signature = _protocol_signature(
        expected_hashes["train_appid_sha256"],
        rf_params,
        delta_et_params,
    )

    split = ensemble_params.get("split", {})
    if (
        split.get("train_rows") != EXPECTED_TRAIN_ROWS
        or split.get("holdout_rows") != EXPECTED_HOLDOUT_ROWS
        or split.get("random_state") != RANDOM_STATE
        or split.get("appid_split_matches_reference") is not True
        or split.get("train_appid_sha256_matches_reference") is not True
        or split.get("holdout_appid_sha256_matches_reference") is not True
        or ensemble_params.get("selected_rf_weight_percent") != 50
        or ensemble_params.get("selected_delta_et_weight_percent") != 50
    ):
        raise ValueError("기존 50:50 앙상블 또는 데이터 분할 메타데이터가 다릅니다.")

    booster_data = booster_params.get("data", {})
    if (
        booster_data.get("train_rows") != EXPECTED_TRAIN_ROWS
        or booster_data.get("holdout_rows") != EXPECTED_HOLDOUT_ROWS
        or booster_data.get("random_state") != RANDOM_STATE
        or booster_data.get("n_splits") != N_SPLITS
        or booster_data.get("shuffle") is not True
        or booster_data.get("train_appid_sha256")
        != expected_hashes["train_appid_sha256"]
        or booster_data.get("holdout_appid_sha256")
        != expected_hashes["holdout_appid_sha256"]
        or booster_data.get("holdout_target_evaluated") is not False
        or booster_data.get("existing_oof_protocol_signature")
        != expected_signature
        or booster_data.get("input_columns") != REQUIRED_INPUT_COLUMNS
    ):
        raise ValueError("부스팅 OOF 메타데이터의 분할 또는 프로토콜이 다릅니다.")

    expected_model_records = {}
    for (library, target_type), label in BOOSTING_MODEL_RECORDS.items():
        matches = [
            record
            for record in booster_params.get("models", {}).values()
            if record.get("library") == library
            and record.get("target_type") == target_type
        ]
        if len(matches) != 1 or matches[0].get("status") != "success":
            raise ValueError(
                f"{library} {target_type} OOF가 단일 성공 결과로 확인되지 않습니다."
            )
        expected_model_records[label] = matches[0]

    # CSV 헤더를 먼저 읽어 필수 열이 실제 저장 파일에 있는지 확인합니다.
    base_headers = pd.read_csv(BASE_OOF_PATH, nrows=0).columns.tolist()
    booster_headers = pd.read_csv(BOOSTING_OOF_PATH, nrows=0).columns.tolist()
    required_base = {
        APPID_COLUMN,
        FOLD_COLUMN,
        BASE_PRICE_COLUMN,
        ACTUAL_COLUMN,
        "oof_protocol_signature",
        "ensemble_predicted_price",
    }
    required_booster = {
        APPID_COLUMN,
        "game_name",
        FOLD_COLUMN,
        BASE_PRICE_COLUMN,
        ACTUAL_COLUMN,
        "actual_price_change",
        "existing_ensemble_predicted_price",
        "catboost_delta_predicted_price",
        "lightgbm_delta_predicted_price",
        "catboost_delta_prediction_error",
        "lightgbm_delta_prediction_error",
    }
    missing_base = sorted(required_base - set(base_headers))
    missing_booster = sorted(required_booster - set(booster_headers))
    if missing_base or missing_booster:
        raise KeyError(
            f"OOF CSV 열이 누락되었습니다: base={missing_base}, "
            f"boosting={missing_booster}"
        )

    optional_individual_columns = {
        "random_forest_predicted_price",
        "delta_extra_trees_predicted_price",
    }
    base_columns = sorted(
        required_base
        | (optional_individual_columns & set(base_headers))
    )
    booster_columns = sorted(required_booster)
    base_oof = pd.read_csv(
        BASE_OOF_PATH,
        usecols=base_columns,
        dtype={APPID_COLUMN: "string"},
        low_memory=False,
    )
    booster_oof = pd.read_csv(
        BOOSTING_OOF_PATH,
        usecols=booster_columns,
        dtype={APPID_COLUMN: "string"},
        low_memory=False,
    )
    for label, frame in (("기존", base_oof), ("부스팅", booster_oof)):
        if len(frame) != EXPECTED_TRAIN_ROWS:
            raise ValueError(
                f"{label} OOF 행 수가 {EXPECTED_TRAIN_ROWS:,}개가 아닙니다: "
                f"{len(frame):,}"
            )
        if frame[APPID_COLUMN].isna().any():
            raise ValueError(f"{label} OOF에 AppID 결측값이 있습니다.")
        if frame[APPID_COLUMN].duplicated().any():
            raise ValueError(f"{label} OOF에 중복 AppID가 있습니다.")

    if not base_oof[APPID_COLUMN].astype(str).reset_index(drop=True).equals(
        booster_oof[APPID_COLUMN].astype(str).reset_index(drop=True)
    ):
        raise ValueError("기존 OOF와 부스팅 OOF의 AppID 순서가 다릅니다.")
    appid_hash = _appid_sha256(base_oof[APPID_COLUMN].astype(str))
    if appid_hash != expected_hashes["train_appid_sha256"]:
        raise ValueError("실제 OOF AppID 순서의 체크섬이 기준과 다릅니다.")

    expected_folds = _expected_fold_numbers(EXPECTED_TRAIN_ROWS)
    base_folds = _numeric_column(base_oof, FOLD_COLUMN, "기존 OOF")
    booster_folds = _numeric_column(booster_oof, FOLD_COLUMN, "부스팅 OOF")
    if not np.array_equal(base_folds, expected_folds) or not np.array_equal(
        booster_folds, expected_folds
    ):
        raise ValueError("OOF fold 번호가 기존 KFold 분할과 일치하지 않습니다.")

    actual = _numeric_column(base_oof, ACTUAL_COLUMN, "기존 OOF")
    price_2024 = _numeric_column(base_oof, BASE_PRICE_COLUMN, "기존 OOF")
    booster_actual = _numeric_column(booster_oof, ACTUAL_COLUMN, "부스팅 OOF")
    booster_price = _numeric_column(booster_oof, BASE_PRICE_COLUMN, "부스팅 OOF")
    if (
        not np.allclose(actual, booster_actual, rtol=0.0, atol=1e-10)
        or not np.allclose(price_2024, booster_price, rtol=0.0, atol=1e-10)
        or (actual < 0).any()
        or (price_2024 <= 0).any()
    ):
        raise ValueError("OOF의 목표 가격 또는 기준 가격이 서로 다르거나 유효하지 않습니다.")

    signatures = base_oof["oof_protocol_signature"].astype(str)
    if not signatures.eq(expected_signature).all():
        raise ValueError("기존 OOF의 검증 프로토콜 서명이 일치하지 않습니다.")

    base_prediction = _numeric_column(
        base_oof,
        "ensemble_predicted_price",
        "기존 OOF",
    )
    random_forest = _numeric_column(
        base_oof,
        "random_forest_predicted_price",
        "기존 OOF",
    )
    extra_trees = _numeric_column(
        base_oof,
        "delta_extra_trees_predicted_price",
        "기존 OOF",
    )
    if (
        (base_prediction < 0).any()
        or (random_forest < 0).any()
        or (extra_trees < 0).any()
        or not np.allclose(
            base_prediction,
            0.5 * random_forest + 0.5 * extra_trees,
            rtol=0.0,
            atol=1e-10,
        )
    ):
        raise ValueError("기존 50:50 앙상블 OOF 값이 구성 모델과 일치하지 않습니다.")

    booster_ensemble = _numeric_column(
        booster_oof,
        "existing_ensemble_predicted_price",
        "부스팅 OOF",
    )
    if not np.allclose(
        base_prediction,
        booster_ensemble,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("부스팅 OOF에 저장된 기존 앙상블 값이 기준 OOF와 다릅니다.")

    catboost_delta = _numeric_column(
        booster_oof,
        "catboost_delta_predicted_price",
        "부스팅 OOF",
    )
    lightgbm_delta = _numeric_column(
        booster_oof,
        "lightgbm_delta_predicted_price",
        "부스팅 OOF",
    )
    catboost_error = _numeric_column(
        booster_oof,
        "catboost_delta_prediction_error",
        "부스팅 OOF",
    )
    lightgbm_error = _numeric_column(
        booster_oof,
        "lightgbm_delta_prediction_error",
        "부스팅 OOF",
    )
    if (
        (catboost_delta < 0).any()
        or (lightgbm_delta < 0).any()
        or not np.allclose(catboost_error, catboost_delta - actual, atol=1e-10)
        or not np.allclose(lightgbm_error, lightgbm_delta - actual, atol=1e-10)
    ):
        raise ValueError("부스팅 예측값 또는 저장된 오차가 유효하지 않습니다.")
    if not np.allclose(
        _numeric_column(booster_oof, "actual_price_change", "부스팅 OOF"),
        actual - price_2024,
        rtol=0.0,
        atol=1e-10,
    ):
        raise ValueError("부스팅 OOF의 사후 실제 가격 변화량 열이 일치하지 않습니다.")

    # 이전 실험의 성능 JSON이 실제 저장된 OOF와 맞는지 확인합니다.
    prediction_columns = {
        "catboost_delta": catboost_delta,
        "lightgbm_delta": lightgbm_delta,
    }
    for label, prediction in prediction_columns.items():
        metrics = expected_model_records[label].get("pooled_oof_metrics", {})
        computed = _pooled_metrics(actual, prediction)
        for metric in ("r2", "mae", "rmse"):
            recorded = metrics.get(metric)
            if (
                recorded is None
                or not math.isclose(
                    float(recorded),
                    computed[metric],
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError(
                    f"{label} OOF의 {metric}이 저장된 실험 메타데이터와 다릅니다."
                )

    high_mask = price_2024 >= PRICE_THRESHOLD
    if int(high_mask.sum()) != HIGH_PRICE_GAME_COUNT:
        raise ValueError(
            "2024년 기준 가격 100 이상인 표본 수가 예상한 "
            f"{HIGH_PRICE_GAME_COUNT}개가 아닙니다: {int(high_mask.sum())}"
        )

    predictions = {
        "A": base_prediction,
        "B": catboost_delta,
        "C": lightgbm_delta,
    }
    optional_columns = (
        "random_forest_predicted_price",
        "delta_extra_trees_predicted_price",
    )
    optional_presence = [column in base_headers for column in optional_columns]
    if any(optional_presence) and not all(optional_presence):
        raise ValueError(
            "기존 OOF에 개별 RandomForest/ExtraTrees 예측 중 일부만 있습니다."
        )
    if all(optional_presence):
        predictions["RF"] = random_forest
        predictions["ET"] = extra_trees

    for column, prediction in predictions.items():
        if not np.isfinite(prediction).all():
            raise ValueError(f"{column} OOF 예측에 결측 또는 비유한 값이 있습니다.")

    return {
        "appid": base_oof[APPID_COLUMN].astype(str).to_numpy(),
        "game_name": booster_oof["game_name"].astype("string").to_numpy(),
        "fold": expected_folds,
        "actual": actual,
        "price_2024": price_2024,
        "predictions": predictions,
        "high_mask": high_mask,
        "train_appid_sha256": appid_hash,
        "holdout_appid_sha256": expected_hashes["holdout_appid_sha256"],
        "protocol_signature": expected_signature,
        "has_individual_models": all(optional_presence),
        "booster_versions": {
            record.get("library"): record.get("library_version")
            for record in expected_model_records.values()
        },
        "split_metadata": split,
    }


def _pooled_metrics(actual, predicted, mask=None):
    """한 표본 그룹에서 pooled OOF 회귀 지표를 계산합니다."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    selected = np.ones(len(actual), dtype=bool) if mask is None else mask
    y = actual[selected]
    p = predicted[selected]
    if not len(y):
        return {"n": 0, "r2": np.nan, "mae": np.nan, "rmse": np.nan}
    residual = p - y
    target_sse = float(np.dot(y - y.mean(), y - y.mean()))
    sse = float(np.dot(residual, residual))
    return {
        "n": int(len(y)),
        "r2": 1.0 - sse / target_sse if len(y) > 1 and target_sse > 0 else np.nan,
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
    }


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    return (
        float(np.mean(values)),
        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    )


def _fold_metrics(actual, predicted, folds, mask=None):
    """전체 또는 지정 가격대의 fold별 지표를 계산합니다."""
    selected = np.ones(len(actual), dtype=bool) if mask is None else mask
    result = {}
    for fold_number in range(1, N_SPLITS + 1):
        fold_mask = selected & (folds == fold_number)
        result[fold_number] = _pooled_metrics(actual, predicted, fold_mask)
    means = {}
    for metric in ("r2", "mae", "rmse"):
        means[f"{metric}_mean"], means[f"{metric}_std"] = _mean_std(
            [result[fold][metric] for fold in result]
        )
    return result, means


def _direction_masks(actual, previous_prices):
    """실제 가격 변화 방향은 사후 지표 계산에만 사용합니다."""
    return {
        "unchanged": actual == previous_prices,
        "increased": actual > previous_prices,
        "decreased": actual < previous_prices,
    }


def _group_error_fields(actual, predicted, masks):
    fields = {}
    for group_name, mask in masks.items():
        metrics = _pooled_metrics(actual, predicted, mask)
        fields[f"{group_name}_n"] = metrics["n"]
        fields[f"{group_name}_mae"] = metrics["mae"]
        fields[f"{group_name}_rmse"] = metrics["rmse"]
    return fields


def _weight_key(weights):
    return tuple(round(float(value), 10) for value in weights)


def _simplex_grid(model_count):
    """합이 1인 0.05 가중치 조합을 정수 단위로 생성합니다."""
    def build(prefix, remaining, slots):
        if slots == 1:
            yield tuple(prefix + [remaining])
            return
        for units in range(remaining + 1):
            yield from build(prefix + [units], remaining - units, slots - 1)

    for unit_weights in build([], GRID_UNITS, model_count):
        yield tuple(value / GRID_UNITS for value in unit_weights)


def _candidate_id(model_names, weights):
    parts = [
        f"{name}={weight:.4f}"
        for name, weight in zip(model_names, weights)
    ]
    return "|".join(parts)


def _named_abc_candidates():
    """요청된 고정 ABC 조합과 1/3 동일 가중치를 등록합니다."""
    return [
        ("A 단독", (1.0, 0.0, 0.0)),
        ("B 단독", (0.0, 1.0, 0.0)),
        ("C 단독", (0.0, 0.0, 1.0)),
        ("A 50%, B 50%", (0.5, 0.5, 0.0)),
        ("A 50%, C 50%", (0.5, 0.0, 0.5)),
        ("A 50%, B 25%, C 25%", (0.5, 0.25, 0.25)),
        ("A, B, C 동일 비율", (1 / 3, 1 / 3, 1 / 3)),
    ]


def _make_candidate_set(model_names, include_named_abc=False):
    candidates = {}
    for weights in _simplex_grid(len(model_names)):
        key = _weight_key(weights)
        candidates[key] = {
            "candidate_id": _candidate_id(model_names, weights),
            "model_names": tuple(model_names),
            "weights": tuple(weights),
            "recipe_names": [],
            "search_grid": "0.05 단위",
        }
    if include_named_abc:
        for recipe_name, weights in _named_abc_candidates():
            key = _weight_key(weights)
            candidate = candidates.get(key)
            if candidate is None:
                candidate = {
                    "candidate_id": _candidate_id(model_names, weights),
                    "model_names": tuple(model_names),
                    "weights": tuple(weights),
                    "recipe_names": [],
                    "search_grid": "고정 후보(0.05 격자 외)",
                }
                candidates[key] = candidate
            candidate["recipe_names"].append(recipe_name)
    return list(candidates.values())


def _candidate_prediction(matrix, weights):
    prediction = np.asarray(matrix @ np.asarray(weights, dtype=float), dtype=float)
    if not np.isfinite(prediction).all():
        raise ValueError("가중 앙상블에서 유효하지 않은 예측값이 발생했습니다.")
    return np.maximum(prediction, 0.0)


def _individual_prediction_matrix(predictions):
    """4-way 앙상블 별칭을 기존 OOF 예측 키에 연결합니다."""
    missing = [
        component_key
        for component_key in INDIVIDUAL_COMPONENT_KEYS.values()
        if component_key not in predictions
    ]
    if missing:
        raise KeyError(
            "4-way 앙상블에 필요한 예측 키가 없습니다: "
            + ", ".join(missing)
        )
    return np.column_stack(
        [
            predictions[component_key]
            for component_key in INDIVIDUAL_COMPONENT_KEYS.values()
        ]
    )


def _append_metric_rows(
    rows,
    candidate,
    actual,
    prediction,
    folds,
    previous_prices,
    price_2024,
    *,
    row_prefix,
    selection_scope,
    metric_mask=None,
    add_group_errors=True,
):
    """후보별 fold·평균/표준편차·pooled 성능을 결과표에 추가합니다."""
    fold_result, fold_means = _fold_metrics(
        actual,
        prediction,
        folds,
        metric_mask,
    )
    weights = candidate["weights"]
    weight_fields = {
        f"weight_{name}": float(weight)
        for name, weight in zip(candidate["model_names"], weights)
    }
    shared = {
        "candidate_id": candidate["candidate_id"],
        "model_set": "+".join(candidate["model_names"]),
        "recipe_names": "; ".join(candidate.get("recipe_names", [])),
        "weights_json": json.dumps(
            dict(zip(candidate["model_names"], weights)),
            sort_keys=True,
        ),
        **weight_fields,
        "search_grid": candidate.get("search_grid", ""),
        "selection_scope": selection_scope,
    }
    for fold_number, metrics in fold_result.items():
        rows.append(
            {
                "row_type": f"{row_prefix}_fold",
                **shared,
                "fold": fold_number,
                "n": metrics["n"],
                "r2": metrics["r2"],
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
            }
        )

    pooled = _pooled_metrics(actual, prediction, metric_mask)
    summary = {
        "row_type": f"{row_prefix}_summary",
        **shared,
        "fold": "all",
        "n": pooled["n"],
        **fold_means,
        "cv_r2_mean": fold_means["r2_mean"],
        "cv_r2_std": fold_means["r2_std"],
        "cv_mae_mean": fold_means["mae_mean"],
        "cv_mae_std": fold_means["mae_std"],
        "cv_rmse_mean": fold_means["rmse_mean"],
        "cv_rmse_std": fold_means["rmse_std"],
        "pooled_r2": pooled["r2"],
        "pooled_mae": pooled["mae"],
        "pooled_rmse": pooled["rmse"],
    }
    if add_group_errors:
        high_mask = price_2024 >= PRICE_THRESHOLD
        low_mask = ~high_mask
        summary["price_under_100_n"] = int(low_mask.sum())
        summary["price_under_100_rmse"] = _pooled_metrics(
            actual,
            prediction,
            low_mask,
        )["rmse"]
        summary["price_100plus_n"] = int(high_mask.sum())
        summary["price_100plus_rmse"] = _pooled_metrics(
            actual,
            prediction,
            high_mask,
        )["rmse"]
        summary.update(
            _group_error_fields(
                actual,
                prediction,
                _direction_masks(actual, previous_prices),
            )
        )
    rows.append(summary)
    return fold_result, fold_means, pooled, summary


def _evaluate_grid(
    model_names,
    matrix,
    data,
    *,
    row_prefix,
    selection_scope,
    include_named_abc=False,
    metric_mask=None,
    add_group_errors=True,
    print_progress=True,
):
    """0.05 조합 전체를 계산하고 fold 지표를 다시 가중치 선택에 사용할 수 있게 둡니다."""
    candidates = _make_candidate_set(
        model_names,
        include_named_abc=include_named_abc,
    )
    rows = []
    records = {}
    actual = data["actual"]
    folds = data["fold"]
    previous_prices = data["price_2024"]
    for index, candidate in enumerate(candidates, start=1):
        prediction = _candidate_prediction(
            matrix,
            candidate["weights"],
        )
        fold_result, means, pooled, summary = _append_metric_rows(
            rows,
            candidate,
            actual,
            prediction,
            folds,
            previous_prices,
            data["price_2024"],
            row_prefix=row_prefix,
            selection_scope=selection_scope,
            metric_mask=metric_mask,
            add_group_errors=add_group_errors,
        )
        records[candidate["candidate_id"]] = {
            "candidate": candidate,
            "prediction": prediction,
            "fold_metrics": fold_result,
            "fold_means": means,
            "pooled_metrics": pooled,
            "summary": summary,
        }
        if print_progress and (index == len(candidates) or index % 250 == 0):
            print(
                f"{row_prefix}: {index:,}/{len(candidates):,} "
                "가중치 조합 완료"
            )
    return candidates, records, rows


def _best_record(records, score_key="r2_mean"):
    """평균 fold R²가 가장 높은 후보를 고릅니다(동률은 생성 순서 유지)."""
    viable = [
        record
        for record in records.values()
        if np.isfinite(record["fold_means"].get(score_key, np.nan))
    ]
    if not viable:
        raise ValueError("유효한 5-fold 평균 R²를 계산한 가중치가 없습니다.")
    return max(viable, key=lambda record: record["fold_means"][score_key])


def _fold_weight_selection(model_names, matrix, data, candidate_records, method_name):
    """네 fold에서 가중치를 정하고 남은 fold의 OOF 예측에 적용합니다."""
    selected_predictions = np.full(len(data["actual"]), np.nan, dtype=float)
    selections = []
    rows = []
    folds = data["fold"]
    actual = data["actual"]
    for validation_fold in range(1, N_SPLITS + 1):
        training_folds = [fold for fold in range(1, N_SPLITS + 1) if fold != validation_fold]
        scored = []
        for candidate_id, record in candidate_records.items():
            fold_scores = [
                record["fold_metrics"][fold]["r2"]
                for fold in training_folds
            ]
            valid_scores = [value for value in fold_scores if np.isfinite(value)]
            if valid_scores:
                scored.append(
                    (
                        float(np.mean(valid_scores)),
                        candidate_id,
                        record,
                    )
                )
        if not scored:
            raise ValueError(
                f"{method_name} Fold {validation_fold}에서 선택 가능한 가중치가 없습니다."
            )
        # 정렬 순서는 결정적이며 최우선 선택 기준은 네 fold 평균 R²입니다.
        _, _, selected = max(scored, key=lambda item: item[0])
        mask = folds == validation_fold
        validation_prediction = _candidate_prediction(
            matrix[mask],
            selected["candidate"]["weights"],
        )
        selected_predictions[mask] = validation_prediction
        validation_metrics = _pooled_metrics(
            actual[mask],
            validation_prediction,
        )
        selections.append(
            {
                "validation_fold": validation_fold,
                "training_folds": training_folds,
                "candidate_id": selected["candidate"]["candidate_id"],
                "model_names": list(selected["candidate"]["model_names"]),
                "weights": dict(
                    zip(
                        selected["candidate"]["model_names"],
                        selected["candidate"]["weights"],
                    )
                ),
                "selection_mean_r2": float(
                    np.mean(
                        [
                            selected["fold_metrics"][fold]["r2"]
                            for fold in training_folds
                        ]
                    )
                ),
                "validation_metrics": validation_metrics,
            }
        )
        rows.append(
            {
                "row_type": "four_fold_weight_selection_test_fold",
                "method": method_name,
                "fold": validation_fold,
                "selection_training_folds": ",".join(map(str, training_folds)),
                "selected_candidate_id": selected["candidate"]["candidate_id"],
                "weights_json": json.dumps(
                    selections[-1]["weights"],
                    sort_keys=True,
                ),
                **validation_metrics,
                "selection_mean_r2": selections[-1]["selection_mean_r2"],
            }
        )
    if not np.isfinite(selected_predictions).all():
        raise AssertionError("fold별 가중 OOF 예측에 누락 행이 있습니다.")
    fold_result, fold_means = _fold_metrics(
        actual,
        selected_predictions,
        folds,
    )
    pooled = _pooled_metrics(actual, selected_predictions)
    summary = {
        "row_type": "four_fold_weight_selection_summary",
        "method": method_name,
        "fold": "all",
        **fold_means,
        "pooled_r2": pooled["r2"],
        "pooled_mae": pooled["mae"],
        "pooled_rmse": pooled["rmse"],
        "price_100plus_rmse": _pooled_metrics(
            actual,
            selected_predictions,
            data["high_mask"],
        )["rmse"],
        **_group_error_fields(
            actual,
            selected_predictions,
            _direction_masks(actual, data["price_2024"]),
        ),
    }
    rows.append(summary)
    return selected_predictions, selections, fold_result, fold_means, pooled, rows


def _segment_experiments(data, abc_matrix, abc_records):
    """저가군 grid와 고가군 고정 후보로 가격 구간별 가중치를 비교합니다."""
    actual = data["actual"]
    folds = data["fold"]
    prices = data["price_2024"]
    low_mask = prices < PRICE_THRESHOLD
    high_mask = ~low_mask
    low_records = {}
    low_rows = []
    for candidate_id, record in abc_records.items():
        if record["candidate"]["search_grid"] != "0.05 단위":
            continue
        prediction = record["prediction"]
        fold_result, fold_means = _fold_metrics(
            actual,
            prediction,
            folds,
            low_mask,
        )
        pooled = _pooled_metrics(actual, prediction, low_mask)
        low_records[candidate_id] = {
            **record,
            "fold_metrics": fold_result,
            "fold_means": fold_means,
            "pooled_metrics": pooled,
        }
        candidate = record["candidate"]
        shared = {
            "candidate_id": candidate_id,
            "model_set": "+".join(candidate["model_names"]),
            "weights_json": json.dumps(
                dict(zip(candidate["model_names"], candidate["weights"])),
                sort_keys=True,
            ),
            "selection_scope": "기준 가격 100 미만의 5-fold 평균 R²",
        }
        for fold_number, metrics in fold_result.items():
            low_rows.append(
                {
                    "row_type": "segment_low_candidate_fold",
                    **shared,
                    "fold": fold_number,
                    **metrics,
                }
            )
        low_rows.append(
            {
                "row_type": "segment_low_candidate_summary",
                **shared,
                "fold": "all",
                **fold_means,
                "pooled_r2": pooled["r2"],
                "pooled_mae": pooled["mae"],
                "pooled_rmse": pooled["rmse"],
            }
        )
    best_low = _best_record(low_records)

    fixed_high = [
        ("A 단독", {"A": 1.0, "B": 0.0, "C": 0.0}),
        ("A 50%, B 50%", {"A": 0.5, "B": 0.5, "C": 0.0}),
        ("A 50%, C 50%", {"A": 0.5, "B": 0.0, "C": 0.5}),
        ("B 50%, C 50%", {"A": 0.0, "B": 0.5, "C": 0.5}),
    ]
    high_candidate_records = []
    for recipe_name, weights_by_model in fixed_high:
        weights = tuple(weights_by_model[name] for name in ("A", "B", "C"))
        candidate = {
            "candidate_id": f"high_{recipe_name}",
            "model_names": ("A", "B", "C"),
            "weights": weights,
            "recipe_names": [recipe_name],
            "search_grid": "고가군 지정 고정 후보",
        }
        prediction = _candidate_prediction(abc_matrix, weights)
        fold_result, fold_means = _fold_metrics(
            actual,
            prediction,
            folds,
            high_mask,
        )
        pooled = _pooled_metrics(actual, prediction, high_mask)
        record = {
            "candidate": candidate,
            "prediction": prediction,
            "fold_metrics": fold_result,
            "fold_means": fold_means,
            "pooled_metrics": pooled,
        }
        high_candidate_records.append(record)
        for fold_number, metrics in fold_result.items():
            low_rows.append(
                {
                    "row_type": "segment_high_fixed_candidate_fold",
                    "candidate_id": candidate["candidate_id"],
                    "recipe_names": recipe_name,
                    "weights_json": json.dumps(weights_by_model, sort_keys=True),
                    "selection_scope": "기준 가격 100 이상, 사전 지정 후보",
                    "fold": fold_number,
                    **metrics,
                }
            )
        low_rows.append(
            {
                "row_type": "segment_high_fixed_candidate_summary",
                "candidate_id": candidate["candidate_id"],
                "recipe_names": recipe_name,
                "weights_json": json.dumps(weights_by_model, sort_keys=True),
                "selection_scope": "기준 가격 100 이상, 사전 지정 후보",
                "fold": "all",
                **fold_means,
                "pooled_r2": pooled["r2"],
                "pooled_mae": pooled["mae"],
                "pooled_rmse": pooled["rmse"],
            }
        )

    composites = []
    for high_record in high_candidate_records:
        low_weights = best_low["candidate"]["weights"]
        high_weights = high_record["candidate"]["weights"]
        prediction = np.where(
            high_mask,
            _candidate_prediction(abc_matrix, high_weights),
            _candidate_prediction(abc_matrix, low_weights),
        )
        recipe_name = high_record["candidate"]["recipe_names"][0]
        candidate = {
            "candidate_id": f"segment_low_best__high_{recipe_name}",
            "model_names": ("A", "B", "C"),
            "weights": tuple(low_weights),
            "recipe_names": [
                "저가=" + best_low["candidate"]["candidate_id"],
                "고가=" + recipe_name,
            ],
            "search_grid": "저가군 0.05 grid + 고가군 고정",
        }
        record_rows = []
        fold_result, fold_means, pooled, summary = _append_metric_rows(
            record_rows,
            candidate,
            actual,
            prediction,
            folds,
            prices,
            prices,
            row_prefix="price_segment_composite",
            selection_scope="사후 가격대별 가중치 탐색",
        )
        # 고가군 가중치는 개별 고가 예측에 별도로 기록합니다.
        summary["high_price_weights_json"] = json.dumps(
            dict(zip(("A", "B", "C"), high_weights)),
            sort_keys=True,
        )
        summary["low_price_weights_json"] = json.dumps(
            dict(zip(("A", "B", "C"), low_weights)),
            sort_keys=True,
        )
        low_rows.extend(record_rows)
        composites.append(
            {
                "candidate": candidate,
                "prediction": prediction,
                "fold_metrics": fold_result,
                "fold_means": fold_means,
                "pooled_metrics": pooled,
                "summary": summary,
                "high_weights": high_weights,
            }
        )
    best_high = _best_record(
        {
            record["candidate"]["candidate_id"]: record
            for record in high_candidate_records
        }
    )
    best_composite = max(
        composites,
        key=lambda item: item["fold_means"]["r2_mean"],
    )
    return {
        "low_best": best_low,
        "high_candidates": high_candidate_records,
        "high_best": best_high,
        "composites": composites,
        "composite_best": best_composite,
        "rows": low_rows,
        "low_mask": low_mask,
        "high_mask": high_mask,
    }


def _result_summary_record(record, model_set, selection_scope):
    candidate = record["candidate"]
    result = {
        "candidate_id": candidate["candidate_id"],
        "model_set": model_set,
        "weights": dict(zip(candidate["model_names"], candidate["weights"])),
        "selection_scope": selection_scope,
        "cv_metrics": record["fold_means"],
        "pooled_metrics": record["pooled_metrics"],
    }
    if "high_weights" in record:
        result["high_price_weights"] = dict(
            zip(candidate["model_names"], record["high_weights"])
        )
    return result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _format(value, digits=6):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "산출 불가"
    return f"{number:.{digits}f}" if np.isfinite(number) else "산출 불가"


def _build_report(data, comparison, selected, segment, fold_selection_results):
    lines = [
        "PlayWorth OOF 가중 앙상블 탐색 결과",
        "=" * 76,
        "",
        "데이터와 검증 범위",
        f"- 학습 OOF 행: {EXPECTED_TRAIN_ROWS:,}",
        f"- 학습 AppID SHA-256: {data['train_appid_sha256']}",
        f"- 기존 holdout AppID SHA-256(메타데이터 검증만): {data['holdout_appid_sha256']}",
        f"- 기존 OOF 프로토콜 서명: {data['protocol_signature']}",
        "- 기존 holdout 파일이나 holdout 정답은 읽지 않았고, 평가에도 사용하지 않았습니다.",
        "- 기존 OOF와 boosting OOF의 AppID 순서, 중복 여부, fold, 목표 가격, 기준 가격을 대조했습니다.",
        "- 기존 50:50 앙상블 예측이 저장된 RandomForest/ExtraTrees 예측의 평균인지 확인했습니다.",
        "- 가중치 후보는 저장된 OOF 예측만으로 계산했으며 새로운 회귀 모델은 학습하지 않았습니다.",
        "- 실제 가격 변화 방향은 사후 그룹 오차 계산에만 사용했습니다.",
        "",
        "전체 게임 공통 가중치 탐색",
        "- 고정 선택 기준: 5-fold 평균 R². MAE와 RMSE는 함께 보고하되 선택 기준으로 쓰지 않았습니다.",
        "- 0.05 격자의 모든 simplex 조합을 비교했고, 명시된 고정 후보와 A/B/C 동일 비율도 포함했습니다.",
        "- 4개 개별 모델 예측이 기존 OOF에 있어 RF, ET, CatBoost 변화량, LightGBM 변화량 조합도 비교했습니다.",
        "- 전체 OOF로 최적 가중치를 골랐으므로 선택 후보의 점수는 탐색용이며 낙관적 편향이 있을 수 있습니다.",
        "",
        "기존 앙상블과 선택 후보",
    ]
    for label, record in selected.items():
        metrics = record["fold_means"]
        pooled = record["pooled_metrics"]
        lines.append(
            f"- {label}: 가중치={record['candidate']['candidate_id']}; "
            f"5-fold R²={_format(metrics['r2_mean'])}±{_format(metrics['r2_std'])}, "
            f"MAE={_format(metrics['mae_mean'])}±{_format(metrics['mae_std'])}, "
            f"RMSE={_format(metrics['rmse_mean'])}±{_format(metrics['rmse_std'])}; "
            f"pooled R²/MAE/RMSE="
            f"{_format(pooled['r2'])}/{_format(pooled['mae'])}/{_format(pooled['rmse'])}"
        )
    baseline = selected["기존 A 단독"]
    best_global = selected["전체 후보 최선"]
    if best_global["fold_means"]["r2_mean"] > baseline["fold_means"]["r2_mean"]:
        lines.append("- 탐색 후보 중 기존 앙상블보다 5-fold 평균 R²가 높은 후보가 있었습니다.")
    else:
        lines.append("- 대체 후보가 기존 앙상블을 개선하지 못해 기존 50:50 앙상블 유지를 권장합니다.")

    lines.extend(["", "5-fold 평균 R² 상위 후보"])
    summary_rows = comparison.loc[
        (comparison["row_type"] == "common_grid_summary")
        & comparison["cv_r2_mean"].notna()
    ].sort_values("cv_r2_mean", ascending=False)
    for _, row in summary_rows.head(10).iterrows():
        lines.append(
            f"- {row['candidate_id']}: R²={_format(row['cv_r2_mean'])}, "
            f"MAE={_format(row['cv_mae_mean'])}, RMSE={_format(row['cv_rmse_mean'])}, "
            f"pooled R²={_format(row['pooled_r2'])}, "
            f"가격 100 이상 RMSE={_format(row['price_100plus_rmse'])}"
        )

    lines.extend(
        [
            "",
            "가격 구간별 가중치",
            f"- 2024년 기준 가격 100 미만: {int(segment['low_mask'].sum()):,}개",
            f"- 2024년 기준 가격 100 이상: {int(segment['high_mask'].sum()):,}개",
            "- 저가군 가중치는 0.05 격자 중 저가군 5-fold 평균 R²가 가장 높은 ABC 조합입니다.",
            "- 고가군은 요청된 네 가지 고정 후보만 비교했으며 추가 미세 탐색은 하지 않았습니다.",
            "- 고가군은 100개로 표본이 작으므로 그 결과와 선택은 불안정할 수 있습니다.",
        ]
    )
    for record in segment["high_candidates"]:
        lines.append(
            f"- 고가군 {record['candidate']['recipe_names'][0]}: "
            f"5-fold R²={_format(record['fold_means']['r2_mean'])}±"
            f"{_format(record['fold_means']['r2_std'])}, "
            f"RMSE={_format(record['fold_means']['rmse_mean'])}±"
            f"{_format(record['fold_means']['rmse_std'])}, "
            f"pooled RMSE={_format(record['pooled_metrics']['rmse'])}"
        )
    for record in segment["composites"]:
        lines.append(
            f"- 가격대별 결합(고가 가중치="
            f"{dict(zip(('A', 'B', 'C'), record['high_weights']))}): "
            f"가중치 저가={record['candidate']['candidate_id']}; "
            f"5-fold R²={_format(record['fold_means']['r2_mean'])}, "
            f"MAE={_format(record['fold_means']['mae_mean'])}, "
            f"RMSE={_format(record['fold_means']['rmse_mean'])}, "
            f"고가 RMSE={_format(record['summary']['price_100plus_rmse'])}"
        )

    lines.extend(
        [
            "",
            "4-fold 가중치 선택 후 나머지 fold 적용",
            "- 각 검증 fold를 제외한 나머지 4개 fold의 평균 R²로 가중치를 골랐습니다.",
            "- 이 방식은 이미 생성된 base OOF를 재활용하므로 완전한 nested CV가 아니며 독립 시험 평가도 아닙니다.",
        ]
    )
    for method_name, result in fold_selection_results.items():
        lines.append(
            f"- {method_name}: fold 평균 R²={_format(result['fold_means']['r2_mean'])}±"
            f"{_format(result['fold_means']['r2_std'])}, "
            f"MAE={_format(result['fold_means']['mae_mean'])}±"
            f"{_format(result['fold_means']['mae_std'])}, "
            f"RMSE={_format(result['fold_means']['rmse_mean'])}±"
            f"{_format(result['fold_means']['rmse_std'])}, "
            f"pooled R²/MAE/RMSE="
            f"{_format(result['pooled_metrics']['r2'])}/"
            f"{_format(result['pooled_metrics']['mae'])}/"
            f"{_format(result['pooled_metrics']['rmse'])}"
        )
        for fold_selection in result["selections"]:
            lines.append(
                f"  평가 fold {fold_selection['validation_fold']}: "
                f"선택={fold_selection['candidate_id']}, "
                f"가중치={fold_selection['weights']}, "
                f"평가 R²={_format(fold_selection['validation_metrics']['r2'])}"
            )

    lines.extend(
        [
            "",
            "실제 가격 변화 그룹 오차 (pooled OOF)",
        ]
    )
    for label, record in selected.items():
        prediction = record["prediction"]
        direction_masks = _direction_masks(data["actual"], data["price_2024"])
        group_errors = _group_error_fields(
            data["actual"],
            prediction,
            direction_masks,
        )
        lines.append(
            f"- {label}: 유지 MAE={_format(group_errors['unchanged_mae'])}, "
            f"상승 MAE={_format(group_errors['increased_mae'])}, "
            f"하락 MAE={_format(group_errors['decreased_mae'])}"
        )
    lines.extend(
        [
            "",
            "해석 주의",
            "- 모든 점수는 같은 학습 OOF 자료를 사용한 탐색 결과이며 새로운 독립 시험 성능이 아닙니다.",
            "- 전체 OOF 가중치 선택 점수는 선택 편향을 포함할 수 있습니다.",
            "- 4-fold 선택 방식도 base OOF 생성 과정의 fold 간 학습 의존성 때문에 완전한 nested CV로 볼 수 없습니다.",
            "- 가격 구간별 모델은 가격 100 이상 여부(2024년 기준)만 gate로 쓰며 실제 2025년 결과는 사용하지 않습니다.",
            "- 최종 모델 저장, 서비스 연결, holdout 평가 및 새 회귀 모델 학습은 수행하지 않았습니다.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_outputs(result_text, comparison, best_weights, oof_predictions):
    """배타적으로 새 파일만 생성하고 중간 저장 실패 시 이번 파일만 정리합니다."""
    created = []
    try:
        with RESULT_PATH.open("x", encoding="utf-8") as file:
            created.append(RESULT_PATH)
            file.write(result_text)
        with COMPARISON_PATH.open("x", encoding="utf-8", newline="") as file:
            created.append(COMPARISON_PATH)
            comparison.to_csv(file, index=False, encoding="utf-8-sig")
        with BEST_WEIGHTS_PATH.open("x", encoding="utf-8") as file:
            created.append(BEST_WEIGHTS_PATH)
            json.dump(
                _json_safe(best_weights),
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            file.write("\n")
        with BLENDED_OOF_PATH.open("x", encoding="utf-8", newline="") as file:
            created.append(BLENDED_OOF_PATH)
            oof_predictions.to_csv(file, index=False, encoding="utf-8-sig")
    except Exception:
        for path in created:
            try:
                path.unlink()
            except OSError as cleanup_error:
                print(
                    f"불완전 결과 정리 실패({path.name}): "
                    f"{type(cleanup_error).__name__}: {cleanup_error}",
                    file=sys.stderr,
                )
        raise


def run_optimization():
    """저장된 OOF 예측만 검증·결합하고 비교 결과를 작성합니다."""
    _check_outputs_do_not_exist()
    data = _load_and_validate_oof_data()
    actual = data["actual"]
    folds = data["fold"]
    predictions = data["predictions"]
    abc_names = ("A", "B", "C")
    abc_matrix = np.column_stack([predictions[name] for name in abc_names])
    comparison_rows = []
    print("A/B/C 전체 OOF 0.05 격자와 지정 후보를 비교합니다.")
    abc_candidates, abc_records, abc_rows = _evaluate_grid(
        abc_names,
        abc_matrix,
        data,
        row_prefix="common_grid",
        selection_scope="전체 OOF 가중치 탐색",
        include_named_abc=True,
    )
    comparison_rows.extend(abc_rows)
    best_abc = _best_record(abc_records)

    individual_candidates = []
    individual_records = {}
    individual_rows = []
    if data["has_individual_models"]:
        individual_names = tuple(INDIVIDUAL_COMPONENT_KEYS)
        individual_matrix = _individual_prediction_matrix(predictions)
        print("RF/ET/CatBoost/LightGBM 개별 예측의 4-way 격자를 비교합니다.")
        (
            individual_candidates,
            individual_records,
            individual_rows,
        ) = _evaluate_grid(
            individual_names,
            individual_matrix,
            data,
            row_prefix="individual_four_model_grid",
            selection_scope="전체 OOF 가중치 탐색(개별 4모델)",
        )
        comparison_rows.extend(individual_rows)
        best_individual = _best_record(individual_records)
    else:
        individual_names = ()
        individual_matrix = None
        best_individual = None

    # 4개 학습 fold에서 고른 가중치를 나머지 fold에 적용하는 보조 분석입니다.
    print("4-fold 가중치 선택 후 잔여 fold 적용 결과를 계산합니다.")
    abc_fold_prediction, abc_fold_selections, abc_fold_result, abc_fold_means, abc_fold_pooled, abc_fold_rows = (
        _fold_weight_selection(
            abc_names,
            abc_matrix,
            data,
            abc_records,
            "A/B/C",
        )
    )
    comparison_rows.extend(abc_fold_rows)
    fold_selection_results = {
        "A/B/C 4-fold 선택": {
            "prediction": abc_fold_prediction,
            "selections": abc_fold_selections,
            "fold_result": abc_fold_result,
            "fold_means": abc_fold_means,
            "pooled_metrics": abc_fold_pooled,
        }
    }
    individual_fold_prediction = None
    individual_fold_selections = []
    if individual_records:
        (
            individual_fold_prediction,
            individual_fold_selections,
            individual_fold_result,
            individual_fold_means,
            individual_fold_pooled,
            individual_fold_rows,
        ) = _fold_weight_selection(
            individual_names,
            individual_matrix,
            data,
            individual_records,
            "RF/ET/CB/LGB",
        )
        comparison_rows.extend(individual_fold_rows)
        fold_selection_results["개별 4모델 4-fold 선택"] = {
            "prediction": individual_fold_prediction,
            "selections": individual_fold_selections,
            "fold_result": individual_fold_result,
            "fold_means": individual_fold_means,
            "pooled_metrics": individual_fold_pooled,
        }

    segment = _segment_experiments(data, abc_matrix, abc_records)
    comparison_rows.extend(segment["rows"])

    # 기존 A 단독도 후보표에 포함되며, 모든 선택은 fold 평균 R²만으로 수행합니다.
    baseline_record = abc_records[
        _candidate_id(abc_names, (1.0, 0.0, 0.0))
    ]
    static_alternatives = list(abc_records.values())
    if individual_records:
        static_alternatives.extend(individual_records.values())
    best_static = max(
        static_alternatives,
        key=lambda record: record["fold_means"]["r2_mean"],
    )
    best_segment = segment["composite_best"]
    best_overall = max(
        [best_static, best_segment],
        key=lambda record: record["fold_means"]["r2_mean"],
    )
    oof_predictions = pd.DataFrame(
        {
            "appid": data["appid"],
            "game_name": data["game_name"],
            "fold": folds,
            "price_2024": data["price_2024"],
            "actual_price_2025": actual,
            "existing_ensemble_predicted_price": predictions["A"],
            "catboost_delta_predicted_price": predictions["B"],
            "lightgbm_delta_predicted_price": predictions["C"],
            "best_common_abc_predicted_price": best_abc["prediction"],
            "best_common_abc_candidate_id": best_abc["candidate"]["candidate_id"],
            "best_static_candidate_predicted_price": best_static["prediction"],
            "best_static_candidate_id": best_static["candidate"]["candidate_id"],
            "four_fold_selected_abc_predicted_price": abc_fold_prediction,
            "price_segment_selected_predicted_price": best_segment["prediction"],
            "price_segment_candidate_id": best_segment["candidate"]["candidate_id"],
            "best_overall_candidate_predicted_price": best_overall["prediction"],
            "best_overall_candidate_id": best_overall["candidate"]["candidate_id"],
        }
    )
    if data["has_individual_models"]:
        oof_predictions["random_forest_predicted_price"] = predictions["RF"]
        oof_predictions["delta_extra_trees_predicted_price"] = predictions["ET"]
        oof_predictions["best_individual_four_model_predicted_price"] = (
            best_individual["prediction"]
        )
        oof_predictions["best_individual_four_model_candidate_id"] = (
            best_individual["candidate"]["candidate_id"]
        )
        oof_predictions["four_fold_selected_individual_predicted_price"] = (
            individual_fold_prediction
        )

    actual_change = _direction_masks(actual, data["price_2024"])
    oof_predictions["actual_price_change_direction"] = np.where(
        actual_change["unchanged"],
        "유지",
        np.where(actual_change["increased"], "상승", "하락"),
    )
    comparison = pd.DataFrame(comparison_rows)

    baseline_metrics = baseline_record["fold_means"]
    best_metrics = best_overall["fold_means"]
    if best_metrics["r2_mean"] <= baseline_metrics["r2_mean"]:
        print("OOF 탐색에서 기존 50:50 앙상블보다 개선된 공통 후보가 없어 기존 모델 유지 권고")
    else:
        print("OOF 탐색에서 기존 앙상블보다 높은 5-fold 평균 R² 후보를 찾았습니다.")

    selected_summary = {
        "기존 A 단독": baseline_record,
        "전체 공통 ABC 최선": best_abc,
        "전체 고정 가중치 최선": best_static,
        "가격대별 결합 최선": best_segment,
        "전체 후보 최선": best_overall,
    }
    if best_individual is not None:
        selected_summary["개별 4모델 최선"] = best_individual
    report = _build_report(
        data,
        comparison,
        selected_summary,
        segment,
        fold_selection_results,
    )

    best_weights = {
        "experiment": "OOF-only weighted blending",
        "selection_criterion": "5-fold mean R2; MAE and RMSE reported as secondary metrics",
        "oof_validation": {
            "train_rows": EXPECTED_TRAIN_ROWS,
            "folds": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "train_appid_sha256": data["train_appid_sha256"],
            "holdout_appid_sha256_metadata_only": data["holdout_appid_sha256"],
            "protocol_signature": data["protocol_signature"],
            "holdout_read_or_evaluated": False,
            "base_oof_scores_used_for_weight_selection": True,
            "selection_scores_are_exploratory": True,
        },
        "candidate_sets": {
            "common_abc_grid_count": len(abc_candidates),
            "individual_four_model_grid_count": len(individual_candidates),
            "individual_four_model_available": data["has_individual_models"],
            "individual_model_name_to_prediction_key": INDIVIDUAL_COMPONENT_KEYS,
        },
        "baseline_existing_ensemble": _result_summary_record(
            baseline_record,
            "A/B/C",
            "기존 50:50 앙상블 A 단독",
        ),
        "best_common_abc": _result_summary_record(
            best_abc,
            "A/B/C",
            "전체 학습 OOF 탐색",
        ),
        "best_individual_four_model": (
            _result_summary_record(
                best_individual,
                "RF/ET/CB/LGB",
                "전체 학습 OOF 탐색",
            )
            if best_individual is not None
            else None
        ),
        "best_static_candidate_overall": _result_summary_record(
            best_static,
            "+".join(best_static["candidate"]["model_names"]),
            "전체 공통 가중치 탐색",
        ),
        "best_overall_candidate_including_price_segments": _result_summary_record(
            best_overall,
            "+".join(best_overall["candidate"]["model_names"]),
            "전체 가중치 및 가격대별 후보 중 5-fold 평균 R² 최선",
        ),
        "keep_existing_ensemble_if_not_improved": (
            best_metrics["r2_mean"] <= baseline_metrics["r2_mean"]
        ),
        "price_segment_experiment": {
            "threshold_price_2024": PRICE_THRESHOLD,
            "under_threshold_count": int(segment["low_mask"].sum()),
            "at_or_above_threshold_count": int(segment["high_mask"].sum()),
            "low_price_best_weights": dict(
                zip(
                    segment["low_best"]["candidate"]["model_names"],
                    segment["low_best"]["candidate"]["weights"],
                )
            ),
            "high_price_fixed_candidates": [
                {
                    "name": item["candidate"]["recipe_names"][0],
                    "weights": dict(
                        zip(
                            item["candidate"]["model_names"],
                            item["candidate"]["weights"],
                        )
                    ),
                    "cv_metrics": item["fold_means"],
                    "pooled_metrics": item["pooled_metrics"],
                }
                for item in segment["high_candidates"]
            ],
            "best_high_group_candidate": _result_summary_record(
                segment["high_best"],
                "A/B/C, 고가군만",
                "고가군 지정 고정 후보 중 5-fold 평균 R²",
            ),
            "best_segment_composite": _result_summary_record(
                best_segment,
                "A/B/C, gated by 2024 price",
                "저가군 grid + 고가군 고정 후보",
            ),
            "high_group_weight_search_limited_to_fixed_candidates": True,
        },
        "four_fold_weight_selection": {
            "not_nested_cv": True,
            "caveat": (
                "OOF rows used for selecting weights may come from component "
                "models trained with the held-out fold; this is not independent evaluation."
            ),
            "abc": {
                "selections": abc_fold_selections,
                "cv_metrics": abc_fold_means,
                "pooled_metrics": abc_fold_pooled,
            },
            "individual_four_model": (
                {
                    "selections": individual_fold_selections,
                    "cv_metrics": individual_fold_means,
                    "pooled_metrics": individual_fold_pooled,
                }
                if individual_fold_prediction is not None
                else None
            ),
        },
    }

    print("비교 결과와 OOF 행을 새 파일로 저장합니다.")
    _write_outputs(report, comparison, best_weights, oof_predictions)
    print(report)
    print(
        "저장 완료: "
        + ", ".join(path.name for path in OUTPUT_PATHS)
    )
    return comparison, oof_predictions, best_weights


def main():
    try:
        run_optimization()
    except FileExistsError as error:
        print(f"실행 중단: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    except Exception as error:
        print(
            f"OOF 가중치 탐색 실패: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    main()
