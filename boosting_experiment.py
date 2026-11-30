"""CatBoost와 LightGBM의 학습 데이터 OOF 성능을 비교합니다."""

import ctypes
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from ensemble_price import _read_reference_split
from error_analysis import (
    OOF_PATH as ERROR_ANALYSIS_OOF_PATH,
    _expected_fold_numbers,
    _load_and_validate_configuration,
    _load_and_validate_existing_oof,
    _load_expected_split_hashes,
    _protocol_signature,
)
from expanded_price_features import (
    REQUIRED_INPUT_COLUMNS,
    FoldAwareCategoryEncoder,
    FoldMedianImputer,
    build_expanded_feature_frame,
)
from train_expanded_price import (
    EXPECTED_HOLDOUT_ROWS,
    EXPECTED_TRAIN_ROWS,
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
COMPARISON_PATH = PROJECT_FOLDER / "boosting_model_comparison.csv"
OOF_PATH = PROJECT_FOLDER / "boosting_oof_predictions.csv"
RESULT_PATH = PROJECT_FOLDER / "boosting_experiment_result.txt"
PARAMS_PATH = PROJECT_FOLDER / "boosting_model_params.json"

OUTPUT_PATHS = (RESULT_PATH, COMPARISON_PATH, OOF_PATH, PARAMS_PATH)

# 네 모델은 fold별로 순서대로 학습하여 메모리와 병렬 작업량을 제한합니다.
MODEL_PARAMETERS = {
    "CatBoost 직접 가격": {
        "library": "catboost",
        "target_type": "price",
        "params": {
            "iterations": 300,
            "depth": 6,
            "learning_rate": 0.05,
            "random_seed": RANDOM_STATE,
            "thread_count": 2,
            "verbose": False,
            "allow_writing_files": False,
            "loss_function": "RMSE",
        },
    },
    "CatBoost 가격 변화량": {
        "library": "catboost",
        "target_type": "delta",
        "params": {
            "iterations": 300,
            "depth": 6,
            "learning_rate": 0.05,
            "random_seed": RANDOM_STATE,
            "thread_count": 2,
            "verbose": False,
            "allow_writing_files": False,
            "loss_function": "RMSE",
        },
    },
    "LightGBM 직접 가격": {
        "library": "lightgbm",
        "target_type": "price",
        "params": {
            "n_estimators": 300,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "random_state": RANDOM_STATE,
            "n_jobs": 2,
            "verbosity": -1,
            "objective": "regression_l2",
        },
    },
    "LightGBM 가격 변화량": {
        "library": "lightgbm",
        "target_type": "delta",
        "params": {
            "n_estimators": 300,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "random_state": RANDOM_STATE,
            "n_jobs": 2,
            "verbosity": -1,
            "objective": "regression_l2",
        },
    },
}

BASELINE_MODEL_NAME = "기존 50:50 앙상블 OOF"
PRICE_BANDS = [
    "(0, 5)",
    "[5, 10)",
    "[10, 20)",
    "[20, 40)",
    "[40, 60)",
    "[60, 100)",
    "[100, +inf)",
]
CHANGE_DIRECTIONS = ("유지", "상승", "하락")


def _check_output_paths():
    """기존 결과 파일이 있으면 학습 전에 중단합니다."""
    existing = [path for path in OUTPUT_PATHS if path.exists()]
    if existing:
        raise FileExistsError(
            "기존 결과 파일은 덮어쓰지 않습니다. 실행을 중단합니다: "
            + ", ".join(path.name for path in existing)
        )


def _load_training_identity(split_summary, expected_hashes, raw_train, y_train):
    """2024년 AppID와 게임명, 2025년 목표만 읽어 학습 행 순서를 재현합니다."""
    may_headers = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_headers = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_columns = {
        key: find_column(may_headers, key)
        for key in ("appid", "name", "price")
    }
    march_columns = {
        key: find_column(march_headers, key)
        for key in ("appid", "price")
    }
    if any(value is None for value in may_columns.values()):
        raise KeyError("2024년 CSV에 AppID, name, price 열이 필요합니다.")
    if any(value is None for value in march_columns.values()):
        raise KeyError("2025년 CSV에 AppID와 목표 price 열이 필요합니다.")

    may_data = pd.read_csv(
        MAY_PATH,
        usecols=list(dict.fromkeys(may_columns.values())),
        low_memory=False,
    ).rename(
        columns={
            may_columns["appid"]: "appid",
            may_columns["name"]: "game_name",
            may_columns["price"]: "price_2024",
        }
    )
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=list(dict.fromkeys(march_columns.values())),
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
        "may_2024": int(may_data["appid"].dropna().duplicated().sum()),
        "march_2025": int(march_data["appid"].dropna().duplicated().sum()),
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
    joined["price_2024"] = pd.to_numeric(joined["price_2024"], errors="coerce")
    joined["actual_price_2025"] = pd.to_numeric(
        joined["actual_price_2025"],
        errors="coerce",
    )
    candidates = joined.loc[joined["price_2024"].gt(0)].copy()
    candidates = candidates.loc[
        candidates["actual_price_2025"].notna()
        & candidates["actual_price_2025"].ge(0)
    ].copy()
    if len(candidates) != split_summary.get("candidate_rows"):
        raise AssertionError("AppID 재현용 후보 행 수가 기존 데이터 분할과 다릅니다.")

    # 인덱스만 나누어 기존 학습 행 순서를 재현하고 holdout의 가격은 사용하지 않습니다.
    train_positions, holdout_positions = train_test_split(
        np.arange(len(candidates)),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    training = candidates.iloc[train_positions].reset_index(drop=True)
    holdout_appids = candidates.iloc[holdout_positions]["appid"]
    train_hash = _appid_hash(training["appid"])
    holdout_hash = _appid_hash(holdout_appids)
    if train_hash != expected_hashes["train_appid_sha256"]:
        raise AssertionError("학습 AppID 체크섬이 기존 결과와 다릅니다.")
    if holdout_hash != expected_hashes["holdout_appid_sha256"]:
        raise AssertionError("holdout AppID 체크섬이 기존 결과와 다릅니다.")
    if split_summary.get("train_appid_sha256") != train_hash:
        raise AssertionError("데이터 로더와 metadata의 학습 AppID 순서가 다릅니다.")
    if split_summary.get("holdout_appid_sha256") != holdout_hash:
        raise AssertionError("데이터 로더와 metadata의 holdout AppID가 다릅니다.")
    if len(training) != EXPECTED_TRAIN_ROWS:
        raise AssertionError("재현한 학습 행 수가 예상값과 다릅니다.")
    if len(training["appid"].unique()) != len(training):
        raise AssertionError("학습 AppID가 고유하지 않습니다.")
    if not np.allclose(
        training["price_2024"].to_numpy(dtype=float),
        raw_train["price_2024"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("재현한 기준 가격과 학습 입력의 순서가 다릅니다.")
    if not np.allclose(
        training["actual_price_2025"].to_numpy(dtype=float),
        np.asarray(y_train, dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise AssertionError("재현한 목표 가격과 학습 target의 순서가 다릅니다.")

    identity = training[
        ["appid", "game_name", "price_2024", "actual_price_2025"]
    ].copy()
    del joined, candidates, may_data, march_data, training
    return identity, train_hash, holdout_hash


def _appid_hash(appids):
    """분할의 AppID 순서를 기존 실험과 같은 SHA-256으로 바꿉니다."""
    content = "\n".join(str(appid) for appid in appids)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _load_model_constructors():
    """각 boosting 라이브러리를 개별 확인해 한쪽 실패가 다른 쪽을 막지 않게 합니다."""
    constructors = {}
    versions = {}
    import_errors = {}
    try:
        import catboost

        constructors["catboost"] = catboost.CatBoostRegressor
        versions["catboost"] = catboost.__version__
    except Exception as error:
        import_errors["catboost"] = f"{type(error).__name__}: {error}"
    try:
        import lightgbm

        constructors["lightgbm"] = lightgbm.LGBMRegressor
        versions["lightgbm"] = lightgbm.__version__
    except Exception as error:
        import_errors["lightgbm"] = f"{type(error).__name__}: {error}"
    return constructors, versions, import_errors


def _new_model(model_name, constructors):
    """모델 이름에 맞는 고정 설정의 회귀기를 생성합니다."""
    model_spec = MODEL_PARAMETERS[model_name]
    constructor = constructors[model_spec["library"]]
    return constructor(**model_spec["params"])


def _clip_price_predictions(values, model_name):
    """예측 가격은 유한한 값인지 확인한 뒤 0 이상으로 제한합니다."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError(f"{model_name}에서 유한하지 않은 예측값이 발생했습니다.")
    return np.maximum(values, 0.0)


def _metrics(actual, predicted):
    """실제 가격 단위의 R², MAE, RMSE를 계산합니다."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def _mean_std(values):
    """5개 fold 지표의 평균과 표본 표준편차를 계산합니다."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    return (
        float(np.mean(values)),
        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
    )


def _memory_peak_mb():
    """현재 프로세스의 최대 RSS를 플랫폼에서 제공하는 방법으로 조회합니다."""
    try:
        if os.name == "nt":
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            process = kernel32.GetCurrentProcess()
            succeeded = psapi.GetProcessMemoryInfo(
                process,
                ctypes.byref(counters),
                counters.cb,
            )
            if succeeded:
                return counters.PeakWorkingSetSize / (1024 * 1024)
        else:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS returns bytes; Linux and other common POSIX systems return KiB.
            if sys.platform == "darwin":
                return peak / (1024 * 1024)
            return peak / 1024
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        return None
    return None


def _price_band_labels(prices):
    """기준 가격을 보고서에 지정된 일곱 구간 중 하나로 분류합니다."""
    prices = np.asarray(prices, dtype=float)
    labels = np.select(
        [
            prices < 5,
            prices < 10,
            prices < 20,
            prices < 40,
            prices < 60,
            prices < 100,
        ],
        PRICE_BANDS[:-1],
        default=PRICE_BANDS[-1],
    )
    return labels


def _change_direction_labels(previous_prices, actual_prices):
    """실제 가격 변화 방향은 사후 그룹 분석에서만 계산합니다."""
    previous_prices = np.asarray(previous_prices, dtype=float)
    actual_prices = np.asarray(actual_prices, dtype=float)
    return np.where(
        actual_prices == previous_prices,
        "유지",
        np.where(actual_prices > previous_prices, "상승", "하락"),
    )


def _group_metrics(actual, predicted, mask, total_sse):
    """그룹별 오차와 전체 제곱 오차에 대한 기여도를 계산합니다."""
    count = int(mask.sum())
    if count == 0:
        return {
            "count": 0,
            "r2": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "squared_error": 0.0,
            "squared_error_share": 0.0 if total_sse > 0 else np.nan,
        }
    group_actual = actual[mask]
    group_predicted = predicted[mask]
    residuals = group_predicted - group_actual
    group_sse = float(np.dot(residuals, residuals))
    can_calculate_r2 = count >= 2 and np.var(group_actual) > 0
    return {
        "count": count,
        "r2": (
            float(r2_score(group_actual, group_predicted))
            if can_calculate_r2
            else np.nan
        ),
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(np.square(residuals)))),
        "squared_error": group_sse,
        "squared_error_share": (
            group_sse / total_sse * 100.0 if total_sse > 0 else np.nan
        ),
    }


def _build_group_summary(actual, previous_prices, predictions, complete_models):
    """가격 구간과 실제 변화 방향별 OOF 성능을 만듭니다."""
    assignments = {
        "기준 가격 구간": _price_band_labels(previous_prices),
        "실제 가격 변화": _change_direction_labels(previous_prices, actual),
    }
    ordered_groups = {
        "기준 가격 구간": PRICE_BANDS,
        "실제 가격 변화": list(CHANGE_DIRECTIONS),
    }
    rows = []
    for model_name, predicted in predictions.items():
        if model_name != BASELINE_MODEL_NAME and not complete_models[model_name]:
            continue
        predicted = np.asarray(predicted, dtype=float)
        if not np.isfinite(predicted).all():
            continue
        residuals = predicted - actual
        total_sse = float(np.dot(residuals, residuals))
        for group_type, labels in assignments.items():
            for group_name in ordered_groups[group_type]:
                mask = labels == group_name
                rows.append(
                    {
                        "model": model_name,
                        "group_type": group_type,
                        "group": group_name,
                        **_group_metrics(actual, predicted, mask, total_sse),
                    }
                )
    return pd.DataFrame(rows)


def _load_and_validate_data():
    """기존 학습 분할과 이전 앙상블 OOF를 모두 검증합니다."""
    expected_hashes = _load_expected_split_hashes()
    _, rf_params, delta_params = _load_and_validate_configuration()
    reference_hashes = _read_reference_split()
    if reference_hashes != expected_hashes:
        raise AssertionError("기존 앙상블 결과 파일의 split 체크섬이 일치하지 않습니다.")

    print("기존 50,732/12,683 분할과 AppID 체크섬을 검증합니다.")
    raw_train, y_series, split_summary = load_training_data()
    if (
        split_summary["train_rows"] != EXPECTED_TRAIN_ROWS
        or split_summary["holdout_rows"] != EXPECTED_HOLDOUT_ROWS
        or split_summary["appid_split_matches"] is not True
    ):
        raise AssertionError("기존 학습/holdout 분할을 재현하지 못했습니다.")
    if split_summary["train_appid_sha256"] != expected_hashes["train_appid_sha256"]:
        raise AssertionError("학습 AppID SHA-256이 기존 기록과 다릅니다.")
    if split_summary["holdout_appid_sha256"] != expected_hashes["holdout_appid_sha256"]:
        raise AssertionError("holdout AppID SHA-256이 기존 기록과 다릅니다.")
    if list(raw_train.columns) != REQUIRED_INPUT_COLUMNS:
        raise AssertionError("확장 모델의 입력 열 목록 또는 순서가 다릅니다.")
    assert_no_leakage(raw_train.columns)

    y_train = y_series.to_numpy(dtype=float)
    if not np.isfinite(y_train).all():
        raise ValueError("학습 목표 가격에 NaN 또는 무한대가 있습니다.")
    previous_prices = raw_train["price_2024"].to_numpy(dtype=float)
    if not np.isfinite(previous_prices).all() or (previous_prices <= 0).any():
        raise ValueError("학습 기준 가격은 유한한 양수여야 합니다.")

    identity, train_hash, holdout_hash = _load_training_identity(
        split_summary,
        expected_hashes,
        raw_train,
        y_train,
    )
    expected_folds = _expected_fold_numbers(len(raw_train))
    protocol_signature = _protocol_signature(
        train_hash,
        rf_params,
        delta_params,
    )
    print("기존 OOF의 AppID, fold, 목표값, 모델 설정 서명을 검증합니다.")
    existing_oof = _load_and_validate_existing_oof(
        identity,
        raw_train,
        y_train,
        expected_folds,
        protocol_signature,
    )
    baseline_predictions = existing_oof[
        "ensemble_predicted_price"
    ].to_numpy(dtype=float)
    return {
        "raw_train": raw_train,
        "y_train": y_train,
        "previous_prices": previous_prices,
        "identity": identity,
        "fold_numbers": expected_folds,
        "baseline_predictions": baseline_predictions,
        "split_summary": split_summary,
        "train_hash": train_hash,
        "holdout_hash": holdout_hash,
        "protocol_signature": protocol_signature,
        "rf_params": rf_params,
        "delta_params": delta_params,
    }


def _run_cross_validation(data, constructors, import_errors):
    """각 fold에서 전처리를 한 번 fit하고 네 모델에 재사용합니다."""
    raw_train = data["raw_train"]
    y_train = data["y_train"]
    previous_prices = data["previous_prices"]
    fold_numbers = data["fold_numbers"]
    delta_target = y_train - previous_prices
    model_names = list(MODEL_PARAMETERS)
    predictions = {
        name: np.full(len(raw_train), np.nan, dtype=np.float64)
        for name in model_names
    }
    fold_metrics = {}
    fold_seconds = {}
    failures = {name: [] for name in model_names}
    for name in model_names:
        library = MODEL_PARAMETERS[name]["library"]
        if library in import_errors:
            failures[name].append(
                {
                    "fold": None,
                    "error": f"{library} import 실패: {import_errors[library]}",
                }
            )
            print(f"[실패] {name}: {failures[name][-1]['error']}")

    expanded_rows = build_expanded_feature_frame(raw_train)
    if len(expanded_rows) != len(raw_train):
        raise AssertionError("확장 특성 생성 중 학습 행 수가 달라졌습니다.")
    if set(expanded_rows.columns).intersection(
        {"appid", "name", "price_2025", "price_change", "target_delta"}
    ):
        raise AssertionError("확장 특성에 식별자 또는 미래 정보가 포함되었습니다.")

    splitter = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    validation_counts = np.zeros(len(raw_train), dtype=np.int8)
    for fold_number, (train_indices, valid_indices) in enumerate(
        splitter.split(raw_train),
        start=1,
    ):
        started_fold = time.perf_counter()
        if np.any(validation_counts[valid_indices] != 0):
            raise AssertionError("한 행이 둘 이상의 fold에서 검증에 쓰였습니다.")
        validation_counts[valid_indices] += 1
        if not np.all(fold_numbers[valid_indices] == fold_number):
            raise AssertionError("KFold와 검증된 기존 OOF fold 번호가 다릅니다.")
        print(f"\n===== Fold {fold_number}/{N_SPLITS} =====")
        try:
            expanded_train = expanded_rows.iloc[train_indices]
            expanded_valid = expanded_rows.iloc[valid_indices]
            encoder = FoldAwareCategoryEncoder().fit(expanded_train)
            encoded_train = encoder.transform(expanded_train)
            encoded_valid = encoder.transform(expanded_valid)
            imputer = FoldMedianImputer().fit(encoded_train)
            matrix_train = imputer.transform(encoded_train)
            matrix_valid = imputer.transform(encoded_valid)
            if not np.isfinite(matrix_train).all() or not np.isfinite(
                matrix_valid
            ).all():
                raise ValueError("fold 전처리 후 특성 행렬에 유한하지 않은 값이 있습니다.")
        except Exception as error:
            reason = f"전처리 실패: {type(error).__name__}: {error}"
            print(f"[실패] Fold {fold_number}: {reason}")
            for name in model_names:
                if MODEL_PARAMETERS[name]["library"] not in import_errors:
                    failures[name].append(
                        {"fold": fold_number, "error": reason}
                    )
            continue

        y_fold = y_train[train_indices]
        delta_fold = delta_target[train_indices]
        previous_valid = previous_prices[valid_indices]
        actual_valid = y_train[valid_indices]
        for model_name in model_names:
            library = MODEL_PARAMETERS[model_name]["library"]
            if library in import_errors:
                continue
            print(f"{model_name}: 학습 및 예측 중...")
            started_model = time.perf_counter()
            try:
                model = _new_model(model_name, constructors)
                target_type = MODEL_PARAMETERS[model_name]["target_type"]
                fit_target = y_fold if target_type == "price" else delta_fold
                model.fit(matrix_train, fit_target)
                raw_prediction = np.asarray(
                    model.predict(matrix_valid),
                    dtype=float,
                ).reshape(-1)
                if not np.isfinite(raw_prediction).all():
                    raise ValueError("회귀기가 유한하지 않은 예측값을 반환했습니다.")
                if target_type == "delta":
                    raw_prediction = previous_valid + raw_prediction
                price_prediction = _clip_price_predictions(
                    raw_prediction,
                    model_name,
                )
                if len(price_prediction) != len(valid_indices):
                    raise AssertionError("검증 fold의 행 수와 예측 수가 다릅니다.")
                if np.isfinite(predictions[model_name][valid_indices]).any():
                    raise AssertionError("OOF 예측값이 중복 저장되려고 합니다.")
                predictions[model_name][valid_indices] = price_prediction
                fold_metrics[(model_name, fold_number)] = _metrics(
                    actual_valid,
                    price_prediction,
                )
                fold_seconds[(model_name, fold_number)] = (
                    time.perf_counter() - started_model
                )
                print(
                    f"  완료: R²={fold_metrics[(model_name, fold_number)]['r2']:.6f}, "
                    f"MAE={fold_metrics[(model_name, fold_number)]['mae']:.6f}, "
                    f"RMSE={fold_metrics[(model_name, fold_number)]['rmse']:.6f}, "
                    f"경과={fold_seconds[(model_name, fold_number)]:.1f}초"
                )
                del model
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                failures[model_name].append(
                    {"fold": fold_number, "error": reason}
                )
                print(f"  [실패] {model_name}: {reason}")
            finally:
                gc.collect()

        print(f"Fold {fold_number} 전체 경과: {time.perf_counter() - started_fold:.1f}초")
        del (
            expanded_train,
            expanded_valid,
            encoded_train,
            encoded_valid,
            matrix_train,
            matrix_valid,
            encoder,
            imputer,
        )
        gc.collect()

    if not np.all(validation_counts == 1):
        raise AssertionError("모든 학습 행이 정확히 한 번씩 검증되지 않았습니다.")
    complete_models = {
        name: (
            not failures[name]
            and np.isfinite(predictions[name]).all()
            and all((name, fold) in fold_metrics for fold in range(1, N_SPLITS + 1))
        )
        for name in model_names
    }
    return predictions, fold_metrics, fold_seconds, failures, complete_models


def _comparison_tables(data, predictions, fold_metrics, fold_seconds, failures, complete_models):
    """fold 지표, 평균·표준편차, pooled 지표를 비교표로 만듭니다."""
    actual = data["y_train"]
    previous_prices = data["previous_prices"]
    fold_numbers = data["fold_numbers"]
    prediction_map = {BASELINE_MODEL_NAME: data["baseline_predictions"]}
    prediction_map.update(predictions)
    all_names = [BASELINE_MODEL_NAME, *MODEL_PARAMETERS]
    rows = []
    pooled_metrics = {}
    fold_metric_map = dict(fold_metrics)

    for fold_number in range(1, N_SPLITS + 1):
        mask = fold_numbers == fold_number
        baseline_fold_metrics = _metrics(
            actual[mask],
            data["baseline_predictions"][mask],
        )
        fold_metric_map[(BASELINE_MODEL_NAME, fold_number)] = baseline_fold_metrics
        rows.append(
            {
                "row_type": "fold",
                "model": BASELINE_MODEL_NAME,
                "fold": fold_number,
                "status": "성공(기존 OOF 검증)",
                **baseline_fold_metrics,
                "fit_predict_seconds": 0.0,
            }
        )
        for name in MODEL_PARAMETERS:
            status = "성공" if (name, fold_number) in fold_metrics else "실패"
            metric_values = fold_metrics.get((name, fold_number), {})
            failure_text = "; ".join(
                item["error"]
                for item in failures[name]
                if item["fold"] in (None, fold_number)
            )
            rows.append(
                {
                    "row_type": "fold",
                    "model": name,
                    "fold": fold_number,
                    "status": status,
                    **metric_values,
                    "fit_predict_seconds": fold_seconds.get(
                        (name, fold_number),
                        np.nan,
                    ),
                    "error_message": failure_text,
                }
            )

    for name in all_names:
        if name == BASELINE_MODEL_NAME or complete_models[name]:
            pooled_metrics[name] = _metrics(actual, prediction_map[name])
            model_fold_metrics = [
                fold_metric_map[(name, fold)]
                for fold in range(1, N_SPLITS + 1)
            ]
            means_and_stds = {}
            for metric in ("r2", "mae", "rmse"):
                mean_value, std_value = _mean_std(
                    [item[metric] for item in model_fold_metrics]
                )
                means_and_stds[f"{metric}_mean"] = mean_value
                means_and_stds[f"{metric}_std"] = std_value
            status = "성공"
        else:
            pooled_metrics[name] = {
                "r2": np.nan,
                "mae": np.nan,
                "rmse": np.nan,
            }
            means_and_stds = {
                f"{metric}_{suffix}": np.nan
                for metric in ("r2", "mae", "rmse")
                for suffix in ("mean", "std")
            }
            status = "실패 또는 불완전 OOF"
        all_errors = "; ".join(item["error"] for item in failures.get(name, []))
        rows.append(
            {
                "row_type": "summary",
                "model": name,
                "fold": "전체",
                "status": status,
                **means_and_stds,
                "pooled_r2": pooled_metrics[name]["r2"],
                "pooled_mae": pooled_metrics[name]["mae"],
                "pooled_rmse": pooled_metrics[name]["rmse"],
                "fit_predict_seconds": (
                    0.0
                    if name == BASELINE_MODEL_NAME
                    else sum(
                        value
                        for (model, _), value in fold_seconds.items()
                        if model == name
                    )
                ),
                "error_message": all_errors,
            }
        )
    return pd.DataFrame(rows), pooled_metrics, prediction_map


def _format_metric(value, digits=6):
    """보고서에서 유효한 수치는 고정 자릿수, 누락값은 안내 문구로 표시합니다."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "산출 불가"
    if not math.isfinite(number):
        return "산출 불가"
    return f"{number:.{digits}f}"


def _build_report(data, comparison, group_summary, pooled_metrics, failures,
                  complete_models, versions, elapsed_seconds, peak_mb):
    """실제 수행한 CV 결과와 검증 범위를 한국어로 기록합니다."""
    lines = [
        "PlayWorth CatBoost / LightGBM OOF 비교 실험",
        "=" * 76,
        "",
        "실험 및 데이터 검증",
        f"- 학습 행: {len(data['y_train']):,}",
        f"- 기존 holdout 행(이번 실험에서 성능 평가하지 않음): {EXPECTED_HOLDOUT_ROWS:,}",
        f"- KFold: n_splits={N_SPLITS}, shuffle=True, random_state={RANDOM_STATE}",
        f"- 학습 AppID SHA-256: {data['train_hash']}",
        f"- holdout AppID SHA-256(분할 확인만): {data['holdout_hash']}",
        "- holdout 가격은 기존 후보 필터와 AppID 분할 재현에만 관여했고, 모델 학습·OOF·성능 계산에는 사용하지 않았습니다.",
        "- 기존 holdout의 성능 지표를 계산하지 않았습니다.",
        "- 기존 OOF의 AppID 순서, fold 번호, 2025년 목표값, 모델 설정 서명을 검증했습니다.",
        f"- 기존 OOF 프로토콜 서명: {data['protocol_signature']}",
        "- 입력은 기존 확장 특성의 2024년 5월 열만 사용했습니다.",
        "- 2025년 값은 목표 가격으로만 사용했으며 실제 변화 방향은 사후 그룹 분석에만 사용했습니다.",
        "- 범주 인코더와 결측값 대체기는 각 fold의 학습 데이터에서만 fit했습니다.",
        "- 각 fold의 확장 전처리 결과를 네 모델이 재사용했습니다.",
        "",
        "고정 모델 설정",
    ]
    for name, spec in MODEL_PARAMETERS.items():
        lines.append(
            f"- {name} ({spec['library']} {versions.get(spec['library'], '사용 불가')}): "
            f"{spec['params']}"
        )
    lines.extend(
        [
            "- 네 모델 모두 제곱 오차 기반 손실을 사용했습니다.",
            "- 변화량 모델은 예측 변화량을 2024년 기준 가격에 더하고 최종 가격을 0 이상으로 제한했습니다.",
            "",
            "전체 학습 데이터 OOF 성능 (실제 가격 단위)",
            "모델 | 5-fold R² 평균±표준편차 | 5-fold MAE 평균±표준편차 | "
            "5-fold RMSE 평균±표준편차 | pooled OOF R² / MAE / RMSE",
        ]
    )
    for name in [BASELINE_MODEL_NAME, *MODEL_PARAMETERS]:
        summary = comparison.loc[
            (comparison["row_type"] == "summary")
            & (comparison["model"] == name)
        ]
        if summary.empty:
            continue
        row = summary.iloc[0]
        lines.append(
            f"- {name} [{row['status']}]: "
            f"{_format_metric(row.get('r2_mean'))}±{_format_metric(row.get('r2_std'))} | "
            f"{_format_metric(row.get('mae_mean'))}±{_format_metric(row.get('mae_std'))} | "
            f"{_format_metric(row.get('rmse_mean'))}±{_format_metric(row.get('rmse_std'))} | "
            f"{_format_metric(row.get('pooled_r2'))} / "
            f"{_format_metric(row.get('pooled_mae'))} / "
            f"{_format_metric(row.get('pooled_rmse'))}"
        )
    lines.extend(["", "Fold별 OOF 지표"])
    for name in [BASELINE_MODEL_NAME, *MODEL_PARAMETERS]:
        lines.append(f"- {name}")
        model_rows = comparison.loc[
            (comparison["row_type"] == "fold")
            & (comparison["model"] == name)
        ]
        for _, row in model_rows.iterrows():
            if row["status"].startswith("성공"):
                lines.append(
                    f"  Fold {row['fold']}: R²={_format_metric(row.get('r2'))}, "
                    f"MAE={_format_metric(row.get('mae'))}, "
                    f"RMSE={_format_metric(row.get('rmse'))}, "
                    f"시간={_format_metric(row.get('fit_predict_seconds'), 1)}초"
                )
            else:
                lines.append(
                    f"  Fold {row['fold']}: 실패 - {row.get('error_message', '')}"
                )

    lines.extend(["", "가격 구간 및 실제 가격 변화 방향별 OOF 오차"])
    if group_summary.empty:
        lines.append("- 완료된 모델이 없어 그룹별 지표를 계산하지 못했습니다.")
    else:
        for group_type, group_order in (
            ("기준 가격 구간", PRICE_BANDS),
            ("실제 가격 변화", CHANGE_DIRECTIONS),
        ):
            lines.append(f"- {group_type}: 그룹 R² / MAE / RMSE / 전체 SSE 기여율")
            for name in [BASELINE_MODEL_NAME, *MODEL_PARAMETERS]:
                if name != BASELINE_MODEL_NAME and not complete_models[name]:
                    continue
                lines.append(f"  {name}")
                rows = group_summary.loc[
                    (group_summary["model"] == name)
                    & (group_summary["group_type"] == group_type)
                ]
                for group_name in group_order:
                    selected = rows.loc[rows["group"] == group_name]
                    if selected.empty:
                        continue
                    row = selected.iloc[0]
                    lines.append(
                        f"    {group_name} (n={int(row['count']):,}): "
                        f"{_format_metric(row['r2'])} / "
                        f"{_format_metric(row['mae'])} / "
                        f"{_format_metric(row['rmse'])} / "
                        f"{_format_metric(row['squared_error_share'], 2)}%"
                    )
        lines.append(
            "- R²는 그룹 표본이 2개 미만이거나 목표 가격 분산이 0이면 산출하지 않았습니다."
        )
    lines.extend(
        [
            "",
            "해석상 주의",
            "- pooled OOF 지표는 모든 학습 행의 OOF 예측을 한데 모아 계산했고, fold 평균과 별도로 보고했습니다.",
            "- 같은 5-fold 자료에서 모델 성능을 비교하므로 CV 결과를 바탕으로 모델을 고르면 선택 편향이 생길 수 있습니다.",
            "- 이 실험은 새로운 독립 시험 성능을 제공하지 않습니다. 기존 holdout 평가는 수행하지 않았습니다.",
            "- 가격 구간 및 변화 방향 결과는 사후 오차 분석이며 예측 입력에 포함되지 않습니다.",
            "",
            "오류 및 실행 자원",
        ]
    )
    any_failures = False
    for name in MODEL_PARAMETERS:
        if failures[name]:
            any_failures = True
            lines.append(f"- {name}: 실패")
            for failure in failures[name]:
                lines.append(
                    f"  fold={failure['fold']}: {failure['error']}"
                )
        else:
            lines.append(f"- {name}: 5개 fold 모두 완료")
    if not any_failures:
        lines.append("- 모델별 학습 오류가 발생하지 않았습니다.")
    lines.extend(
        [
            f"- 전체 실행 시간(데이터 준비 포함): {elapsed_seconds:.1f}초",
            "- 프로세스 최대 메모리 사용량: "
            + (f"{peak_mb:.1f} MiB" if peak_mb is not None else "측정 불가"),
            "",
            "결과 파일",
            f"- {RESULT_PATH.name}",
            f"- {COMPARISON_PATH.name}",
            f"- {OOF_PATH.name}",
            f"- {PARAMS_PATH.name}",
        ]
    )
    return "\n".join(lines) + "\n"


def _json_safe(value):
    """JSON 저장 시 NumPy 값과 산출 불가 수치를 안전하게 변환합니다."""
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


def _write_new_outputs(result_text, comparison, oof_frame, group_summary,
                       data, versions, elapsed_seconds, peak_mb, failures,
                       complete_models, pooled_metrics):
    """새 결과 파일만 배타적으로 생성해 기존 파일을 덮어쓰지 않습니다."""
    params = {
        "experiment": "CatBoost and LightGBM direct-price and delta-price OOF",
        "data": {
            "train_rows": EXPECTED_TRAIN_ROWS,
            "holdout_rows": EXPECTED_HOLDOUT_ROWS,
            "random_state": RANDOM_STATE,
            "n_splits": N_SPLITS,
            "shuffle": True,
            "train_appid_sha256": data["train_hash"],
            "holdout_appid_sha256": data["holdout_hash"],
            "holdout_target_evaluated": False,
            "input_columns": REQUIRED_INPUT_COLUMNS,
            "existing_oof_protocol_signature": data["protocol_signature"],
        },
        "models": {
            name: {
                "library": spec["library"],
                "library_version": versions.get(spec["library"]),
                "target_type": spec["target_type"],
                "parameters": spec["params"],
                "status": "success" if complete_models[name] else "failed_or_incomplete",
                "failures": failures[name],
                "pooled_oof_metrics": pooled_metrics[name],
            }
            for name, spec in MODEL_PARAMETERS.items()
        },
        "existing_ensemble": {
            "status": "validated_and_compared",
            "pooled_oof_metrics": pooled_metrics[BASELINE_MODEL_NAME],
        },
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "peak_memory_mib": peak_mb,
        },
        "output_shapes": {
            "comparison_rows": len(comparison),
            "oof_rows": len(oof_frame),
            "group_summary_rows": len(group_summary),
        },
    }

    # 파일을 x 모드로 열어 실행 도중 다른 결과가 생겨도 덮어쓰지 않습니다.
    created_paths = []
    try:
        with RESULT_PATH.open("x", encoding="utf-8") as file:
            created_paths.append(RESULT_PATH)
            file.write(result_text)
        with COMPARISON_PATH.open("x", encoding="utf-8", newline="") as file:
            created_paths.append(COMPARISON_PATH)
            comparison.to_csv(file, index=False, encoding="utf-8-sig")
        with OOF_PATH.open("x", encoding="utf-8", newline="") as file:
            created_paths.append(OOF_PATH)
            oof_frame.to_csv(file, index=False, encoding="utf-8-sig")
        with PARAMS_PATH.open("x", encoding="utf-8") as file:
            created_paths.append(PARAMS_PATH)
            json.dump(
                _json_safe(params),
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            file.write("\n")
    except Exception:
        # 이번 실행에서 만든 파일만 정리해 불완전한 결과 세트를 남기지 않습니다.
        for path in created_paths:
            try:
                path.unlink()
            except OSError as cleanup_error:
                print(
                    f"결과 파일 정리 실패({path.name}): "
                    f"{type(cleanup_error).__name__}: {cleanup_error}",
                    file=sys.stderr,
                )
        raise


def run_experiment():
    """고정한 네 모델의 5-fold OOF를 계산하고 결과 파일을 생성합니다."""
    _check_output_paths()
    started_total = time.perf_counter()
    constructors, versions, import_errors = _load_model_constructors()
    for library, error in import_errors.items():
        print(f"[라이브러리 오류] {library}: {error}", file=sys.stderr)

    data = _load_and_validate_data()
    print("학습 데이터의 확장 특성을 생성합니다.")
    predictions, fold_metrics, fold_seconds, failures, complete_models = (
        _run_cross_validation(data, constructors, import_errors)
    )
    comparison, pooled_metrics, prediction_map = _comparison_tables(
        data,
        predictions,
        fold_metrics,
        fold_seconds,
        failures,
        complete_models,
    )

    actual = data["y_train"]
    previous_prices = data["previous_prices"]
    identity = data["identity"]
    oof_frame = pd.DataFrame(
        {
            "appid": identity["appid"].astype("string"),
            "game_name": identity["game_name"].astype("string"),
            "fold": data["fold_numbers"],
            "price_2024": previous_prices,
            "actual_price_2025": actual,
            "actual_price_change": actual - previous_prices,
            "existing_ensemble_predicted_price": data["baseline_predictions"],
        }
    )
    for name in MODEL_PARAMETERS:
        safe_column = (
            "catboost_direct"
            if name == "CatBoost 직접 가격"
            else "catboost_delta"
            if name == "CatBoost 가격 변화량"
            else "lightgbm_direct"
            if name == "LightGBM 직접 가격"
            else "lightgbm_delta"
        )
        oof_frame[f"{safe_column}_predicted_price"] = predictions[name]
        oof_frame[f"{safe_column}_prediction_error"] = (
            predictions[name] - actual
        )
    oof_frame["existing_ensemble_prediction_error"] = (
        data["baseline_predictions"] - actual
    )

    group_summary = _build_group_summary(
        actual,
        previous_prices,
        prediction_map,
        complete_models,
    )
    group_comparison = group_summary.copy()
    if not group_comparison.empty:
        group_comparison.insert(0, "row_type", "group")
        group_comparison["fold"] = ""
        group_comparison["status"] = "성공"
        comparison = pd.concat(
            [comparison, group_comparison],
            ignore_index=True,
            sort=False,
        )
    elapsed_seconds = time.perf_counter() - started_total
    peak_mb = _memory_peak_mb()
    report = _build_report(
        data,
        comparison,
        group_summary,
        pooled_metrics,
        failures,
        complete_models,
        versions,
        elapsed_seconds,
        peak_mb,
    )

    print("\n전체 학습 데이터 OOF 요약")
    for name, metrics in pooled_metrics.items():
        status = (
            "완료"
            if name == BASELINE_MODEL_NAME or complete_models[name]
            else "불완전"
        )
        print(
            f"- {name} [{status}]: "
            f"R²={_format_metric(metrics['r2'])}, "
            f"MAE={_format_metric(metrics['mae'])}, "
            f"RMSE={_format_metric(metrics['rmse'])}"
        )
    print(f"전체 실행 시간: {elapsed_seconds:.1f}초")
    print(
        "최대 메모리 사용량: "
        + (f"{peak_mb:.1f} MiB" if peak_mb is not None else "측정 불가")
    )
    print("결과 파일을 새로 생성합니다.")
    _write_new_outputs(
        report,
        comparison,
        oof_frame,
        group_summary,
        data,
        versions,
        elapsed_seconds,
        peak_mb,
        failures,
        complete_models,
        pooled_metrics,
    )
    print(report)
    return comparison, oof_frame, group_summary


def main():
    try:
        run_experiment()
    except FileExistsError as error:
        print(f"실행 중단: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    except Exception as error:
        print(
            f"실험을 완료하지 못했습니다: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        raise


if __name__ == "__main__":
    main()
