import json
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from price_features import (
    DEFAULT_REFERENCE_DATE,
    PREDICTOR_NAMES,
    RAW_INPUT_COLUMNS,
    count_list_parse_failures,
    make_price_pipeline,
)


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
SELECTED_PARAMS_PATH = PROJECT_FOLDER / "final_price_params.json"
TEXT_RESULT_PATH = PROJECT_FOLDER / "final_evaluation_result.txt"
COMPARISON_PATH = PROJECT_FOLDER / "final_evaluation_comparison.csv"
MODEL_FOLDER = PROJECT_FOLDER / "models"
MODEL_PATH = MODEL_FOLDER / "price_model.joblib"
MODEL_METADATA_PATH = MODEL_FOLDER / "price_model_metadata.json"

EXPECTED_TRAIN_ROWS = 50_732
EXPECTED_TEST_ROWS = 12_683
EXPECTED_PARAMETERS = {
    "n_estimators": 80,
    "max_depth": 18,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.7,
}
PREDICTION_TARGET_PERIOD = "2025-03 dataset snapshot"


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 이름을 찾습니다."""
    return next(
        (column for column in columns if column.casefold() == expected_name.casefold()),
        None,
    )


def normalize_appid(values):
    """숫자형 appid와 숫자 문자열 appid를 같은 형식으로 맞춥니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_numeric = (values.isna() | numeric_values.notna()).all()
    all_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_numeric and all_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def load_and_split_data():
    """두 연도 자료를 결합하고 기존과 같은 데이터 분할을 수행합니다."""
    may_columns = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_columns = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_id_column = find_column(may_columns, "appid")
    march_id_column = find_column(march_columns, "appid")
    may_price_column = find_column(may_columns, "price")
    march_price_column = find_column(march_columns, "price")

    missing_may_columns = [
        column for column in PREDICTOR_NAMES if column not in may_columns
    ]
    if may_id_column is None:
        missing_may_columns.append("AppID/appid")
    if may_price_column is None:
        missing_may_columns.append("price")
    if missing_may_columns:
        raise KeyError(f"2024년 CSV에 필요한 열이 없습니다: {missing_may_columns}")
    if march_id_column is None or march_price_column is None:
        raise KeyError("2025년 CSV에 appid 또는 price 열이 없습니다.")

    may_read_columns = list(
        dict.fromkeys([may_id_column, may_price_column] + PREDICTOR_NAMES)
    )
    may_data = pd.read_csv(MAY_PATH, usecols=may_read_columns, low_memory=False)
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=[march_id_column, march_price_column],
        low_memory=False,
    )
    may_rows = len(may_data)
    march_rows = len(march_data)
    may_appid_dtype = str(may_data[may_id_column].dtype)
    march_appid_dtype = str(march_data[march_id_column].dtype)
    missing_appids = {
        "may_2024": int(may_data[may_id_column].isna().sum()),
        "march_2025": int(march_data[march_id_column].isna().sum()),
    }

    may_data = may_data.rename(
        columns={may_id_column: "appid", may_price_column: "price_2024"}
    )
    march_data = march_data.rename(
        columns={march_id_column: "appid", march_price_column: "price_2025"}
    )
    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])

    duplicate_appids = {
        "may_2024": int(may_data["appid"].dropna().duplicated().sum()),
        "march_2025": int(march_data["appid"].dropna().duplicated().sum()),
    }
    if any(duplicate_appids.values()):
        raise ValueError(
            "appid 중복으로 일대일 결합이 불가능합니다. 중복을 임의 제거하지 "
            f"않았습니다: {duplicate_appids}"
        )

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

    # 이전 가격은 양수로 제한하고, 목표 가격 0은 무료 전환 결과로 유지합니다.
    prior_price_games = joined.loc[joined["price_2024"].gt(0)].copy()
    valid_target = (
        prior_price_games["price_2025"].notna()
        & prior_price_games["price_2025"].ge(0)
    )
    training_data = prior_price_games.loc[valid_target].copy()

    # X에는 2024년 입력 열만 둡니다. AppID와 2025년의 다른 열은 사용하지 않습니다.
    X = training_data[RAW_INPUT_COLUMNS].copy()
    y = training_data["price_2025"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )
    if len(X_train) != EXPECTED_TRAIN_ROWS or len(X_test) != EXPECTED_TEST_ROWS:
        raise ValueError(
            "기존 분할 크기와 다릅니다. "
            f"학습용 {len(X_train):,}/{EXPECTED_TRAIN_ROWS:,}, "
            f"시험용 {len(X_test):,}/{EXPECTED_TEST_ROWS:,}"
        )

    data_summary = {
        "may_rows": may_rows,
        "march_rows": march_rows,
        "joined_rows": len(joined),
        "candidate_rows": len(training_data),
        "may_appid_dtype": may_appid_dtype,
        "march_appid_dtype": march_appid_dtype,
        "missing_appids": missing_appids,
        "duplicate_appids": duplicate_appids,
        "prior_price_excluded": int(len(joined) - len(prior_price_games)),
        "invalid_target_excluded": int(len(prior_price_games) - len(training_data)),
        "target_zero_rows": int(training_data["price_2025"].eq(0).sum()),
        "list_parse_failures": count_list_parse_failures(training_data),
    }
    return X_train, X_test, y_train, y_test, data_summary


def evaluate_predictions(y_true, predictions, previous_prices):
    """전체·가격 변경·가격 유지 그룹의 실제 오차를 계산합니다."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    previous = np.asarray(previous_prices, dtype=float)
    changed_mask = actual != previous
    unchanged_mask = ~changed_mask

    changed_actual = actual[changed_mask]
    changed_predictions = predicted[changed_mask]
    unchanged_actual = actual[unchanged_mask]
    unchanged_predictions = predicted[unchanged_mask]

    return {
        "r2": float(r2_score(actual, predicted)),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "changed_mae": float(
            mean_absolute_error(changed_actual, changed_predictions)
        )
        if changed_mask.any()
        else None,
        "changed_rmse": float(
            np.sqrt(mean_squared_error(changed_actual, changed_predictions))
        )
        if changed_mask.any()
        else None,
        "unchanged_mae": float(
            mean_absolute_error(unchanged_actual, unchanged_predictions)
        )
        if unchanged_mask.any()
        else None,
        "changed_games": int(changed_mask.sum()),
        "unchanged_games": int(unchanged_mask.sum()),
    }


def json_safe_value(value):
    """시험 예시 행을 JSON에 저장할 수 있는 기본 자료형으로 바꿉니다."""
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def main():
    """최종 모델을 학습하고 시험 세트 평가 및 저장 결과를 만듭니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with SELECTED_PARAMS_PATH.open("r", encoding="utf-8") as file:
        selected_document = json.load(file)
    if selected_document.get("selected_algorithm") != "Refined Random Forest":
        raise ValueError("final_price_params.json의 선택 알고리즘이 다릅니다.")
    parameters = selected_document.get("best_hyperparameters")
    if parameters != EXPECTED_PARAMETERS:
        raise ValueError(
            "최종 JSON의 하이퍼파라미터가 요청한 설정과 다릅니다: "
            f"{parameters}"
        )

    X_train, X_test, y_train, y_test, data_summary = load_and_split_data()
    print(
        f"데이터 분할 확인: 학습용 {len(X_train):,}개, "
        f"시험용 {len(X_test):,}개",
        flush=True,
    )
    print("학습용 데이터에만 전처리기와 Random Forest를 fit합니다.", flush=True)

    regressor = RandomForestRegressor(
        **parameters,
        random_state=42,
        n_jobs=-1,
    )
    model = make_price_pipeline(
        regressor,
        reference_date=DEFAULT_REFERENCE_DATE,
    )
    model.fit(X_train, y_train)

    # 시험 자료는 학습에 사용하지 않고 한 번만 변환·예측하여 최종 평가합니다.
    predictions = model.predict(X_test)
    previous_prices = pd.to_numeric(X_test["price_2024"], errors="coerce")
    model_metrics = evaluate_predictions(y_test, predictions, previous_prices)
    persistence_predictions = previous_prices.to_numpy()
    persistence_metrics = evaluate_predictions(
        y_test,
        persistence_predictions,
        previous_prices,
    )

    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)
    example_input = {
        column: json_safe_value(value)
        for column, value in X_test.iloc[0].items()
    }
    verification_reference_prediction = float(predictions[0])

    metadata = {
        "model_name": "PlayWorth 2025 March price predictor",
        "algorithm": "Refined Random Forest",
        "hyperparameters": {
            **parameters,
            "random_state": 42,
            "n_jobs": -1,
        },
        "model_file": str(MODEL_PATH.relative_to(PROJECT_FOLDER)),
        "target": "price_2025",
        "target_unit": "원본 CSV의 price 단위; 통화/정의는 확인되지 않음",
        "training_reference_date": DEFAULT_REFERENCE_DATE,
        "prediction_target_period": PREDICTION_TARGET_PERIOD,
        "raw_input_features": RAW_INPUT_COLUMNS,
        "feature_processing": {
            "release_date": "2024-05-31 기준 경과 일수",
            "genres_and_categories": "ast.literal_eval 후 학습 범주 기준 다중 레이블 원-핫 인코딩",
            "supported_languages": "리스트 항목 개수",
            "num_reviews_total": "log1p 및 리뷰 존재 여부 변수",
            "pct_pos_total": "리뷰 수가 결측 또는 0 이하이면 결측 처리",
            "missing_values": "학습 자료 기준 중간값 또는 최빈값 대체",
            "unknown_categories": "학습 시 알 수 없던 범주는 인코딩에서 무시",
        },
        "cross_validation_reference": {
            "r2_mean": selected_document["cross_validation_performance"]["r2_mean"],
            "description": "선택에 사용한 학습 자료의 5-fold CV 결과이며 최종 시험 성능이 아님",
        },
        "final_test_performance": model_metrics,
        "persistence_baseline_test_performance": persistence_metrics,
        "data": {
            **data_summary,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_test_split": {
                "train_size": 0.80,
                "test_size": 0.20,
                "random_state": 42,
            },
            "test_set_used_for_model_fit": False,
            "test_set_used_for_additional_tuning_or_model_selection": False,
        },
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "limitations": {
            "price_comparability": "두 시점 가격의 단위·통화·정의가 같은지는 확인되지 않았습니다.",
            "temporal_generalization": (
                "2024년 5월과 2025년 3월 자료만 사용했으므로 실제 미래 시점에 대한 "
                "시간적 일반화 성능은 검증되지 않았습니다."
            ),
        },
        "serialization_check": {
            "input": example_input,
            "prediction_before_save": verification_reference_prediction,
            "source": "최종 시험 자료의 첫 행; 모델 선택이 아닌 저장 전후 로드 검증에만 사용",
            "absolute_tolerance": 1e-12,
        },
    }

    # 전체 전처리 Pipeline과 모델을 함께 저장하므로 저장된 객체만으로 예측할 수 있습니다.
    joblib.dump(model, MODEL_PATH)
    MODEL_METADATA_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    comparison = pd.DataFrame(
        [
            {"model": "Final Random Forest", **model_metrics},
            {"model": "Persistence Baseline", **persistence_metrics},
        ]
    )
    comparison.to_csv(COMPARISON_PATH, index=False, encoding="utf-8")

    changed_goal_met = model_metrics["r2"] >= 0.80
    report_lines = [
        "PlayWorth 2025년 가격 예측 최종 시험 평가",
        "=" * 62,
        "",
        "데이터 및 분할",
        f"2024년 5월 원본 행 수: {data_summary['may_rows']:,}",
        f"2025년 3월 원본 행 수: {data_summary['march_rows']:,}",
        f"appid 내부 결합 행 수: {data_summary['joined_rows']:,}",
        f"2024년 가격 양수가 아니어서 제외: {data_summary['prior_price_excluded']:,}",
        f"유효하지 않은 2025년 목표 가격 제외: {data_summary['invalid_target_excluded']:,}",
        f"가격 0인 2025년 게임(유지): {data_summary['target_zero_rows']:,}",
        f"학습용 데이터: {len(X_train):,}개 (80%)",
        f"시험용 데이터: {len(X_test):,}개 (20%)",
        "random_state=42; 기존 데이터 순서와 동일한 train_test_split을 사용했습니다.",
        "appid 자료형: "
        f"2024년 {data_summary['may_appid_dtype']}, "
        f"2025년 {data_summary['march_appid_dtype']}",
        f"중복 appid: {data_summary['duplicate_appids']}",
        f"리스트 파싱 실패 수: {data_summary['list_parse_failures']}",
        "",
        "학습·전처리",
        "모델은 학습용 전체 자료에만 fit했고, 시험 자료는 predict에만 사용했습니다.",
        f"알고리즘: RandomForestRegressor; 하이퍼파라미터: {parameters}",
        f"기준 날짜: {DEFAULT_REFERENCE_DATE}; 예측 대상 기간: {PREDICTION_TARGET_PERIOD}",
        f"원본 입력 변수: {RAW_INPUT_COLUMNS}",
        "출시 후 경과 일수·장르·카테고리·지원 언어 수·리뷰 파생 변수는 "
        "price_features.py의 공통 Pipeline에서 생성했습니다.",
        "",
        "기존 교차검증 참고값 (최종 시험값과 구분)",
        f"학습용 5-fold CV 평균 R²: "
        f"{metadata['cross_validation_reference']['r2_mean']:.12f}",
        "",
        "최종 시험 자료 모델 성능",
        json.dumps(model_metrics, ensure_ascii=False, indent=2),
        "",
        "최종 시험 자료 Persistence Baseline 성능",
        json.dumps(persistence_metrics, ensure_ascii=False, indent=2),
        "",
        f"최종 시험 R² 0.80 이상: {'달성' if changed_goal_met else '미달성'} "
        f"(판정에 사용한 원값: {model_metrics['r2']:.15f})",
        "시험 결과를 바탕으로 추가 튜닝, 모델 변경, 이상치 제거 또는 분할 변경을 하지 않았습니다.",
        "",
        "한계",
        "두 시점 가격의 단위·통화·정의가 같은지는 확인되지 않았습니다.",
        "두 시점의 자료만 사용했으므로 실제 미래 가격에 대한 시간적 일반화 성능은 검증되지 않았습니다.",
        "시험 R²는 독립된 holdout 성능이며, 기존 CV 평균 R²와 서로 다른 평가값입니다.",
        "",
        "저장된 전체 Pipeline은 joblib.load() 후 원본 입력 행을 바로 예측할 수 있습니다.",
        f"모델 파일: {MODEL_PATH}",
        f"모델 메타데이터: {MODEL_METADATA_PATH}",
        f"평가 비교 CSV: {COMPARISON_PATH}",
        f"전체 결과 텍스트: {TEXT_RESULT_PATH}",
    ]
    report = "\n".join(report_lines)
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
