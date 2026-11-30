import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
FIRST_TUNING_PARAMS_PATH = PROJECT_FOLDER / "best_price_params.json"
TEXT_RESULT_PATH = PROJECT_FOLDER / "refinement_result.txt"
COMPARISON_PATH = PROJECT_FOLDER / "refinement_comparison.csv"
FINAL_PARAMS_PATH = PROJECT_FOLDER / "final_price_params.json"
RF_SEARCH_PATH = PROJECT_FOLDER / "refinement_random_forest_search.csv"
EXTRA_TREES_SEARCH_PATH = PROJECT_FOLDER / "refinement_extra_trees_search.csv"

REFERENCE_DATE = pd.Timestamp("2024-05-31")
EXPECTED_TRAIN_ROWS = 50_732
EXPECTED_TEST_ROWS = 12_683

# 2024년 5월에 알 수 있었던 속성만 예측 입력값으로 사용합니다.
PREDICTOR_NAMES = [
    "release_date",
    "required_age",
    "dlc_count",
    "achievements",
    "windows",
    "mac",
    "linux",
    "genres",
    "categories",
    "supported_languages",
    "pct_pos_total",
    "num_reviews_total",
]
NUMERIC_FEATURES = [
    "price_2024",
    "days_since_release_2024",
    "required_age",
    "dlc_count",
    "achievements",
    "supported_language_count",
    "pct_pos_total",
    "num_reviews_log1p",
]
BINARY_FEATURES = ["windows", "mac", "linux", "review_exists"]


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 열 이름을 찾습니다."""
    return next(
        (column for column in columns if column.casefold() == expected_name.casefold()),
        None,
    )


def normalize_appid(values):
    """숫자형 또는 숫자 문자열 appid를 같은 형식으로 맞춥니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_numeric = (values.isna() | numeric_values.notna()).all()
    all_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_numeric and all_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def parse_string_list(value):
    """eval 대신 ast.literal_eval을 사용해 리스트 문자열을 안전하게 읽습니다."""
    if not isinstance(value, str):
        return [], not pd.isna(value)

    try:
        parsed_value = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return [], True

    if isinstance(parsed_value, list) and all(
        isinstance(item, str) for item in parsed_value
    ):
        return parsed_value, False
    return [], True


def normalize_label_rows(values):
    """다중 레이블 인코더가 받을 레이블 리스트를 꺼냅니다."""
    if isinstance(values, pd.DataFrame):
        rows = values.iloc[:, 0].tolist()
    elif isinstance(values, pd.Series):
        rows = values.tolist()
    else:
        array = np.asarray(values, dtype=object)
        rows = array[:, 0].tolist() if array.ndim == 2 else array.tolist()

    return [list(row) if isinstance(row, (list, tuple, set)) else [] for row in rows]


class MultiLabelOneHotEncoder(BaseEstimator, TransformerMixin):
    """학습 fold에서 본 장르·카테고리를 여러 개의 0/1 열로 바꿉니다."""

    def fit(self, X, _y=None):
        _ = _y
        self.encoder_ = MultiLabelBinarizer()
        self.encoder_.fit(normalize_label_rows(X))
        self.known_labels_ = set(self.encoder_.classes_)
        return self

    def transform(self, X):
        if not hasattr(self, "encoder_"):
            raise RuntimeError("인코더를 먼저 fit해야 합니다.")

        rows = normalize_label_rows(X)
        # 학습 fold에 없던 범주는 걸러 내어 알 수 없는 범주에도 대응합니다.
        known_rows = [
            [label for label in row if label in self.known_labels_]
            for row in rows
        ]
        return self.encoder_.transform(known_rows)


def make_preprocessor():
    """결측값 대체와 숫자 스케일링, 리스트 인코딩을 하나로 묶습니다."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="most_frequent"))]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
            ("genres", MultiLabelOneHotEncoder(), ["genres"]),
            ("categories", MultiLabelOneHotEncoder(), ["categories"]),
        ],
        remainder="drop",
    )


def make_pipeline(regressor):
    """전처리와 모델을 연결해 각 fold의 학습 데이터에서만 fit합니다."""
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("regressor", regressor),
        ]
    )


def load_and_prepare_data():
    """두 연도 자료를 결합하고 기존과 같은 학습·시험 분할을 만듭니다."""
    may_columns = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_columns = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_id_column = find_column(may_columns, "appid")
    march_id_column = find_column(march_columns, "appid")
    may_price_column = find_column(may_columns, "price")
    march_price_column = find_column(march_columns, "price")
    may_name_column = find_column(may_columns, "name")

    missing_columns = [
        column for column in PREDICTOR_NAMES if column not in may_columns
    ]
    if may_price_column is None:
        missing_columns.append("price")
    if may_id_column is None:
        missing_columns.append("AppID/appid")
    if may_name_column is None:
        missing_columns.append("name")
    if missing_columns:
        raise KeyError(f"2024년 CSV에서 필요한 열이 없습니다: {missing_columns}")
    if march_id_column is None or march_price_column is None:
        raise KeyError("2025년 CSV에 appid 또는 price 열이 없습니다.")

    may_read_columns = list(
        dict.fromkeys(
            [may_id_column, may_name_column, may_price_column] + PREDICTOR_NAMES
        )
    )
    may_data = pd.read_csv(MAY_PATH, usecols=may_read_columns, low_memory=False)
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=[march_id_column, march_price_column],
        low_memory=False,
    )
    may_appid_dtype = str(may_data[may_id_column].dtype)
    march_appid_dtype = str(march_data[march_id_column].dtype)
    may_missing_appids = int(may_data[may_id_column].isna().sum())
    march_missing_appids = int(march_data[march_id_column].isna().sum())

    may_data = may_data.rename(
        columns={
            may_id_column: "appid",
            may_name_column: "name_2024",
            may_price_column: "price_2024",
        }
    )
    march_data = march_data.rename(
        columns={
            march_id_column: "appid",
            march_price_column: "price_2025",
        }
    )
    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])

    may_duplicate_rows = int(may_data["appid"].dropna().duplicated().sum())
    march_duplicate_rows = int(march_data["appid"].dropna().duplicated().sum())
    if may_duplicate_rows or march_duplicate_rows:
        raise ValueError(
            "appid 중복으로 일대일 결합을 보장할 수 없습니다. "
            f"2024년 {may_duplicate_rows:,}행, 2025년 {march_duplicate_rows:,}행"
        )

    may_data = may_data.loc[may_data["appid"].notna()].copy()
    march_data = march_data.loc[march_data["appid"].notna()].copy()
    joined = may_data.merge(
        march_data[["appid", "price_2025"]],
        on="appid",
        how="inner",
        validate="one_to_one",
    )

    # 가격 결측과 숫자 변환 실패는 제외하되, 2025년 가격 0은 보존합니다.
    joined["price_2024"] = pd.to_numeric(joined["price_2024"], errors="coerce")
    joined["price_2025"] = pd.to_numeric(joined["price_2025"], errors="coerce")
    prior_price_mask = joined["price_2024"].gt(0)
    prior_price_excluded = int((~prior_price_mask).sum())
    prior_price_games = joined.loc[prior_price_mask].copy()
    target_invalid_count = int(
        (
            prior_price_games["price_2025"].isna()
            | prior_price_games["price_2025"].lt(0)
        ).sum()
    )
    training_data = prior_price_games.loc[
        prior_price_games["price_2025"].notna()
        & prior_price_games["price_2025"].ge(0)
    ].copy()
    if training_data.empty:
        raise ValueError("유효한 2025년 가격이 없어 모델을 학습할 수 없습니다.")

    X = pd.DataFrame(index=training_data.index)
    X["price_2024"] = training_data["price_2024"]
    parse_failure_counts = {}
    for column in ["genres", "categories", "supported_languages"]:
        parsed_values = []
        failures = 0
        for value in training_data[column]:
            parsed, failed = parse_string_list(value)
            parsed_values.append(parsed)
            failures += int(failed)
        parse_failure_counts[column] = failures
        if column == "supported_languages":
            X["supported_language_count"] = [len(value) for value in parsed_values]
        else:
            X[column] = parsed_values

    release_dates = pd.to_datetime(training_data["release_date"], errors="coerce")
    invalid_release_dates = int(release_dates.isna().sum())
    X["days_since_release_2024"] = (
        REFERENCE_DATE - release_dates
    ).dt.days.astype(float)

    for column in ["windows", "mac", "linux"]:
        X[column] = training_data[column].map(
            {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
        )
    for column in ["required_age", "dlc_count", "achievements", "pct_pos_total"]:
        X[column] = pd.to_numeric(training_data[column], errors="coerce")

    review_counts = pd.to_numeric(
        training_data["num_reviews_total"], errors="coerce"
    ).astype(float)
    X["review_exists"] = review_counts.gt(0).astype(int)
    X["num_reviews_log1p"] = np.log1p(review_counts.where(review_counts >= 0))
    X.loc[review_counts.isna() | review_counts.le(0), "pct_pos_total"] = np.nan

    y = training_data["price_2025"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )
    if len(X_train) != EXPECTED_TRAIN_ROWS or len(X_test) != EXPECTED_TEST_ROWS:
        raise ValueError(
            "요청한 분할 행 수와 다릅니다. "
            f"학습용 {len(X_train):,} (기대 {EXPECTED_TRAIN_ROWS:,}), "
            f"시험용 {len(X_test):,} (기대 {EXPECTED_TEST_ROWS:,})"
        )

    metadata = {
        "may_rows": len(may_data),
        "march_rows": len(march_data),
        "joined_rows": len(joined),
        "may_appid_dtype": may_appid_dtype,
        "march_appid_dtype": march_appid_dtype,
        "may_missing_appids": may_missing_appids,
        "march_missing_appids": march_missing_appids,
        "may_duplicate_rows": may_duplicate_rows,
        "march_duplicate_rows": march_duplicate_rows,
        "prior_price_excluded": prior_price_excluded,
        "target_invalid_count": target_invalid_count,
        "target_zero_count": int(training_data["price_2025"].eq(0).sum()),
        "parse_failure_counts": parse_failure_counts,
        "invalid_release_dates": invalid_release_dates,
    }
    # 시험용 변수는 행 수 확인에만 사용하며, 이 함수 밖으로 반환하지 않습니다.
    _ = X_test, y_test
    return X_train, y_train, metadata


def mean_and_std(values):
    """fold별 평균과 표본 표준편차(ddof=1)를 계산합니다."""
    scores = np.asarray(values, dtype=float)
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        return float("nan"), float("nan")
    std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    return float(np.mean(scores)), std


def evaluate_folds(model_name, estimator_factory, X_train, y_train, cv):
    """같은 fold로 모델을 평가하고 가격 변경·유지 그룹의 오차도 구합니다."""
    metric_scores = {
        "r2": [],
        "mae": [],
        "rmse": [],
        "changed_mae": [],
        "changed_rmse": [],
        "unchanged_mae": [],
    }
    changed_count_total = 0
    unchanged_count_total = 0
    print(f"\n[{model_name}] {cv.get_n_splits()}-fold 평가 시작", flush=True)

    for fold_number, (train_indices, validation_indices) in enumerate(
        cv.split(X_train, y_train),
        start=1,
    ):
        print(
            f"[{model_name}] fold {fold_number}/{cv.get_n_splits()} 학습 중...",
            flush=True,
        )
        X_fold_train = X_train.iloc[train_indices]
        X_fold_validation = X_train.iloc[validation_indices]
        y_fold_train = y_train.iloc[train_indices]
        y_fold_validation = y_train.iloc[validation_indices]

        estimator = estimator_factory()
        estimator.fit(X_fold_train, y_fold_train)
        predictions = np.asarray(estimator.predict(X_fold_validation))
        actual = y_fold_validation.to_numpy()

        metric_scores["r2"].append(r2_score(actual, predictions))
        metric_scores["mae"].append(mean_absolute_error(actual, predictions))
        metric_scores["rmse"].append(
            np.sqrt(mean_squared_error(actual, predictions))
        )

        previous_prices = X_fold_validation["price_2024"].to_numpy()
        changed_mask = actual != previous_prices
        unchanged_mask = ~changed_mask
        changed_count = int(changed_mask.sum())
        unchanged_count = int(unchanged_mask.sum())
        changed_count_total += changed_count
        unchanged_count_total += unchanged_count

        for key, mask in [
            ("changed_mae", changed_mask),
            ("changed_rmse", changed_mask),
            ("unchanged_mae", unchanged_mask),
        ]:
            if not mask.any():
                metric_scores[key].append(float("nan"))
            elif key.endswith("rmse"):
                metric_scores[key].append(
                    float(np.sqrt(mean_squared_error(actual[mask], predictions[mask])))
                )
            else:
                metric_scores[key].append(
                    float(mean_absolute_error(actual[mask], predictions[mask]))
                )

        print(
            f"[{model_name}] fold {fold_number}/{cv.get_n_splits()} 완료 "
            f"(가격 변경 {changed_count:,}개, 유지 {unchanged_count:,}개)",
            flush=True,
        )

    metrics = {}
    for metric_name, values in metric_scores.items():
        metrics[f"{metric_name}_mean"], metrics[f"{metric_name}_std"] = (
            mean_and_std(values)
        )
    metrics["changed_validation_games"] = changed_count_total
    metrics["unchanged_validation_games"] = unchanged_count_total
    return metrics


def persistence_estimator_factory():
    """과거 가격을 그대로 반환하는 비교용 기준 추정기를 만듭니다."""

    class PersistenceEstimator(BaseEstimator):
        def fit(self, _X, _y=None):
            _ = _X, _y
            return self

        def predict(self, X):
            return X["price_2024"].to_numpy()

    return PersistenceEstimator()


def make_random_forest(params):
    """하이퍼파라미터를 적용한 Random Forest Pipeline을 만듭니다."""
    return make_pipeline(
        RandomForestRegressor(**{**params, "random_state": 42, "n_jobs": -1})
    )


def make_extra_trees(params):
    """하이퍼파라미터를 적용한 Extra Trees Pipeline을 만듭니다."""
    return make_pipeline(
        ExtraTreesRegressor(**{**params, "random_state": 42, "n_jobs": -1})
    )


def run_search(
    algorithm_name,
    estimator,
    parameter_distributions,
    iteration_count,
    cross_validation,
    X_train,
    y_train,
    intermediate_path,
):
    """한 알고리즘의 탐색을 수행하고 완료 즉시 후보 결과를 파일로 보존합니다."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_distributions,
        n_iter=iteration_count,
        scoring="r2",
        cv=cross_validation,
        random_state=42,
        n_jobs=1,
        pre_dispatch=1,
        verbose=2,
        refit=False,
        error_score="raise",
        return_train_score=False,
    )
    print(
        f"\n[{algorithm_name}] RandomizedSearchCV 시작: "
        f"{iteration_count}개 후보 × 5-fold",
        flush=True,
    )
    search.fit(X_train, y_train)

    results = search.cv_results_
    candidate_rows = []
    for candidate_index, prefixed_params in enumerate(results["params"]):
        params = {
            key.removeprefix("regressor__"): value
            for key, value in prefixed_params.items()
        }
        fold_scores = [
            float(results[f"split{fold}_test_score"][candidate_index])
            for fold in range(cross_validation.get_n_splits())
        ]
        candidate_rows.append(
            {
                "row_type": "search_candidate",
                "algorithm": algorithm_name,
                "candidate_id": candidate_index + 1,
                "is_search_best": candidate_index == int(search.best_index_),
                **params,
                "r2_mean": float(results["mean_test_score"][candidate_index]),
                "r2_std": float(np.std(fold_scores, ddof=1)),
            }
        )
    candidate_table = pd.DataFrame(candidate_rows).sort_values(
        "r2_mean", ascending=False
    )
    candidate_table.to_csv(intermediate_path, index=False, encoding="utf-8")
    print(
        f"[{algorithm_name}] 후보별 결과를 저장했습니다: {intermediate_path}",
        flush=True,
    )

    best_index = int(search.best_index_)
    best_params = {
        key.removeprefix("regressor__"): value
        for key, value in results["params"][best_index].items()
    }
    return best_params, candidate_table


def model_result_row(model_name, params, metrics, is_selected=False):
    """최종 CSV에 들어갈 모델 성능 행을 만듭니다."""
    return {
        "row_type": "model_comparison",
        "algorithm": model_name,
        "candidate_id": np.nan,
        "is_search_best": np.nan,
        "is_selected": is_selected,
        "n_estimators": params.get("n_estimators", np.nan),
        "max_depth": params.get("max_depth", np.nan),
        "min_samples_split": params.get("min_samples_split", np.nan),
        "min_samples_leaf": params.get("min_samples_leaf", np.nan),
        "max_features": params.get("max_features", np.nan),
        **metrics,
    }


def main():
    """데이터 준비, 탐색, 공정한 CV 비교와 결과 저장을 실행합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with FIRST_TUNING_PARAMS_PATH.open("r", encoding="utf-8") as file:
        first_tuning_document = json.load(file)
    first_tuned_params = first_tuning_document["best_params"]
    expected_first_params = {
        "n_estimators": 80,
        "max_depth": 15,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": 0.7,
    }
    if first_tuned_params != expected_first_params:
        raise ValueError(
            "best_price_params.json의 설정이 요청한 1차 최적값과 다릅니다: "
            f"{first_tuned_params}"
        )

    X_train, y_train, metadata = load_and_prepare_data()
    cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)

    # 두 탐색의 모든 변환은 Pipeline 안에서 각 교차검증 학습 fold에 fit됩니다.
    rf_distributions = {
        "regressor__n_estimators": [80, 150, 250],
        "regressor__max_depth": [12, 15, 18, 21],
        "regressor__min_samples_split": [2],
        "regressor__min_samples_leaf": [1],
        "regressor__max_features": [0.5, 0.6, 0.7, 0.8, 0.9],
    }
    rf_best_params, rf_candidates = run_search(
        "RandomForest refined search",
        make_random_forest({"random_state": 42, "n_jobs": -1}),
        rf_distributions,
        12,
        cross_validation,
        X_train,
        y_train,
        RF_SEARCH_PATH,
    )

    extra_trees_distributions = {
        "regressor__n_estimators": [80, 150, 250],
        "regressor__max_depth": [15, 25, None],
        "regressor__min_samples_split": [2, 5],
        "regressor__min_samples_leaf": [1, 2],
        "regressor__max_features": [0.7, 1.0],
    }
    extra_trees_best_params, extra_trees_candidates = run_search(
        "ExtraTrees search",
        make_extra_trees({"random_state": 42, "n_jobs": -1}),
        extra_trees_distributions,
        8,
        cross_validation,
        X_train,
        y_train,
        EXTRA_TREES_SEARCH_PATH,
    )

    first_tuned_reference = first_tuning_document["best_cv_metrics"]["r2_mean"]
    model_specs = [
        (
            "Persistence Baseline",
            persistence_estimator_factory,
            {},
        ),
        (
            "Initial Random Forest (80 trees)",
            lambda: make_random_forest({"n_estimators": 80}),
            {"n_estimators": 80},
        ),
        (
            "First-tuned Random Forest",
            lambda: make_random_forest(first_tuned_params),
            first_tuned_params,
        ),
        (
            "Refined Random Forest",
            lambda: make_random_forest(rf_best_params),
            rf_best_params,
        ),
        (
            "Tuned Extra Trees",
            lambda: make_extra_trees(extra_trees_best_params),
            extra_trees_best_params,
        ),
    ]

    model_metrics = {}
    for model_name, estimator_factory, _ in model_specs:
        model_metrics[model_name] = evaluate_folds(
            model_name,
            estimator_factory,
            X_train,
            y_train,
            cross_validation,
        )

    selected_model = max(
        model_metrics,
        key=lambda name: model_metrics[name]["r2_mean"],
    )
    selected_r2 = model_metrics[selected_model]["r2_mean"]
    selected_params = next(
        params for name, _, params in model_specs if name == selected_model
    )

    # 이전 1차 튜닝 점수와 동일 fold로 재평가한 점수 및 차이를 비교합니다.
    first_tuned_r2 = model_metrics["First-tuned Random Forest"]["r2_mean"]
    reproduction_difference = first_tuned_r2 - first_tuned_reference
    if np.isclose(reproduction_difference, 0.0, rtol=0.0, atol=1e-12):
        reproduction_note = "기존 기록과 동일하며, 허용 오차 내에서 재현되었습니다."
    else:
        reproduction_note = (
            "기존 기록과 차이가 있습니다. 저장된 결과만으로 단일 원인을 확정할 수 "
            "없어, 데이터/라이브러리 버전 또는 병렬 계산 차이를 점검 대상으로 "
            "기록했습니다."
        )

    rows = []
    for candidate_table in [rf_candidates, extra_trees_candidates]:
        for candidate in candidate_table.to_dict(orient="records"):
            rows.append(
                {
                    **candidate,
                    "is_selected": False,
                    "mae_mean": np.nan,
                    "mae_std": np.nan,
                    "rmse_mean": np.nan,
                    "rmse_std": np.nan,
                    "changed_mae_mean": np.nan,
                    "changed_mae_std": np.nan,
                    "changed_rmse_mean": np.nan,
                    "changed_rmse_std": np.nan,
                    "unchanged_mae_mean": np.nan,
                    "unchanged_mae_std": np.nan,
                }
            )
    for model_name, _, params in model_specs:
        rows.append(
            model_result_row(
                model_name,
                params,
                model_metrics[model_name],
                is_selected=model_name == selected_model,
            )
        )
    comparison_table = pd.DataFrame(rows)
    comparison_table.to_csv(COMPARISON_PATH, index=False, encoding="utf-8")

    final_params_document = {
        "selected_algorithm": selected_model,
        "best_hyperparameters": selected_params,
        "cross_validation_performance": model_metrics[selected_model],
        "selection_metric": "highest_mean_5_fold_cross_validation_r2",
        "data_split": {
            "train_size": 0.80,
            "test_size": 0.20,
            "random_state": 42,
            "train_rows": len(X_train),
            "test_rows": EXPECTED_TEST_ROWS,
            "cv": "KFold(n_splits=5, shuffle=True, random_state=42)",
        },
        "test_set_evaluated": False,
        "test_set_used_for_model_selection": False,
    }
    FINAL_PARAMS_PATH.write_text(
        json.dumps(final_params_document, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model_table = pd.DataFrame(model_metrics).T
    report_lines = [
        "PlayWorth 2025년 게임 가격 예측 정밀 튜닝 결과",
        "=" * 68,
        "",
        "데이터 및 처리 확인",
        f"2024년 원본 행 수: {metadata['may_rows']:,}",
        f"2025년 원본 행 수: {metadata['march_rows']:,}",
        f"appid 일대일 내부 결합 행 수: {metadata['joined_rows']:,}",
        f"appid 자료형: 2024년 {metadata['may_appid_dtype']}, "
        f"2025년 {metadata['march_appid_dtype']}",
        f"appid 결측: 2024년 {metadata['may_missing_appids']:,}, "
        f"2025년 {metadata['march_missing_appids']:,}",
        f"중복 appid 행: 2024년 {metadata['may_duplicate_rows']:,}, "
        f"2025년 {metadata['march_duplicate_rows']:,}",
        f"2024년 가격 양수가 아니어서 제외: {metadata['prior_price_excluded']:,}",
        f"2025년 목표 가격 결측/음수로 제외: {metadata['target_invalid_count']:,}",
        f"목표값에 보존된 2025년 가격 0 게임: {metadata['target_zero_count']:,}",
        "가격 단위와 정의가 두 시점에서 동일한지는 확인되지 않았습니다.",
        "",
        "입력 변수 및 전처리",
        "2024년 정보만 모델 입력에 사용했고 appid/name은 입력에서 제외했습니다.",
        "2025년 파일에서는 appid와 목표 price만 읽었습니다.",
        "출시일은 2024-05-31 기준 경과 일수로 변환했습니다.",
        "genres/categories는 ast.literal_eval 후 fold 내부에서 다중 레이블 인코딩했습니다.",
        "supported_languages는 리스트 길이, 리뷰 수는 log1p로 변환했습니다.",
        "결측값 대체·스케일링·범주 인코딩은 Pipeline 안에서 fold별로 fit했습니다.",
        f"리스트 파싱 실패: {metadata['parse_failure_counts']}",
        f"출시일 변환 실패/결측: {metadata['invalid_release_dates']:,}",
        "리뷰 수가 결측 또는 0 이하이면 긍정 평가 비율을 결측으로 처리했습니다.",
        "",
        "데이터 분할 및 검증",
        f"학습용 데이터: {len(X_train):,}개 (기대값 {EXPECTED_TRAIN_ROWS:,})",
        f"최종 시험용 데이터: {EXPECTED_TEST_ROWS:,}개",
        "동일 순서의 80/20 분할과 random_state=42를 사용했습니다.",
        "KFold(n_splits=5, shuffle=True, random_state=42)를 두 탐색과 비교에 재사용했습니다.",
        "최종 시험용 데이터는 열거나 평가하거나 모델 선택에 사용하지 않았습니다.",
        "",
        "탐색 범위",
        "Random Forest: n_estimators [80, 150, 250], max_depth [12, 15, 18, 21],",
        "  min_samples_split [2], min_samples_leaf [1], max_features [0.5, 0.6, 0.7, 0.8, 0.9], n_iter=12",
        "Extra Trees: n_estimators [80, 150, 250], max_depth [15, 25, None],",
        "  min_samples_split [2, 5], min_samples_leaf [1, 2], max_features [0.7, 1.0], n_iter=8",
        "두 탐색 모두 random_state=42, scoring='r2', verbose=2를 사용했습니다.",
        "탐색 n_jobs=1, pre_dispatch=1이며 RF/Extra Trees 내부에서만 n_jobs=-1입니다.",
        f"Random Forest 탐색 중간 결과: {RF_SEARCH_PATH}",
        f"Extra Trees 탐색 중간 결과: {EXTRA_TREES_SEARCH_PATH}",
        "",
        "1차 튜닝 Random Forest 재현 확인",
        f"기존 저장 R²: {first_tuned_reference:.12f}",
        f"동일 분할·동일 CV로 재평가한 R²: {first_tuned_r2:.12f}",
        f"차이 (재평가 - 저장 기록): {reproduction_difference:+.12g}",
        reproduction_note,
        "",
        "모델별 동일 5-fold 평가 (평균 및 표본 표준편차):",
        model_table.to_string(float_format=lambda value: f"{value:,.6f}"),
        "",
        f"선택된 모델: {selected_model}",
        f"선택 모델 하이퍼파라미터: {selected_params}",
        f"선택 모델 평균 CV R²: {selected_r2:.6f}",
        f"R² 0.80 이상: {'달성' if selected_r2 >= 0.80 else '미달성'}",
        "",
        "교차검증 결과는 모델 선택에 사용한 학습용 성능이며, 독립적인 최종 시험 성능이 아닙니다.",
        "이상치 삭제나 데이터 분할 변경은 하지 않았고 시험용 데이터도 참조하지 않았습니다.",
        "joblib 모델 저장 및 app.py 제작은 진행하지 않았습니다.",
        "",
        f"모델 및 탐색 결과 CSV: {COMPARISON_PATH}",
        f"선택 모델 JSON: {FINAL_PARAMS_PATH}",
        f"전체 결과 텍스트: {TEXT_RESULT_PATH}",
    ]
    report = "\n".join(report_lines)
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
