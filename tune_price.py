import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler


# Windows 터미널에서 한국어 진행 상황과 결과가 올바르게 보이도록 설정합니다.
sys.stdout.reconfigure(encoding="utf-8")

# 입력 파일과 결과 파일의 위치, 날짜 계산 기준을 정합니다.
project_folder = Path(__file__).resolve().parent
may_path = project_folder / "dataset" / "games_may2024_cleaned.csv"
march_path = project_folder / "dataset" / "games_march2025_cleaned.csv"
text_result_path = project_folder / "tuning_result.txt"
csv_result_path = project_folder / "tuning_comparison.csv"
json_result_path = project_folder / "best_price_params.json"
reference_date = pd.Timestamp("2024-05-31")
previous_rf_r2 = 0.7890

# 2024년 5월 정보만 입력값으로 사용합니다. appid와 name은 X에 포함하지 않습니다.
predictor_names = [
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
numeric_features = [
    "price_2024",
    "days_since_release_2024",
    "required_age",
    "dlc_count",
    "achievements",
    "supported_language_count",
    "pct_pos_total",
    "num_reviews_log1p",
]
binary_features = ["windows", "mac", "linux", "review_exists"]


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 열 이름을 찾습니다."""
    return next(
        (column for column in columns if column.casefold() == expected_name.casefold()),
        None,
    )


def normalize_appid(values):
    """숫자형 또는 숫자 문자열 appid를 동일한 형식으로 비교합니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_values_are_numeric = (values.isna() | numeric_values.notna()).all()
    all_numeric_values_are_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_values_are_numeric and all_numeric_values_are_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def parse_string_list(value):
    """ast.literal_eval로 리스트 문자열을 안전하게 읽고 실패 여부를 반환합니다."""
    if pd.isna(value):
        return [], False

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
    """pandas 열에서 다중 레이블 인코더가 받을 리스트들을 꺼냅니다."""
    if isinstance(values, pd.DataFrame):
        rows = values.iloc[:, 0].tolist()
    elif isinstance(values, pd.Series):
        rows = values.tolist()
    else:
        array = np.asarray(values, dtype=object)
        if array.ndim == 2 and array.shape[1] == 1:
            rows = array[:, 0].tolist()
        else:
            rows = array.tolist()

    return [
        list(row) if isinstance(row, (list, tuple, set)) else []
        for row in rows
    ]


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
        # 학습 fold에서 보지 못한 범주는 무시해도 오류가 나지 않게 합니다.
        known_rows = [
            [label for label in row if label in self.known_labels_]
            for row in rows
        ]
        return self.encoder_.transform(known_rows)


def make_preprocessor():
    """결측값 대체와 숫자 스케일링, 장르·카테고리 인코딩을 묶습니다."""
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
            ("numeric", numeric_pipeline, numeric_features),
            ("binary", binary_pipeline, binary_features),
            ("genres", MultiLabelOneHotEncoder(), ["genres"]),
            ("categories", MultiLabelOneHotEncoder(), ["categories"]),
        ],
        remainder="drop",
    )


def make_pipeline(regressor):
    """전처리와 회귀 모델을 연결해 fold마다 전처리기를 새로 학습합니다."""
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("regressor", regressor),
        ]
    )


def mean_and_std(values):
    """fold별 점수의 평균과 표본 표준편차(ddof=1)를 계산합니다."""
    scores = np.asarray(values, dtype=float)
    scores = scores[np.isfinite(scores)]
    if len(scores) == 0:
        return np.nan, np.nan
    std = float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0
    return float(np.mean(scores)), std


def evaluate_folds(model_name, estimator_factory, X_train, y_train, cv):
    """기준 모델을 같은 CV 분할로 평가하고 가격 변경 게임 오차도 구합니다."""
    r2_scores = []
    mae_scores = []
    rmse_scores = []
    changed_mae_scores = []
    changed_rmse_scores = []
    changed_validation_count = 0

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
        predictions = estimator.predict(X_fold_validation)

        r2_scores.append(r2_score(y_fold_validation, predictions))
        mae_scores.append(mean_absolute_error(y_fold_validation, predictions))
        rmse_scores.append(
            np.sqrt(mean_squared_error(y_fold_validation, predictions))
        )

        # 가격이 바뀐 검증 행만 골라 별도 MAE와 RMSE를 계산합니다.
        changed_mask = (
            y_fold_validation.to_numpy()
            != X_fold_validation["price_2024"].to_numpy()
        )
        changed_count = int(changed_mask.sum())
        changed_validation_count += changed_count
        if changed_count:
            changed_actual = y_fold_validation.to_numpy()[changed_mask]
            changed_predictions = np.asarray(predictions)[changed_mask]
            changed_mae_scores.append(
                mean_absolute_error(changed_actual, changed_predictions)
            )
            changed_rmse_scores.append(
                np.sqrt(mean_squared_error(changed_actual, changed_predictions))
            )
        else:
            changed_mae_scores.append(np.nan)
            changed_rmse_scores.append(np.nan)

        print(
            f"[{model_name}] fold {fold_number}/{cv.get_n_splits()} 완료 "
            f"(가격 변경 게임 {changed_count:,}개)",
            flush=True,
        )

    metrics = {}
    for metric_name, values in [
        ("r2", r2_scores),
        ("mae", mae_scores),
        ("rmse", rmse_scores),
        ("changed_mae", changed_mae_scores),
        ("changed_rmse", changed_rmse_scores),
    ]:
        metrics[f"{metric_name}_mean"], metrics[f"{metric_name}_std"] = (
            mean_and_std(values)
        )
    metrics["changed_validation_games"] = changed_validation_count
    return metrics


def persistence_estimator_factory():
    """과거 가격만 그대로 반환하는 비교용 기준 추정기를 만듭니다."""

    class PersistenceEstimator(BaseEstimator):
        def fit(self, _X, _y=None):
            _ = _X
            _ = _y
            return self

        def predict(self, X):
            return X["price_2024"].to_numpy()

    return PersistenceEstimator()


# CSV 헤더에서 필요한 열이 실제로 있는지 확인합니다.
may_columns = pd.read_csv(may_path, nrows=0).columns.tolist()
march_columns = pd.read_csv(march_path, nrows=0).columns.tolist()
may_id_column = find_column(may_columns, "appid")
march_id_column = find_column(march_columns, "appid")
may_price_column = find_column(may_columns, "price")
march_price_column = find_column(march_columns, "price")
may_name_column = find_column(may_columns, "name")
missing_may_columns = [
    column for column in predictor_names if column not in may_columns
]
if may_price_column is None:
    missing_may_columns.append("price")
if may_id_column is None:
    missing_may_columns.append("AppID/appid")
if may_name_column is None:
    missing_may_columns.append("name")
if missing_may_columns:
    raise KeyError(
        f"2024년 5월 CSV에서 필요한 열을 찾지 못했습니다: {missing_may_columns}"
    )
if march_id_column is None or march_price_column is None:
    raise KeyError("2025년 3월 CSV에 appid 또는 price 열이 없습니다.")

# 2025년 파일에서는 appid와 목표 price만 읽어 다른 미래 변수가 섞이지 않게 합니다.
may_read_columns = list(
    dict.fromkeys(
        [may_id_column, may_name_column, may_price_column] + predictor_names
    )
)
march_read_columns = [march_id_column, march_price_column]
may_data = pd.read_csv(may_path, usecols=may_read_columns, low_memory=False)
march_data = pd.read_csv(
    march_path,
    usecols=march_read_columns,
    low_memory=False,
)

# 두 파일의 appid 자료형을 기록하고, 2024년 AppID 열 이름을 appid로 맞춥니다.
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

# 중복 키를 임의로 지우지 않고, 일대일 결합 조건을 먼저 확인합니다.
may_duplicate_rows = int(may_data["appid"].dropna().duplicated().sum())
march_duplicate_rows = int(march_data["appid"].dropna().duplicated().sum())
if may_duplicate_rows or march_duplicate_rows:
    raise ValueError(
        "appid 중복이 있어 일대일 결합을 안전하게 수행할 수 없습니다. "
        f"중복 행: 2024년 {may_duplicate_rows:,}, "
        f"2025년 {march_duplicate_rows:,}. 중복은 제거하지 않았습니다."
    )

# appid가 없는 행은 연결할 수 없으므로 개수를 남기고 결합에서 제외합니다.
may_data = may_data.loc[may_data["appid"].notna()].copy()
march_data = march_data.loc[march_data["appid"].notna()].copy()
joined = may_data.merge(
    march_data[["appid", "price_2025"]],
    on="appid",
    how="inner",
    validate="one_to_one",
)

# 결합된 가격의 결측, 숫자 변환 실패, 음수, 0, 양수를 각각 집계합니다.
original_price_2024 = joined["price_2024"].copy()
original_price_2025 = joined["price_2025"].copy()
price_2024 = pd.to_numeric(original_price_2024, errors="coerce")
price_2025 = pd.to_numeric(original_price_2025, errors="coerce")


def get_price_status(original_values, numeric_values):
    """원본 가격의 결측·변환 실패와 숫자 가격 범주를 각각 셉니다."""
    return {
        "missing": int(original_values.isna().sum()),
        "not_numeric": int(
            (original_values.notna() & numeric_values.isna()).sum()
        ),
        "negative": int(numeric_values.lt(0).sum()),
        "zero": int(numeric_values.eq(0).sum()),
        "positive": int(numeric_values.gt(0).sum()),
    }


price_status_2024 = get_price_status(original_price_2024, price_2024)
price_status_2025 = get_price_status(original_price_2025, price_2025)
joined["price_2024"] = price_2024
joined["price_2025"] = price_2025

# 과거 가격은 양수여야 하며, 2025년 가격 0은 유효한 목표값으로 보존합니다.
prior_price_mask = joined["price_2024"].gt(0)
prior_price_excluded = int((~prior_price_mask).sum())
prior_price_games = joined.loc[prior_price_mask].copy()
target_missing_or_invalid = int(prior_price_games["price_2025"].isna().sum())
target_negative = int(prior_price_games["price_2025"].lt(0).sum())
target_valid_mask = (
    prior_price_games["price_2025"].notna()
    & prior_price_games["price_2025"].ge(0)
)
training_data = prior_price_games.loc[target_valid_mask].copy()
target_zero_retained = int(training_data["price_2025"].eq(0).sum())
if training_data.empty:
    raise ValueError("유효한 2025년 가격이 없어 모델을 학습할 수 없습니다.")

# 과거 게임 정보로 입력 X를 만들고, id와 이름은 입력 변수에서 제외합니다.
X = pd.DataFrame(index=training_data.index)
X["price_2024"] = training_data["price_2024"]

# 리스트 문자열은 안전하게 파싱하고, 파싱 실패 수를 기록합니다.
parse_failure_counts = {}
for column in ["genres", "categories", "supported_languages"]:
    parsed_values = []
    failure_count = 0
    for value in training_data[column]:
        parsed_value, parse_failed = parse_string_list(value)
        parsed_values.append(parsed_value)
        failure_count += int(parse_failed)
    parse_failure_counts[column] = failure_count
    if column == "supported_languages":
        X["supported_language_count"] = [len(value) for value in parsed_values]
    else:
        X[column] = parsed_values

# 출시 후 경과 일수는 2024년 5월 31일을 기준으로 계산합니다.
release_dates = pd.to_datetime(training_data["release_date"], errors="coerce")
invalid_release_dates = int(release_dates.isna().sum())
X["days_since_release_2024"] = (
    reference_date - release_dates
).dt.days.astype(float)

# 플랫폼 지원 여부는 0/1로 바꾸고, 나머지 숫자 변수도 숫자형으로 맞춥니다.
for column in ["windows", "mac", "linux"]:
    X[column] = training_data[column].map(
        {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
    )
for column in ["required_age", "dlc_count", "achievements", "pct_pos_total"]:
    X[column] = pd.to_numeric(training_data[column], errors="coerce")

# 리뷰 수는 log1p로 바꾸고, 리뷰가 결측 또는 0 이하인 게임의 긍정 비율을 결측으로 둡니다.
review_counts = pd.to_numeric(
    training_data["num_reviews_total"], errors="coerce"
).astype(float)
X["review_exists"] = review_counts.gt(0).astype(int)
X["num_reviews_log1p"] = np.log1p(review_counts.where(review_counts >= 0))
no_valid_reviews = review_counts.isna() | review_counts.le(0)
X.loc[no_valid_reviews, "pct_pos_total"] = np.nan

# 가격 단위 그대로 목표값을 분리하고, 80/20으로 나눕니다.
y = training_data["price_2025"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)
cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)

# RandomizedSearchCV는 한 번에 한 후보만 실행하고, 포레스트 내부에서만 병렬화합니다.
search_pipeline = make_pipeline(
    RandomForestRegressor(random_state=42, n_jobs=-1)
)
parameter_distributions = {
    "regressor__n_estimators": [80, 150, 250],
    "regressor__max_depth": [None, 15, 25, 40],
    "regressor__min_samples_split": [2, 5, 10],
    "regressor__min_samples_leaf": [1, 2, 4],
    "regressor__max_features": [1.0, 0.7, "sqrt"],
}
search = RandomizedSearchCV(
    estimator=search_pipeline,
    param_distributions=parameter_distributions,
    n_iter=12,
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

# 12개 조합을 5-fold로 평가합니다. 진행 상황은 RandomizedSearchCV가 출력합니다.
print(
    "\nRandomizedSearchCV 시작: 12개 조합 × 5-fold, "
    "outer n_jobs=1 / RandomForest n_jobs=-1",
    flush=True,
)
search.fit(X_train, y_train)

# 평균 R²가 가장 높은 후보를 선택하고, 후보별 점수를 fold 단위로 다시 정리합니다.
search_cv_results = search.cv_results_
best_candidate_index = int(np.argmax(search_cv_results["mean_test_score"]))
best_prefixed_params = search_cv_results["params"][best_candidate_index]
best_params = {
    key.removeprefix("regressor__"): value
    for key, value in best_prefixed_params.items()
}
fold_count = cross_validation.get_n_splits()
candidate_rows = []
for candidate_index, prefixed_params in enumerate(search_cv_results["params"]):
    candidate_r2_scores = [
        search_cv_results[f"split{fold}_test_score"][candidate_index]
        for fold in range(fold_count)
    ]
    candidate_r2_mean = float(np.mean(candidate_r2_scores))
    candidate_r2_std = float(np.std(candidate_r2_scores, ddof=1))
    clean_params = {
        key.removeprefix("regressor__"): value
        for key, value in prefixed_params.items()
    }
    candidate_rows.append(
        {
            "candidate_id": candidate_index + 1,
            "is_best": candidate_index == best_candidate_index,
            **clean_params,
            "r2_mean": candidate_r2_mean,
            "r2_std": candidate_r2_std,
        }
    )
candidate_results = pd.DataFrame(candidate_rows).sort_values(
    "r2_mean",
    ascending=False,
)

# 최종 모델 비교에 사용할 수동 CV 평가 함수와 모델 설정을 만듭니다.
def make_random_forest_baseline():
    """train_price.py의 기존 80개 트리 설정을 다시 만듭니다."""
    return make_pipeline(
        RandomForestRegressor(
            n_estimators=80,
            random_state=42,
            n_jobs=-1,
        )
    )


def make_tuned_random_forest():
    """탐색에서 고른 하이퍼파라미터를 갖는 Random Forest를 만듭니다."""
    return make_pipeline(
        RandomForestRegressor(
            **best_params,
            random_state=42,
            n_jobs=-1,
        )
    )


def make_hist_gradient_boosting():
    """추가 비교용 HistGradientBoosting 모델을 만듭니다."""
    return make_pipeline(
        HistGradientBoostingRegressor(
            max_iter=100,
            random_state=42,
        )
    )


comparison_metrics = {
    "Persistence Baseline": evaluate_folds(
        "Persistence Baseline",
        persistence_estimator_factory,
        X_train,
        y_train,
        cross_validation,
    ),
    "RandomForest baseline (80 trees)": evaluate_folds(
        "RandomForest baseline (80 trees)",
        make_random_forest_baseline,
        X_train,
        y_train,
        cross_validation,
    ),
    "RandomForest tuned": evaluate_folds(
        "RandomForest tuned",
        make_tuned_random_forest,
        X_train,
        y_train,
        cross_validation,
    ),
    "HistGradientBoostingRegressor": evaluate_folds(
        "HistGradientBoostingRegressor",
        make_hist_gradient_boosting,
        X_train,
        y_train,
        cross_validation,
    ),
}

# RandomizedSearchCV의 최고 후보 점수와 같은 fold 재평가 값이 일치하는지 확인합니다.
tuned_r2_from_search = float(
    search_cv_results["mean_test_score"][best_candidate_index]
)
tuned_r2_from_recheck = comparison_metrics["RandomForest tuned"]["r2_mean"]

# 기준 모델·추가 모델 비교표를 구성합니다.
comparison_rows = []
for model_name, metrics in comparison_metrics.items():
    comparison_rows.append(
        {
            "row_type": "model_comparison",
            "model": model_name,
            "candidate_id": best_candidate_index + 1
            if model_name == "RandomForest tuned"
            else np.nan,
            "is_best": model_name == "RandomForest tuned",
            "n_estimators": best_params.get("n_estimators")
            if model_name == "RandomForest tuned"
            else (80 if model_name == "RandomForest baseline (80 trees)" else np.nan),
            "max_depth": best_params.get("max_depth")
            if model_name == "RandomForest tuned"
            else np.nan,
            "min_samples_split": best_params.get("min_samples_split")
            if model_name == "RandomForest tuned"
            else np.nan,
            "min_samples_leaf": best_params.get("min_samples_leaf")
            if model_name == "RandomForest tuned"
            else np.nan,
            "max_features": best_params.get("max_features")
            if model_name == "RandomForest tuned"
            else np.nan,
            **metrics,
        }
    )

# 탐색 후보의 R² 결과와 기준 모델 비교 결과를 한 CSV에 저장합니다.
candidate_csv_rows = []
for candidate in candidate_rows:
    candidate_csv_rows.append(
        {
            "row_type": "randomized_search_candidate",
            "model": "RandomForest search candidate",
            "candidate_id": candidate["candidate_id"],
            "is_best": candidate["is_best"],
            "n_estimators": candidate["n_estimators"],
            "max_depth": candidate["max_depth"],
            "min_samples_split": candidate["min_samples_split"],
            "min_samples_leaf": candidate["min_samples_leaf"],
            "max_features": candidate["max_features"],
            "r2_mean": candidate["r2_mean"],
            "r2_std": candidate["r2_std"],
        }
    )
comparison_table = pd.DataFrame(candidate_csv_rows + comparison_rows)

# R² 0.80 여부는 기준 모델과 두 추가 비교 모델을 포함해 실제 평균 CV 점수로 판단합니다.
best_comparison_model = max(
    comparison_metrics,
    key=lambda name: comparison_metrics[name]["r2_mean"],
)
best_comparison_r2 = comparison_metrics[best_comparison_model]["r2_mean"]
r2_goal_reached = best_comparison_r2 >= 0.80
baseline_rf_r2 = comparison_metrics["RandomForest baseline (80 trees)"]["r2_mean"]
tuned_rf_metrics = comparison_metrics["RandomForest tuned"]
persistence_metrics = comparison_metrics["Persistence Baseline"]

# JSON에는 최적 파라미터와 시험용 데이터를 평가하지 않았다는 메타정보를 저장합니다.
best_params_document = {
    "best_params": best_params,
    "selection_metric": "mean_5_fold_cross_validation_r2",
    "randomized_search": {
        "n_iter": 12,
        "random_state": 42,
        "scoring": "r2",
        "cv_splits": 5,
    },
    "best_cv_metrics": {
        "r2_mean": tuned_rf_metrics["r2_mean"],
        "r2_std": tuned_rf_metrics["r2_std"],
        "mae_mean": tuned_rf_metrics["mae_mean"],
        "mae_std": tuned_rf_metrics["mae_std"],
        "rmse_mean": tuned_rf_metrics["rmse_mean"],
        "rmse_std": tuned_rf_metrics["rmse_std"],
        "changed_mae_mean": tuned_rf_metrics["changed_mae_mean"],
        "changed_mae_std": tuned_rf_metrics["changed_mae_std"],
    },
    "test_set_evaluated": False,
}
json_result_path.write_text(
    json.dumps(best_params_document, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
comparison_table.to_csv(csv_result_path, index=False, encoding="utf-8")

# 학습용 분할과 데이터 처리 상태를 결과 보고서에 기록합니다.
report_lines = [
    "PlayWorth 2025년 가격 예측 하이퍼파라미터 튜닝 결과",
    "=" * 65,
    "",
    "데이터 및 가격 처리",
    f"2024년 5월 원본 행 수: {len(may_data):,}",
    f"2025년 3월 원본 행 수: {len(march_data):,}",
    f"appid 일대일 내부 결합 행 수: {len(joined):,}",
    f"2024년 appid 원자료형: {may_appid_dtype}; "
    f"2025년 appid 원자료형: {march_appid_dtype}",
    f"2024년 appid 결측 행: {may_missing_appids:,}; "
    f"2025년 appid 결측 행: {march_missing_appids:,}",
    f"중복 appid 행: 2024년 {may_duplicate_rows:,}; "
    f"2025년 {march_duplicate_rows:,}",
    "2024년 price를 양수로 제한했으며, 2025년 price=0은 목표값으로 유지했습니다.",
    "결합 데이터 가격 상태 (결측, 비숫자, 음수, 0, 양수 순):",
    f"  2024년: {price_status_2024}",
    f"  2025년: {price_status_2025}",
    f"2024년 가격 양수가 아니어서 제외: {prior_price_excluded:,}",
    f"2025년 목표 가격 결측/비숫자로 제외: {target_missing_or_invalid:,}",
    f"2025년 목표 가격 음수로 제외: {target_negative:,}",
    f"학습 후보에 보존한 2025년 가격 0 게임: {target_zero_retained:,}",
    "두 시점 가격의 정의와 통화가 동일한지는 아직 확인되지 않았습니다.",
    "",
    "입력 변수 및 전처리",
    "목표값: 2025년 3월 price (원본 가격 단위)",
    "입력값은 2024년 5월 정보만 사용합니다. appid와 name은 식별용입니다.",
    "2025년에는 appid와 목표 price만 읽었으며 discount 등 다른 미래 변수는 제외했습니다.",
    "출시일은 2024-05-31 기준 경과 일수로 바꿨습니다.",
    "genres/categories는 ast.literal_eval로 파싱해 fold별 다중 레이블 인코딩을 적용했습니다.",
    f"리스트 파싱 실패: genres {parse_failure_counts['genres']:,}, "
    f"categories {parse_failure_counts['categories']:,}, "
    f"supported_languages {parse_failure_counts['supported_languages']:,}",
    "supported_languages는 개수로 변환했습니다.",
    f"출시일 변환 실패/결측: {invalid_release_dates:,}",
    "리뷰 수는 log1p 변환했습니다. 리뷰 수가 결측 또는 0 이하인 경우 "
    "pct_pos_total을 결측으로 두었습니다.",
    "결측값 대체, 범주 인코딩, 숫자 스케일링은 Pipeline 안에서 각 학습 fold에만 fit했습니다.",
    "",
    "분할 및 탐색 설정",
    f"학습용 행 수: {len(X_train):,} (80%)",
    f"최종 시험용 행 수: {len(X_test):,} (20%)",
    "최종 시험용 데이터는 튜닝, 모델 비교, 평가에 사용하지 않았습니다.",
    "RandomizedSearchCV: n_iter=12, random_state=42, scoring='r2', 5-fold",
    "연산량·메모리 설정: RandomizedSearchCV n_jobs=1 및 pre_dispatch=1, "
    "RandomForest 내부 n_jobs=-1로 병렬 처리를 한 단계에서만 사용했습니다.",
    "랜덤 포레스트 파라미터 후보:",
    "  n_estimators: [80, 150, 250]",
    "  max_depth: [None, 15, 25, 40]",
    "  min_samples_split: [2, 5, 10]",
    "  min_samples_leaf: [1, 2, 4]",
    "  max_features: [1.0, 0.7, 'sqrt']",
    "",
    "RandomizedSearchCV의 후보별 5-fold R² (평균 및 표본 표준편차):",
    candidate_results.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ),
    "",
    f"최적 후보 ID: {best_candidate_index + 1}",
    f"최적 하이퍼파라미터: {best_params}",
    f"탐색 선택 R² 평균: {tuned_r2_from_search:.4f}",
    f"동일 fold 재평가 R² 평균: {tuned_r2_from_recheck:.4f}",
    "",
    "기준 모델 및 추가 모델의 동일 fold 재평가 결과:",
    pd.DataFrame(comparison_metrics).T.to_string(
        float_format=lambda value: f"{value:,.4f}"
    ),
    "",
    f"기존 train_price.py 기록 RandomForest R²: {previous_rf_r2:.4f}",
    f"동일 전처리 재평가 RandomForest R²: {baseline_rf_r2:.4f}",
    f"튜닝 RandomForest R²: {tuned_rf_metrics['r2_mean']:.4f}",
    f"튜닝 전 대비 R² 차이: {tuned_rf_metrics['r2_mean'] - previous_rf_r2:+.4f}",
    f"과거 가격 Persistence Baseline R²: {persistence_metrics['r2_mean']:.4f}",
    "가격이 변경된 게임의 MAE (fold 평균):",
    f"  Persistence Baseline: {persistence_metrics['changed_mae_mean']:.4f}",
    f"  기존 RandomForest: "
    f"{comparison_metrics['RandomForest baseline (80 trees)']['changed_mae_mean']:.4f}",
    f"  튜닝 RandomForest: {tuned_rf_metrics['changed_mae_mean']:.4f}",
    f"  HistGradientBoosting: "
    f"{comparison_metrics['HistGradientBoostingRegressor']['changed_mae_mean']:.4f}",
    f"R² 0.80 달성 여부 (최고 비교 모델 {best_comparison_model} "
    f"{best_comparison_r2:.4f}): {'달성' if r2_goal_reached else '미달성'}",
    "",
    "R², MAE, RMSE는 모두 원본 가격 단위 예측값으로 계산했습니다. "
    "R²는 음수도 그대로 보존했습니다.",
    "최종 시험용 데이터 평가, 모델(joblib) 저장, app.py 제작은 진행하지 않았습니다.",
    "",
    f"전체 비교표: {csv_result_path}",
    f"최적 파라미터 JSON: {json_result_path}",
    f"전체 결과 텍스트: {text_result_path}",
]
report = "\n".join(report_lines)
text_result_path.write_text(report, encoding="utf-8")
print("\n" + report)
