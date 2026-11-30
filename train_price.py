import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# Windows 터미널에서 한국어 진행 상황과 결과가 올바르게 보이도록 설정합니다.
sys.stdout.reconfigure(encoding="utf-8")

# 입력 파일과 결과 파일의 위치, 출시일 계산에 사용할 기준일을 정합니다.
project_folder = Path(__file__).resolve().parent
may_path = project_folder / "dataset" / "games_may2024_cleaned.csv"
march_path = project_folder / "dataset" / "games_march2025_cleaned.csv"
text_result_path = project_folder / "price_training_result.txt"
csv_result_path = project_folder / "price_model_comparison.csv"
reference_date = pd.Timestamp("2024-05-31")

# 가격을 제외한 2024년 5월 입력 정보입니다. 식별자와 이름은 X에 넣지 않습니다.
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
target_name = "price"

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
    """정수형 또는 숫자 문자열 appid를 같은 형식으로 비교합니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_values_are_numeric = (values.isna() | numeric_values.notna()).all()
    all_numeric_values_are_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_values_are_numeric and all_numeric_values_are_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def parse_string_list(value):
    """ast.literal_eval로 리스트 문자열을 안전하게 읽고 실패 여부를 돌려줍니다."""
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
    """학습 데이터에서 본 여러 범주를 각각 원-핫 인코딩합니다."""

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
        # 학습 데이터에서 보지 못한 범주는 무시해도 오류가 나지 않게 합니다.
        known_rows = [
            [label for label in row if label in self.known_labels_]
            for row in rows
        ]
        return self.encoder_.transform(known_rows)


def make_preprocessor():
    """결측값 처리, 스케일링, 장르·카테고리 인코딩을 하나로 묶습니다."""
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


def mean_and_std(values):
    """교차검증 값의 평균과 표본 표준편차를 계산합니다."""
    valid_values = np.asarray(values, dtype=float)
    valid_values = valid_values[np.isfinite(valid_values)]
    if len(valid_values) == 0:
        return np.nan, np.nan
    standard_deviation = (
        float(np.std(valid_values, ddof=1)) if len(valid_values) > 1 else 0.0
    )
    return float(np.mean(valid_values)), standard_deviation


def price_status_counts(original_values):
    """가격의 결측, 숫자 변환 실패, 음수, 0, 양수 개수를 구합니다."""
    numeric_values = pd.to_numeric(original_values, errors="coerce")
    conversion_failed = original_values.notna() & numeric_values.isna()
    return numeric_values, {
        "missing": int(original_values.isna().sum()),
        "not_numeric": int(conversion_failed.sum()),
        "negative": int(numeric_values.lt(0).sum()),
        "zero": int(numeric_values.eq(0).sum()),
        "positive": int(numeric_values.gt(0).sum()),
    }


# CSV 헤더를 확인하여 실제 열이 있는지 점검합니다.
may_columns = pd.read_csv(may_path, nrows=0).columns.tolist()
march_columns = pd.read_csv(march_path, nrows=0).columns.tolist()
may_id_column = find_column(may_columns, "appid")
march_id_column = find_column(march_columns, "appid")
may_price_column = find_column(may_columns, "price")
march_price_column = find_column(march_columns, "price")
may_name_column = find_column(may_columns, "name")
required_may_columns = predictor_names + [may_price_column] if may_price_column else predictor_names
missing_may_columns = [
    column for column in required_may_columns if column not in may_columns
]
if may_price_column is None:
    missing_may_columns.append("price")
if may_id_column is None or may_name_column is None:
    missing_may_columns.extend(
        name
        for name, actual in [("AppID", may_id_column), ("name", may_name_column)]
        if actual is None
    )
if missing_may_columns:
    raise KeyError(
        f"2024년 5월 CSV에서 필요한 열을 찾지 못했습니다: {missing_may_columns}"
    )
if march_id_column is None or march_price_column is None:
    raise KeyError(
        "2025년 3월 CSV에 appid 또는 price 열이 없습니다."
    )

# 2025년 파일에서는 식별자와 목표값만 읽어 미래의 다른 정보가 입력에 섞이지 않게 합니다.
may_read_columns = list(
    dict.fromkeys([may_id_column, may_name_column, may_price_column] + predictor_names)
)
march_read_columns = [march_id_column, march_price_column]
may_data = pd.read_csv(
    may_path,
    usecols=may_read_columns,
    low_memory=False,
)
march_data = pd.read_csv(
    march_path,
    usecols=march_read_columns,
    low_memory=False,
)

# 원래 자료형을 보존해 출력하고, 내부 결합을 위해 appid 이름과 형식을 맞춥니다.
may_appid_dtype = str(may_data[may_id_column].dtype)
march_appid_dtype = str(march_data[march_id_column].dtype)
may_missing_appids = int(may_data[may_id_column].isna().sum())
march_missing_appids = int(march_data[march_id_column].isna().sum())
may_data = may_data.rename(
    columns={
        may_id_column: "appid",
        may_price_column: "price_2024",
        may_name_column: "name_2024",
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

# 중복 키를 임의로 지우지 않습니다. 중복이 있으면 일대일 결합을 중단하고 이유를 알립니다.
may_duplicate_rows = int(may_data["appid"].dropna().duplicated().sum())
march_duplicate_rows = int(march_data["appid"].dropna().duplicated().sum())
if may_duplicate_rows or march_duplicate_rows:
    raise ValueError(
        "appid 중복이 있어 일대일 결합을 진행할 수 없습니다. "
        f"중복 행: 2024년={may_duplicate_rows:,}, "
        f"2025년={march_duplicate_rows:,}. "
        "원본을 임의로 제거하지 않았습니다."
    )

# appid가 없는 행은 키로 연결할 수 없으므로 결합 대상에서 제외하고 개수를 기록합니다.
may_data = may_data.loc[may_data["appid"].notna()].copy()
march_data = march_data.loc[march_data["appid"].notna()].copy()
joined = may_data.merge(
    march_data[["appid", "price_2025"]],
    on="appid",
    how="inner",
    validate="one_to_one",
)

# 결합된 게임의 두 가격을 숫자로 확인하고, 상태별 개수를 따로 기록합니다.
price_2024, status_2024 = price_status_counts(joined["price_2024"])
price_2025, status_2025 = price_status_counts(joined["price_2025"])
joined["price_2024"] = price_2024
joined["price_2025"] = price_2025

# 2024년 가격이 양수인 게임을 선택합니다. 2025년 0원은 유효한 목표값으로 남깁니다.
prior_price_positive = joined["price_2024"].gt(0)
prior_price_excluded = int((~prior_price_positive).sum())
prior_price_games = joined.loc[prior_price_positive].copy()
target_price_usable = (
    prior_price_games["price_2025"].notna()
    & prior_price_games["price_2025"].ge(0)
)
target_missing_or_invalid = int(
    prior_price_games["price_2025"].isna().sum()
)
target_negative = int(prior_price_games["price_2025"].lt(0).sum())
training_data = prior_price_games.loc[target_price_usable].copy()
target_zero_retained = int(training_data["price_2025"].eq(0).sum())

if training_data.empty:
    raise ValueError("유효한 목표값이 있는 가격 기록이 없어 모델을 학습할 수 없습니다.")

# 2024년 정보만으로 예측 변수를 만듭니다. 식별자와 이름은 X에 넣지 않습니다.
X = pd.DataFrame(index=training_data.index)
X["price_2024"] = training_data["price_2024"]

# 지원 언어는 목록을 안전하게 파싱한 뒤 언어 개수로 바꿉니다.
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

# 출시일은 2024-05-31 기준 경과 일수로 바꿉니다. 출시 예정일은 음수가 될 수 있습니다.
release_dates = pd.to_datetime(training_data["release_date"], errors="coerce")
invalid_release_dates = int(release_dates.isna().sum())
X["days_since_release_2024"] = (
    reference_date - release_dates
).dt.days.astype(float)

# 플랫폼 지원 여부를 0과 1로 바꾸고, 리뷰 수는 log1p 및 리뷰 존재 여부로 표현합니다.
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
X.loc[review_counts <= 0, "pct_pos_total"] = np.nan

# train_test_split으로 80%를 교차검증용 학습 데이터, 20%를 최종 평가용으로 나눕니다.
y = training_data["price_2025"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

# 가격 탐색 통계와 가격 변화 비율은 학습용 분할만 사용해 계산합니다.
past_prices_train = X_train["price_2024"]
future_prices_train = y_train
price_change_train = future_prices_train - past_prices_train
training_rows = len(X_train)
price_increase_count = int(price_change_train.gt(0).sum())
price_decrease_count = int(price_change_train.lt(0).sum())
price_same_count = int(price_change_train.eq(0).sum())
became_free_count = int(
    (past_prices_train.gt(0) & future_prices_train.eq(0)).sum()
)

# 같은 5개 fold를 모든 회귀 모델과 과거 가격 기준선에 적용합니다.
cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
fold_count = cross_validation.get_n_splits()
model_specs = [
    ("DummyRegressor", DummyRegressor(strategy="mean")),
    ("LinearRegression", LinearRegression()),
    ("KNeighborsRegressor", KNeighborsRegressor(n_neighbors=5, n_jobs=-1)),
    ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=42)),
    (
        "RandomForestRegressor",
        RandomForestRegressor(
            n_estimators=80,
            random_state=42,
            n_jobs=-1,
        ),
    ),
    (
        "GradientBoostingRegressor",
        GradientBoostingRegressor(
            n_estimators=80,
            max_depth=2,
            random_state=42,
        ),
    ),
]

# 결과 파일에 가격 품질, 입력 제한, 탐색 통계를 기록합니다.
report_lines = [
    "PlayWorth 2024년 가격 정보 기반 2025년 가격 예측 실험",
    "=" * 62,
    "",
    "1. 데이터 결합 및 가격 처리",
    f"2024년 원본 행 수: {len(may_data):,}",
    f"2025년 원본 행 수: {len(march_data):,}",
    f"내부 결합된 게임 수: {len(joined):,}",
    f"2024년 AppID 자료형: {may_appid_dtype} (열 이름을 appid로 변경)",
    f"2025년 appid 자료형: {march_appid_dtype}",
    f"결합 전 appid 결측 행 제외: 2024년 {may_missing_appids:,}개, "
    f"2025년 {march_missing_appids:,}개",
    f"appid 중복 행: 2024년 {may_duplicate_rows:,}개, "
    f"2025년 {march_duplicate_rows:,}개",
    "결합 방식: appid 기준 일대일 내부 결합(validate='one_to_one')",
    "",
    "결합 데이터의 가격 상태:",
]
for label, status in [
    ("2024년 price", status_2024),
    ("2025년 price", status_2025),
]:
    report_lines.append(
        f"  {label}: 결측 {status['missing']:,}, "
        f"숫자 변환 실패 {status['not_numeric']:,}, "
        f"음수 {status['negative']:,}, 0 {status['zero']:,}, "
        f"양수 {status['positive']:,}"
    )
report_lines.extend(
    [
        f"2024년 가격이 양수가 아니어서 제외: {prior_price_excluded:,}개",
        f"2025년 목표 가격 결측/숫자 변환 실패로 제외: "
        f"{target_missing_or_invalid:,}개",
        f"2025년 목표 가격 음수로 제외: {target_negative:,}개",
        f"학습 후보에 유지한 2025년 목표 가격 0원 게임: "
        f"{target_zero_retained:,}개",
        "가격 결측값과 음수값은 서로 구분해 집계했습니다. 2025년 가격 0은 "
        "임의로 제거하지 않았습니다.",
        "두 시점 가격의 정의와 통화가 동일한지는 아직 확인되지 않았습니다.",
        "",
        "2. 예측 변수와 전처리",
        "y: 2025년 3월 price",
        "X는 2024년 5월의 과거 가격, 출시 후 경과 일수, required_age, "
        "dlc_count, achievements, windows, mac, linux, genres, categories, "
        "supported_languages 개수, pct_pos_total, num_reviews_total로 구성했습니다.",
        "appid와 name은 결합·식별 용도로만 사용하고 X에서는 제외했습니다.",
        "2025년에는 appid와 목표 price만 읽었습니다. discount를 포함한 "
        "다른 2025년 변수는 모델 입력에 사용하지 않았습니다.",
        "출시 후 경과 일수는 2024-05-31을 기준으로 계산했습니다.",
        "장르·카테고리 리스트는 ast.literal_eval로 파싱했습니다. "
        "파싱 실패는 빈 리스트로 대체하고 Pipeline에서 학습 fold별로 인코딩했습니다.",
        f"리스트 파싱 실패: genres {parse_failure_counts['genres']:,}, "
        f"categories {parse_failure_counts['categories']:,}, "
        f"supported_languages {parse_failure_counts['supported_languages']:,}",
        f"출시일 변환 실패/결측: {invalid_release_dates:,}개",
        "리뷰 수는 log1p 변환하고 리뷰 존재 여부 변수를 추가했습니다. "
        "리뷰가 없거나 리뷰 수가 유효하지 않으면 pct_pos_total을 결측으로 두었습니다.",
        "숫자 결측값은 학습 fold의 중앙값, 이진값 결측은 최빈값으로 대체합니다. "
        "범주 인코딩과 스케일링도 각 학습 fold에서만 fit합니다.",
        "",
        "3. 데이터 분할 및 학습용 가격 탐색",
        f"학습용 데이터: {len(X_train):,}개 (80%)",
        f"최종 시험용 데이터: {len(X_test):,}개 (20%)",
        "최종 시험용 데이터는 탐색, 교차검증, 모델 비교에 사용하지 않았습니다.",
        "학습용 데이터의 과거 가격 통계:",
        X_train["price_2024"].describe().to_string(
            float_format=lambda value: f"{value:,.4f}"
        ),
        "학습용 데이터의 2025년 가격 통계:",
        y_train.describe().to_string(float_format=lambda value: f"{value:,.4f}"),
        f"학습용 가격 Pearson 상관계수: "
        f"{past_prices_train.corr(future_prices_train, method='pearson'):.6f}",
        f"학습용 가격 Spearman 상관계수: "
        f"{past_prices_train.corr(future_prices_train, method='spearman'):.6f}",
        "학습용 가격 변화 (분모는 학습용 게임 수):",
        f"  상승: {price_increase_count:,}개 ({price_increase_count / training_rows * 100:.2f}%)",
        f"  하락: {price_decrease_count:,}개 ({price_decrease_count / training_rows * 100:.2f}%)",
        f"  동일: {price_same_count:,}개 ({price_same_count / training_rows * 100:.2f}%)",
        f"  무료로 변경: {became_free_count:,}개 "
        f"({became_free_count / training_rows * 100:.2f}%; 하락 게임에 포함)",
        "",
        f"4. 모델 비교: {fold_count}-fold 교차검증 (학습 데이터만 사용)",
        "RandomForest는 80개 트리, GradientBoosting은 80개 얕은 트리로 설정해 "
        "연산량을 제한했습니다. 모든 모델은 동일한 fold 분할을 사용합니다.",
        "평가 지표는 2025년 가격 단위의 예측값으로 계산했습니다.",
        "변경 가격 오차는 해당 검증 fold에서 2024년과 2025년 가격이 다른 게임만 대상으로 합니다.",
    ]
)

# 각 모델을 동일한 fold로 평가하며 진행 상황을 터미널에 표시합니다.
results_rows = []
all_models = [("Persistence Baseline", None)] + model_specs
for model_name, base_model in all_models:
    fold_r2 = []
    fold_mae = []
    fold_rmse = []
    fold_changed_mae = []
    fold_changed_rmse = []
    changed_validation_count = 0
    print(f"\n[{model_name}] {fold_count}-fold 교차검증 시작", flush=True)

    for fold_number, (train_indices, validation_indices) in enumerate(
        cross_validation.split(X_train, y_train),
        start=1,
    ):
        print(
            f"[{model_name}] fold {fold_number}/{fold_count} 평가 중...",
            flush=True,
        )
        X_fold_train = X_train.iloc[train_indices]
        X_fold_validation = X_train.iloc[validation_indices]
        y_fold_train = y_train.iloc[train_indices]
        y_fold_validation = y_train.iloc[validation_indices]

        if model_name == "Persistence Baseline":
            # 별도로 학습하지 않고 2024년 가격을 그대로 2025년 예측값으로 사용합니다.
            predictions = X_fold_validation["price_2024"].to_numpy()
        else:
            estimator = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor()),
                    ("regressor", clone(base_model)),
                ]
            )
            estimator.fit(X_fold_train, y_fold_train)
            predictions = estimator.predict(X_fold_validation)

        fold_r2.append(r2_score(y_fold_validation, predictions))
        fold_mae.append(
            mean_absolute_error(y_fold_validation, predictions)
        )
        fold_rmse.append(
            np.sqrt(mean_squared_error(y_fold_validation, predictions))
        )

        changed_mask = (
            y_fold_validation.to_numpy()
            != X_fold_validation["price_2024"].to_numpy()
        )
        changed_count = int(changed_mask.sum())
        changed_validation_count += changed_count
        if changed_count:
            changed_actual = y_fold_validation.to_numpy()[changed_mask]
            changed_predictions = np.asarray(predictions)[changed_mask]
            fold_changed_mae.append(
                mean_absolute_error(changed_actual, changed_predictions)
            )
            fold_changed_rmse.append(
                np.sqrt(mean_squared_error(changed_actual, changed_predictions))
            )
        else:
            fold_changed_mae.append(np.nan)
            fold_changed_rmse.append(np.nan)

        print(
            f"[{model_name}] fold {fold_number}/{fold_count} 완료 "
            f"(변경 가격 게임 {changed_count:,}개)",
            flush=True,
        )

    r2_mean, r2_std = mean_and_std(fold_r2)
    mae_mean, mae_std = mean_and_std(fold_mae)
    rmse_mean, rmse_std = mean_and_std(fold_rmse)
    changed_mae_mean, changed_mae_std = mean_and_std(fold_changed_mae)
    changed_rmse_mean, changed_rmse_std = mean_and_std(fold_changed_rmse)
    results_rows.append(
        {
            "model": model_name,
            "r2_mean": r2_mean,
            "r2_std": r2_std,
            "mae_mean": mae_mean,
            "mae_std": mae_std,
            "rmse_mean": rmse_mean,
            "rmse_std": rmse_std,
            "changed_validation_games": changed_validation_count,
            "changed_mae_mean": changed_mae_mean,
            "changed_mae_std": changed_mae_std,
            "changed_rmse_mean": changed_rmse_mean,
            "changed_rmse_std": changed_rmse_std,
        }
    )

# 실제 계산된 지표를 표로 만들고, Persistence Baseline과의 차이도 계산합니다.
results = pd.DataFrame(results_rows)
persistence = results.loc[
    results["model"] == "Persistence Baseline"
].iloc[0]
comparison_rows = []
for _, result in results.loc[
    results["model"] != "Persistence Baseline"
].iterrows():
    comparison_rows.append(
        {
            "model": result["model"],
            "mae_diff_vs_persistence": result["mae_mean"] - persistence["mae_mean"],
            "rmse_diff_vs_persistence": result["rmse_mean"] - persistence["rmse_mean"],
            "changed_mae_diff_vs_persistence": (
                result["changed_mae_mean"] - persistence["changed_mae_mean"]
            ),
        }
    )
baseline_comparison = pd.DataFrame(comparison_rows)
best_result = results.loc[results["r2_mean"].idxmax()]
r2_goal_reached = bool(best_result["r2_mean"] >= 0.80)

# 결과 요약을 두 파일에 저장합니다. 시험용 데이터는 끝까지 평가하지 않습니다.
report_lines.extend(
    [
        "",
        "전체 모델의 5-fold 교차검증 평균과 표준편차:",
        results.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        ),
        "",
        "Persistence Baseline 대비 오차 차이 (모델 값 - 과거 가격 기준선 값):",
        "음수이면 해당 모델의 오차가 과거 가격 기준선보다 작습니다.",
        baseline_comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        ),
        "",
        f"최고 평균 교차검증 R²: {best_result['model']} "
        f"({best_result['r2_mean']:.4f})",
        f"R² 0.80 달성 여부: {'달성' if r2_goal_reached else '미달성'}",
        "R²는 음수도 그대로 기록했으며, 최종 시험용 데이터는 평가하지 않았습니다.",
        "별도의 하이퍼파라미터 최적화나 최종 모델 학습은 진행하지 않았습니다.",
    ]
)
results.to_csv(csv_result_path, index=False, encoding="utf-8")
report_lines.extend(
    [
        "",
        f"모델 비교 CSV: {csv_result_path}",
        f"결과 텍스트: {text_result_path}",
    ]
)
report = "\n".join(report_lines)
text_result_path.write_text(report, encoding="utf-8")
print("\n" + report)
