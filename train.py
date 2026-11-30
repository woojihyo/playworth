import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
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


# Windows 터미널에서도 한국어 안내와 결과가 올바르게 보이도록 설정합니다.
sys.stdout.reconfigure(encoding="utf-8")

# 입력 데이터, 결과 파일, 날짜 기준을 설정합니다.
project_folder = Path(__file__).resolve().parent
data_path = project_folder / "dataset" / "filtered_games.csv"
text_result_path = project_folder / "training_result.txt"
csv_result_path = project_folder / "model_comparison.csv"
reference_date = pd.Timestamp("2025-03-31")

# 입력 변수는 요청된 열로만 제한합니다. 게임 식별 정보와 플레이타임 열은 넣지 않습니다.
feature_columns = [
    "price",
    "required_age",
    "dlc_count",
    "achievements",
    "windows",
    "mac",
    "linux",
    "release_date",
    "genres",
    "categories",
    "supported_languages",
    "pct_pos_total",
    "num_reviews_total",
]
target_column = "playtime_hours"
list_columns = ["genres", "categories", "supported_languages"]

numeric_features = [
    "price",
    "required_age",
    "dlc_count",
    "achievements",
    "release_days",
    "supported_language_count",
    "pct_pos_total",
    "num_reviews_log1p",
]
binary_features = ["windows", "mac", "linux", "review_exists"]


def parse_string_list(value):
    """문자열로 저장된 리스트를 안전하게 읽고, 실패 여부를 함께 돌려줍니다."""
    if pd.isna(value):
        return [], False

    try:
        parsed_value = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return [], True

    # 예상한 리스트 형식이고 각 값이 문자열일 때만 사용합니다.
    if isinstance(parsed_value, list) and all(
        isinstance(item, str) for item in parsed_value
    ):
        return parsed_value, False
    return [], True


def normalize_label_rows(values):
    """DataFrame 또는 배열에서 MultiLabelBinarizer가 받을 리스트들을 꺼냅니다."""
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

    # 결측값이나 잘못된 값은 범주가 없는 빈 리스트로 다룹니다.
    return [
        list(row) if isinstance(row, (list, tuple, set)) else []
        for row in rows
    ]


class MultiLabelOneHotEncoder(BaseEstimator, TransformerMixin):
    """한 열의 여러 범주를 학습 데이터 기준으로 원-핫 인코딩합니다."""

    def fit(self, X, _y=None):
        _ = _y
        label_rows = normalize_label_rows(X)
        self.encoder_ = MultiLabelBinarizer()
        self.encoder_.fit(label_rows)
        self.known_labels_ = set(self.encoder_.classes_)
        return self

    def transform(self, X):
        if not hasattr(self, "encoder_"):
            raise RuntimeError("인코더를 먼저 fit해야 합니다.")

        label_rows = normalize_label_rows(X)
        # 학습 중 보지 못한 범주는 제외하여 알 수 없는 범주도 안전하게 처리합니다.
        known_label_rows = [
            [label for label in row if label in self.known_labels_]
            for row in label_rows
        ]
        return self.encoder_.transform(known_label_rows)


def make_preprocessor():
    """결측값 처리, 스케일링, 범주 인코딩을 하나의 전처리기로 묶습니다."""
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


def make_estimator(base_regressor, target_transform):
    """전처리와 회귀 모델을 연결하고, 필요하면 목표값 로그 변환을 추가합니다."""
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("regressor", clone(base_regressor)),
        ]
    )

    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=model_pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
        )
    return model_pipeline


# 데이터를 불러오고 필요한 열이 모두 있는지 확인합니다.
data = pd.read_csv(data_path, low_memory=False)
required_columns = feature_columns + [target_column]
missing_columns = [
    column for column in required_columns if column not in data.columns
]
if missing_columns:
    raise KeyError(f"CSV 파일에 필요한 열이 없습니다: {missing_columns}")

# 입력 변수와 예측 대상만 복사해 불필요한 정보가 모델에 들어가지 않게 합니다.
X = data[feature_columns].copy()
y = pd.to_numeric(data[target_column], errors="coerce")
if y.isna().any():
    raise ValueError("예측 대상 playtime_hours에 숫자가 아닌 값이 있습니다.")

# 리스트 열은 ast.literal_eval로 안전하게 읽고, 열마다 파싱 실패 수를 기록합니다.
parse_failure_counts = {}
for column in list_columns:
    parsed_values = []
    failure_count = 0
    for value in X[column]:
        parsed_value, parse_failed = parse_string_list(value)
        parsed_values.append(parsed_value)
        failure_count += int(parse_failed)
    X[column] = parsed_values
    parse_failure_counts[column] = failure_count

# 지원 언어는 목록 자체 대신 각 게임이 지원하는 언어의 개수를 사용합니다.
X["supported_language_count"] = X["supported_languages"].map(len)
X = X.drop(columns=["supported_languages"])

# 기준일을 데이터 수집일로 오해하지 않도록 가정한 날짜를 명시해 변환합니다.
release_dates = pd.to_datetime(X["release_date"], errors="coerce")
invalid_release_date_count = int(release_dates.isna().sum())
X["release_days"] = (reference_date - release_dates).dt.days.astype(float)
X = X.drop(columns=["release_date"])

# 플랫폼 지원 여부를 숫자 0과 1로 바꿉니다.
for column in ["windows", "mac", "linux"]:
    X[column] = X[column].map(
        {True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}
    )

# 리뷰 개수를 로그 변환하고 리뷰가 있는지 나타내는 변수를 추가합니다.
review_counts = pd.to_numeric(X["num_reviews_total"], errors="coerce").astype(float)
X["review_exists"] = review_counts.gt(0).astype(int)
X["num_reviews_log1p"] = np.log1p(review_counts.where(review_counts >= 0))

# 리뷰가 없거나 리뷰 개수가 유효하지 않으면 긍정 평가 비율을 결측값으로 둡니다.
X["pct_pos_total"] = pd.to_numeric(X["pct_pos_total"], errors="coerce")
X.loc[review_counts <= 0, "pct_pos_total"] = np.nan
X = X.drop(columns=["num_reviews_total"])

# 숫자형 입력값이 문자열로 들어온 경우를 대비해 숫자로 읽고, 바꿀 수 없는 값은 결측 처리합니다.
for column in numeric_features:
    X[column] = pd.to_numeric(X[column], errors="coerce")

# 날짜/리스트 파싱은 데이터에 고정된 규칙을 적용합니다.
# 범주 목록 학습, 결측값 대체, 스케일링은 아래 Pipeline 안에서 각 학습 fold에만 fit됩니다.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
)

# 같은 5개 분할을 모든 모델 조합에 반복 사용합니다.
cross_validation = KFold(n_splits=5, shuffle=True, random_state=42)
models = [
    ("DummyRegressor", DummyRegressor(strategy="mean")),
    ("LinearRegression", LinearRegression()),
    ("KNeighborsRegressor", KNeighborsRegressor()),
    ("DecisionTreeRegressor", DecisionTreeRegressor(random_state=42)),
    (
        "RandomForestRegressor",
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    ),
    ("GradientBoostingRegressor", GradientBoostingRegressor(random_state=42)),
]
target_transforms = ["original", "log1p"]
fold_count = cross_validation.get_n_splits()

# 결과 파일에 기록할 안내와 실제 데이터 점검 결과를 준비합니다.
report_lines = [
    "PlayWorth 1차 회귀 모델 교차검증 비교 결과",
    "=" * 55,
    f"입력 데이터: {data_path}",
    f"전체 행 수: {len(data):,}",
    f"학습용 행 수: {len(X_train):,} (80%)",
    f"최종 시험용 행 수: {len(X_test):,} (20%)",
    "최종 시험용 데이터는 이번 모델 비교나 평가에 사용하지 않았습니다.",
    "",
    "예측 대상: playtime_hours (시간)",
    f"입력 열: {', '.join(feature_columns)}",
    "metacritic_score, tags, appid, name 및 원본 플레이타임 열은 사용하지 않았습니다.",
    "",
    "리스트 문자열 파싱 실패 수 (결측값은 실패 수에 포함하지 않음):",
]
for column in list_columns:
    report_lines.append(f"  {column}: {parse_failure_counts[column]:,}")
report_lines.extend(
    [
        f"release_date 변환 실패/결측 수: {invalid_release_date_count:,}",
        "",
        "날짜 기준 가정: 2025-03-31 기준 출시 후 경과 일수입니다. "
        "실제 데이터 수집일이라고 단정하지 않습니다.",
        "genres와 categories의 범주 인코딩, 결측값 대체, 스케일링은 "
        "각 교차검증 학습 fold에서만 학습했습니다.",
        "지원 언어 목록은 개수로 변환했고, 지원 언어의 원-핫 인코딩은 하지 않았습니다.",
        "num_reviews_total은 log1p 변환했습니다. 리뷰 수가 0 이하인 행의 "
        "pct_pos_total은 결측값으로 두고 학습 fold의 중앙값으로 대체했습니다.",
        "",
        f"교차검증: 학습 데이터 내 {fold_count}-fold, shuffle=True, random_state=42",
        "평가 지표는 모두 원래 시간 단위 기준입니다. "
        "log1p 목표값 모델은 예측 후 expm1으로 복원합니다.",
        "표준편차는 fold 점수의 표본 표준편차(ddof=1)입니다.",
        "이상치를 삭제하지 않았고, 하이퍼파라미터 최적화도 하지 않았습니다.",
        "",
        "교차검증 결과:",
    ]
)

# 각 모델과 목표값 변환 방식에 같은 fold를 적용하고, fold 진행 상황을 표시합니다.
result_rows = []
for model_name, base_regressor in models:
    for target_transform in target_transforms:
        fold_r2_scores = []
        fold_mae_scores = []
        fold_rmse_scores = []
        print(
            f"\n[{model_name} | target={target_transform}] "
            f"{fold_count}-fold 교차검증 시작",
            flush=True,
        )

        for fold_number, (train_indices, validation_indices) in enumerate(
            cross_validation.split(X_train, y_train),
            start=1,
        ):
            print(
                f"[{model_name} | target={target_transform}] "
                f"fold {fold_number}/{fold_count} 학습 중...",
                flush=True,
            )
            estimator = make_estimator(base_regressor, target_transform)
            X_fold_train = X_train.iloc[train_indices]
            X_fold_validation = X_train.iloc[validation_indices]
            y_fold_train = y_train.iloc[train_indices]
            y_fold_validation = y_train.iloc[validation_indices]

            estimator.fit(X_fold_train, y_fold_train)
            # log1p 목표값 모델도 predict에서 시간 단위로 복원된 값을 돌려줍니다.
            predictions = estimator.predict(X_fold_validation)
            fold_r2_scores.append(r2_score(y_fold_validation, predictions))
            fold_mae_scores.append(
                mean_absolute_error(y_fold_validation, predictions)
            )
            fold_rmse_scores.append(
                np.sqrt(mean_squared_error(y_fold_validation, predictions))
            )
            print(
                f"[{model_name} | target={target_transform}] "
                f"fold {fold_number}/{fold_count} 완료",
                flush=True,
            )

        result_rows.append(
            {
                "model": model_name,
                "target_transform": target_transform,
                "r2_mean": np.mean(fold_r2_scores),
                "r2_std": np.std(fold_r2_scores, ddof=1),
                "mae_mean_hours": np.mean(fold_mae_scores),
                "mae_std_hours": np.std(fold_mae_scores, ddof=1),
                "rmse_mean_hours": np.mean(fold_rmse_scores),
                "rmse_std_hours": np.std(fold_rmse_scores, ddof=1),
            }
        )

# 실제 계산된 평균과 표준편차를 비교표로 저장합니다.
results = pd.DataFrame(result_rows)
report_lines.append(
    results.to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    )
)
results.to_csv(csv_result_path, index=False, encoding="utf-8")

# 같은 내용을 UTF-8 텍스트 파일과 터미널에 출력합니다.
report_lines.extend(
    [
        "",
        f"CSV 비교표 저장 위치: {csv_result_path}",
        f"텍스트 결과 저장 위치: {text_result_path}",
    ]
)
report = "\n".join(report_lines)
text_result_path.write_text(report, encoding="utf-8")
print("\n" + report)
