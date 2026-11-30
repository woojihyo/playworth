import ast

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MultiLabelBinarizer, StandardScaler


DEFAULT_REFERENCE_DATE = "2024-05-31"

# 예측을 요청할 때 필요한 2024년 5월 원본 입력 열입니다.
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
RAW_INPUT_COLUMNS = ["price_2024", *PREDICTOR_NAMES]

# 함수가 만든 파생 변수를 ColumnTransformer에서 처리합니다.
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


def parse_string_list(value):
    """리스트 문자열을 안전하게 읽고, 실패 여부를 함께 반환합니다."""
    if isinstance(value, (list, tuple, set)):
        if all(isinstance(item, str) for item in value):
            return list(value), False
        return [], True

    if not isinstance(value, str):
        return [], not pd.isna(value)

    try:
        parsed_value = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return [], True

    if isinstance(parsed_value, (list, tuple, set)) and all(
        isinstance(item, str) for item in parsed_value
    ):
        return list(parsed_value), False
    return [], True


def count_list_parse_failures(data):
    """데이터 표에서 리스트 형식 열의 파싱 실패 개수를 셉니다."""
    failure_counts = {}
    for column in ["genres", "categories", "supported_languages"]:
        if column not in data.columns:
            raise KeyError(f"필요한 열이 없습니다: {column}")
        failure_counts[column] = sum(
            int(parse_string_list(value)[1]) for value in data[column]
        )
    return failure_counts


def prepare_price_features(raw_data, reference_date=DEFAULT_REFERENCE_DATE):
    """원본 특성을 모델이 학습했던 동일한 파생 변수로 변환합니다.

    사용자 입력 한 행 또는 학습·시험용 여러 행을 모두 처리할 수 있습니다.
    """
    if not isinstance(raw_data, pd.DataFrame):
        raise TypeError("입력 데이터는 pandas DataFrame이어야 합니다.")

    missing_columns = [
        column for column in RAW_INPUT_COLUMNS if column not in raw_data.columns
    ]
    if missing_columns:
        raise KeyError(f"가격 예측 입력에 필요한 열이 없습니다: {missing_columns}")

    features = pd.DataFrame(index=raw_data.index)
    features["price_2024"] = pd.to_numeric(
        raw_data["price_2024"], errors="coerce"
    )

    for column in ["genres", "categories", "supported_languages"]:
        parsed_values = [
            parse_string_list(value)[0] for value in raw_data[column]
        ]
        if column == "supported_languages":
            features["supported_language_count"] = [
                len(value) for value in parsed_values
            ]
        else:
            features[column] = parsed_values

    # 기준일은 호출자가 지정할 수 있으며, 이번 학습 실험은 2024-05-31입니다.
    dates = pd.to_datetime(raw_data["release_date"], errors="coerce")
    features["days_since_release_2024"] = (
        pd.Timestamp(reference_date) - dates
    ).dt.days.astype(float)

    platform_values = {
        True: 1,
        False: 0,
        "True": 1,
        "False": 0,
        "1": 1,
        "0": 0,
        1: 1,
        0: 0,
    }
    for column in ["windows", "mac", "linux"]:
        features[column] = raw_data[column].map(platform_values)

    for column in ["required_age", "dlc_count", "achievements", "pct_pos_total"]:
        features[column] = pd.to_numeric(raw_data[column], errors="coerce")

    review_counts = pd.to_numeric(
        raw_data["num_reviews_total"], errors="coerce"
    ).astype(float)
    features["review_exists"] = review_counts.gt(0).astype(int)
    features["num_reviews_log1p"] = np.log1p(
        review_counts.where(review_counts >= 0)
    )
    # 리뷰가 없거나 리뷰 수가 유효하지 않으면 긍정 평가 비율을 사용하지 않습니다.
    no_valid_reviews = review_counts.isna() | review_counts.le(0)
    features.loc[no_valid_reviews, "pct_pos_total"] = np.nan
    return features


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
    """학습 자료에서 본 여러 장르·카테고리를 각각 0/1 변수로 바꿉니다."""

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
        # 학습 자료에서 보지 못한 새 범주는 무시해 변환 오류를 방지합니다.
        known_rows = [
            [label for label in row if label in self.known_labels_]
            for row in rows
        ]
        return self.encoder_.transform(known_rows)


def make_preprocessor():
    """수치·참거짓·다중 레이블 변수의 결측 처리와 변환을 만듭니다."""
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


def make_price_pipeline(regressor, reference_date=DEFAULT_REFERENCE_DATE):
    """공통 특성 변환·학습형 전처리·모델을 하나의 Pipeline으로 묶습니다."""
    return Pipeline(
        steps=[
            (
                "feature_builder",
                FunctionTransformer(
                    prepare_price_features,
                    kw_args={"reference_date": reference_date},
                    validate=False,
                ),
            ),
            ("preprocessor", make_preprocessor()),
            ("regressor", regressor),
        ]
    )
