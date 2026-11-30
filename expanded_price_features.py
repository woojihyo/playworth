"""2024년 5월 원본 열을 확장 모델용 숫자·범주 특성으로 변환합니다."""

import ast
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from price_features import RAW_INPUT_COLUMNS, prepare_price_features


EXTRA_INPUT_COLUMNS = [
    "tags",
    "developers",
    "publishers",
    "estimated_owners",
    "peak_ccu",
    "positive",
    "negative",
    "recommendations",
    "metacritic_score",
    "average_playtime_forever",
    "median_playtime_forever",
    "average_playtime_2weeks",
    "median_playtime_2weeks",
    "full_audio_languages",
    "user_score",
]
REQUIRED_INPUT_COLUMNS = [*RAW_INPUT_COLUMNS, *EXTRA_INPUT_COLUMNS]
FORBIDDEN_INPUT_COLUMNS = {
    "appid",
    "name",
    "price_2025",
    "price_change",
    "target_delta",
}

LIST_FIELDS = (
    "genres",
    "categories",
    "developers",
    "publishers",
    "full_audio_languages",
)
INTERNAL_LIST_COLUMNS = {
    "genres": "_genre_labels",
    "categories": "_category_labels",
    "developers": "_developer_labels",
    "publishers": "_publisher_labels",
    "full_audio_languages": "_full_audio_language_labels",
    "tags": "_tag_values",
}


def _parse_string_list(value):
    """리스트 원문을 안전하게 파싱하고, 잘못된 값은 빈 목록으로 둡니다."""
    if isinstance(value, (list, tuple, set)):
        if all(isinstance(item, str) for item in value):
            return list(value)
        return []
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return []
    if isinstance(parsed, (list, tuple, set)) and all(
        isinstance(item, str) for item in parsed
    ):
        return list(parsed)
    return []


def _parse_tag_dictionary(value):
    """태그 사전과 투표 수를 파싱합니다."""
    if isinstance(value, dict):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError, TypeError):
            return {}
    else:
        return {}
    if not isinstance(parsed, dict):
        return {}

    tags = {}
    for label, votes in parsed.items():
        if not isinstance(label, str):
            continue
        try:
            numeric_votes = float(votes)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric_votes) and numeric_votes >= 0:
            tags[label] = numeric_votes
    return tags


def _to_numeric(series):
    """CSV 숫자 열의 잘못된 값은 결측으로 바꿉니다."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def _nonnegative_numeric(series):
    """음수 값을 유효하지 않은 값으로 처리합니다."""
    values = _to_numeric(series)
    return values.where(values.ge(0))


def _parse_owner_range(value):
    """'0 - 20,000' 형태의 추정 소유자 범위를 숫자로 바꿉니다."""
    if not isinstance(value, str):
        return np.nan, np.nan
    match = re.fullmatch(r"\s*([\d,]+)\s*-\s*([\d,]+)\s*", value)
    if match is None:
        return np.nan, np.nan
    lower = int(match.group(1).replace(",", ""))
    upper = int(match.group(2).replace(",", ""))
    if lower > upper:
        return np.nan, np.nan
    return float(lower), float(upper)


def build_expanded_feature_frame(raw_data):
    """과거 원본 데이터에서만 학습형 인코딩 이전의 특성을 만듭니다."""
    if not isinstance(raw_data, pd.DataFrame):
        raise TypeError("입력 데이터는 pandas DataFrame이어야 합니다.")

    forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(raw_data.columns)
    if forbidden:
        raise ValueError(
            f"식별자 또는 미래 정보가 모델 입력에 포함되어 있습니다: "
            f"{sorted(forbidden)}"
        )
    unexpected = set(raw_data.columns) - set(REQUIRED_INPUT_COLUMNS)
    if unexpected:
        raise ValueError(
            f"허용 목록 밖의 열이 입력에 포함되어 있습니다: {sorted(unexpected)}"
        )
    missing = [
        column for column in REQUIRED_INPUT_COLUMNS if column not in raw_data
    ]
    if missing:
        raise KeyError(f"확장 입력에 필요한 2024년 열이 없습니다: {missing}")

    # 기존 입력 특성은 price_features.py의 전처리를 그대로 재사용합니다.
    base = prepare_price_features(raw_data)
    features = base.drop(columns=["genres", "categories"]).copy()
    for source_column, internal_column in INTERNAL_LIST_COLUMNS.items():
        if source_column == "tags":
            features[internal_column] = [
                _parse_tag_dictionary(value) for value in raw_data[source_column]
            ]
        elif source_column in {"genres", "categories"}:
            features[internal_column] = base[source_column].tolist()
        else:
            features[internal_column] = [
                _parse_string_list(value) for value in raw_data[source_column]
            ]

    for column in ["genres", "categories"]:
        values = features[INTERNAL_LIST_COLUMNS[column]]
        features[f"{column}_count"] = [len(value) for value in values]
    features["full_audio_language_count"] = [
        len(value) for value in features["_full_audio_language_labels"]
    ]

    for column in ["developers", "publishers"]:
        values = features[INTERNAL_LIST_COLUMNS[column]]
        features[f"{column[:-1]}_count"] = [len(value) for value in values]

    tag_values = features["_tag_values"]
    tag_count = [len(value) for value in tag_values]
    tag_vote_total = [sum(value.values()) for value in tag_values]
    tag_max_vote = [
        max(value.values()) if value else np.nan for value in tag_values
    ]
    features["tag_count"] = tag_count
    features["tag_vote_total"] = tag_vote_total
    features["tag_max_vote"] = tag_max_vote
    features["log1p_tag_vote_total"] = np.log1p(
        pd.Series(tag_vote_total, index=features.index).where(
            pd.Series(tag_vote_total, index=features.index).ge(0)
        )
    )
    features["log1p_tag_max_vote"] = np.log1p(
        pd.Series(tag_max_vote, index=features.index).where(
            pd.Series(tag_max_vote, index=features.index).ge(0)
        )
    )

    owner_ranges = raw_data["estimated_owners"].map(_parse_owner_range)
    features["estimated_owners_min"] = owner_ranges.map(lambda bounds: bounds[0])
    features["estimated_owners_max"] = owner_ranges.map(lambda bounds: bounds[1])
    features["estimated_owners_midpoint"] = (
        features["estimated_owners_min"] + features["estimated_owners_max"]
    ) / 2
    features["estimated_owners_parse_missing"] = (
        features["estimated_owners_midpoint"].isna().astype(float)
    )

    for column in ["peak_ccu", "positive", "negative", "recommendations"]:
        values = _nonnegative_numeric(raw_data[column])
        features[column] = values
        features[f"log1p_{column}"] = np.log1p(values)
        features[f"{column}_missing_or_invalid"] = values.isna().astype(float)

    positive = _nonnegative_numeric(raw_data["positive"])
    negative = _nonnegative_numeric(raw_data["negative"])
    valid_review_counts = positive.notna() & negative.notna()
    total_reviews = (positive + negative).where(valid_review_counts)
    valid_total_reviews = total_reviews.gt(0)
    features["positive_negative_review_total"] = total_reviews
    features["positive_review_ratio"] = (
        positive / total_reviews.where(valid_total_reviews)
    )
    features["negative_review_ratio"] = (
        negative / total_reviews.where(valid_total_reviews)
    )
    features["positive_negative_ratio_missing"] = (
        features["positive_review_ratio"].isna().astype(float)
    )
    features["log1p_positive_negative_review_total"] = np.log1p(
        total_reviews.where(total_reviews.ge(0))
    )

    for column in [
        "average_playtime_forever",
        "median_playtime_forever",
        "average_playtime_2weeks",
        "median_playtime_2weeks",
    ]:
        values = _nonnegative_numeric(raw_data[column])
        features[column] = values
        features[f"log1p_{column}"] = np.log1p(values)
        # 0의 의미를 단정하지 않고, 원값·로그값과 별도로 indicator를 둡니다.
        features[f"{column}_is_zero"] = (
            _to_numeric(raw_data[column]).eq(0).astype(float)
        )
        features[f"{column}_missing_or_invalid"] = values.isna().astype(float)

    for column in ["metacritic_score", "user_score"]:
        values = _to_numeric(raw_data[column])
        features[column] = values
        features[f"{column}_is_zero"] = values.eq(0).astype(float)
        features[f"{column}_missing"] = values.isna().astype(float)

    features["reported_review_count"] = _nonnegative_numeric(
        raw_data["num_reviews_total"]
    )
    features["log1p_reported_review_count"] = np.log1p(
        features["reported_review_count"]
    )

    # 모델에 넣기 직전에는 내부 범주 목록만 남기고 문자열을 수치로 인코딩합니다.
    if {"appid", "name", "price_2025", "price_change"}.intersection(features.columns):
        raise AssertionError("확장 특성에 식별자 또는 미래 정보가 들어갔습니다.")
    return features


def _unique_labels(values):
    """한 게임에 중복 기록된 범주가 있어도 한 번만 셉니다."""
    return set(value for value in values if isinstance(value, str))


class FoldAwareCategoryEncoder(BaseEstimator, TransformerMixin):
    """범주 빈도와 상위 범주를 각 CV 학습 fold에서만 학습합니다."""

    def __init__(
        self,
        min_tag_frequency=20,
        max_tags=40,
        min_genre_frequency=5,
        max_genres=40,
        min_category_frequency=25,
        max_categories=60,
        min_company_frequency=20,
    ):
        self.min_tag_frequency = min_tag_frequency
        self.max_tags = max_tags
        self.min_genre_frequency = min_genre_frequency
        self.max_genres = max_genres
        self.min_category_frequency = min_category_frequency
        self.max_categories = max_categories
        self.min_company_frequency = min_company_frequency

    @staticmethod
    def _row_label_counts(rows):
        counts = Counter()
        for values in rows:
            counts.update(_unique_labels(values))
        return counts

    @staticmethod
    def _top_labels(counts, minimum, maximum):
        eligible = [
            (label, count)
            for label, count in counts.items()
            if count >= minimum
        ]
        eligible.sort(key=lambda entry: (-entry[1], entry[0]))
        return [label for label, _ in eligible[:maximum]]

    def _fit_company_frequencies(self, rows):
        counts = self._row_label_counts(rows)
        frequent = {
            label: count / max(len(rows), 1)
            for label, count in counts.items()
            if count >= self.min_company_frequency
        }
        rare_count = sum(
            count
            for count in counts.values()
            if count < self.min_company_frequency
        )
        rare_frequency = rare_count / max(len(rows), 1)
        return frequent, rare_frequency

    def fit(self, X, y=None):
        """학습 fold의 범주 출현 빈도만으로 인코더를 구성합니다."""
        _ = y
        required_internal = list(INTERNAL_LIST_COLUMNS.values())
        missing = [column for column in required_internal if column not in X]
        if missing:
            raise KeyError(f"범주 인코딩에 필요한 열이 없습니다: {missing}")

        self.numeric_columns_ = [
            column for column in X.columns if column not in required_internal
        ]
        self.tag_labels_ = self._top_labels(
            self._row_label_counts(
                [list(tags.keys()) for tags in X["_tag_values"]]
            ),
            self.min_tag_frequency,
            self.max_tags,
        )
        self.genre_labels_ = self._top_labels(
            self._row_label_counts(X["_genre_labels"]),
            self.min_genre_frequency,
            self.max_genres,
        )
        self.category_labels_ = self._top_labels(
            self._row_label_counts(X["_category_labels"]),
            self.min_category_frequency,
            self.max_categories,
        )
        (
            self.developer_frequencies_,
            self.developer_rare_frequency_,
        ) = self._fit_company_frequencies(X["_developer_labels"])
        (
            self.publisher_frequencies_,
            self.publisher_rare_frequency_,
        ) = self._fit_company_frequencies(X["_publisher_labels"])
        self.n_training_rows_ = len(X)
        return self

    @staticmethod
    def _add_multi_hot_features(columns, rows, labels, prefix):
        selected = set(labels)
        for index, label in enumerate(labels):
            columns[f"{prefix}_top_{index:03d}"] = [
                float(label in _unique_labels(values)) for values in rows
            ]
        columns[f"{prefix}_other_count"] = [
            float(len(_unique_labels(values) - selected)) for values in rows
        ]

    @staticmethod
    def _add_company_features(columns, rows, frequencies, rare_frequency, prefix):
        mean_frequencies = []
        max_frequencies = []
        rare_counts = []
        for values in rows:
            labels = sorted(_unique_labels(values))
            encoded = [
                frequencies.get(label, rare_frequency) for label in labels
            ]
            mean_frequencies.append(
                float(np.mean(encoded)) if encoded else 0.0
            )
            max_frequencies.append(max(encoded) if encoded else 0.0)
            rare_counts.append(
                float(sum(label not in frequencies for label in labels))
            )
        columns[f"{prefix}_frequency_mean"] = mean_frequencies
        columns[f"{prefix}_frequency_max"] = max_frequencies
        columns[f"{prefix}_rare_count"] = rare_counts

    def transform(self, X):
        """학습 fold에서 정한 범주 사전으로 학습·검증 행을 변환합니다."""
        if not hasattr(self, "numeric_columns_"):
            raise RuntimeError("범주 인코더를 먼저 fit해야 합니다.")
        missing = [
            column
            for column in [*self.numeric_columns_, *INTERNAL_LIST_COLUMNS.values()]
            if column not in X
        ]
        if missing:
            raise KeyError(f"변환 입력에 필요한 열이 없습니다: {missing}")

        encoded_columns = {}
        self._add_multi_hot_features(
            encoded_columns,
            X["_tag_values"],
            self.tag_labels_,
            "tag",
        )
        self._add_multi_hot_features(
            encoded_columns,
            X["_genre_labels"],
            self.genre_labels_,
            "genre",
        )
        self._add_multi_hot_features(
            encoded_columns,
            X["_category_labels"],
            self.category_labels_,
            "category",
        )
        self._add_company_features(
            encoded_columns,
            X["_developer_labels"],
            self.developer_frequencies_,
            self.developer_rare_frequency_,
            "developer",
        )
        self._add_company_features(
            encoded_columns,
            X["_publisher_labels"],
            self.publisher_frequencies_,
            self.publisher_rare_frequency_,
            "publisher",
        )

        encoded = pd.DataFrame(encoded_columns, index=X.index)
        output = pd.concat([X[self.numeric_columns_], encoded], axis=1)
        output = output.apply(pd.to_numeric, errors="coerce")
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in output.dtypes):
            raise TypeError("확장 전처리 결과에 숫자가 아닌 열이 남아 있습니다.")
        return output


class FoldMedianImputer:
    """중간값과 결측 indicator를 fold 학습 행에서만 학습합니다."""

    def fit(self, X):
        self.columns_ = list(X.columns)
        self.medians_ = X.median(axis=0).fillna(0.0)
        self.indicator_columns_ = [
            f"{column}_was_missing" for column in self.columns_
        ]
        return self

    def transform(self, X):
        if not hasattr(self, "columns_"):
            raise RuntimeError("결측값 대체기를 먼저 fit해야 합니다.")
        values = X[self.columns_].copy()
        missing = values.isna().astype(np.float32)
        values = values.fillna(self.medians_)
        matrix = np.concatenate(
            [
                values.to_numpy(dtype=np.float32),
                missing.to_numpy(dtype=np.float32),
            ],
            axis=1,
        )
        return matrix
