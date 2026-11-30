"""학습 데이터만 사용해 확장 가격 특성과 데이터 품질을 분석합니다."""

import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from price_features import PREDICTOR_NAMES, RAW_INPUT_COLUMNS


PROJECT_FOLDER = Path(__file__).resolve().parent
MAY_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"
MARCH_PATH = PROJECT_FOLDER / "dataset" / "games_march2025_cleaned.csv"
TEXT_RESULT_PATH = PROJECT_FOLDER / "expanded_analysis_result.txt"
SUMMARY_PATH = PROJECT_FOLDER / "expanded_feature_summary.csv"
CORRELATION_PATH = PROJECT_FOLDER / "expanded_feature_correlations.csv"

REFERENCE_DATE = pd.Timestamp("2024-05-31")
TEST_SIZE = 0.20
RANDOM_STATE = 42
EXPECTED_TRAIN_ROWS = 50_732
EXPECTED_TEST_ROWS = 12_683

# 모든 입력 후보는 2024년 5월 CSV에서만 가져옵니다.
EXTRA_SOURCE_COLUMNS = [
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
SOURCE_FEATURE_COLUMNS = list(
    dict.fromkeys(
        [
            "price_2024",
            *PREDICTOR_NAMES,
            *EXTRA_SOURCE_COLUMNS,
        ]
    )
)

STRUCTURED_COLUMNS = {
    "genres",
    "categories",
    "supported_languages",
    "full_audio_languages",
    "developers",
    "publishers",
    "tags",
}

FEATURE_NOTES = {
    "price_2024": "2024년 5월 기준 가격; 기존 모델의 입력 변수",
    "release_date": "2024년 5월 데이터에 기록된 출시일",
    "required_age": "2024년 5월 연령 제한",
    "dlc_count": "2024년 5월 기준 DLC 수",
    "achievements": "2024년 5월 기준 도전 과제 수",
    "windows": "2024년 5월 Windows 지원 여부",
    "mac": "2024년 5월 macOS 지원 여부",
    "linux": "2024년 5월 Linux 지원 여부",
    "genres": "리스트 파싱 후 장르 수; 다중 범주도 별도 인코딩 가능",
    "categories": "리스트 파싱 후 카테고리 수",
    "supported_languages": "리스트 파싱 후 지원 언어 수",
    "pct_pos_total": "2024년 5월 전체 긍정 평가 비율; 리뷰 없을 때 의미에 주의",
    "num_reviews_total": "2024년 5월 전체 리뷰 수; 기존 모델은 log1p 사용",
    "tags": "태그 사전의 항목 수와 투표 수 합계; 인기도와 동시 변동 가능",
    "developers": "개발사 목록 및 개발사 수; ID는 고차원 범주",
    "publishers": "배급사 목록 및 배급사 수; ID는 고차원 범주",
    "estimated_owners": "소유자 추정 범위; 범위 중간값은 근사치",
    "peak_ccu": "2024년 5월 스냅샷의 최대 동시 접속자 수",
    "positive": "2024년 5월 누적 긍정 리뷰 수",
    "negative": "2024년 5월 누적 부정 리뷰 수",
    "recommendations": "2024년 5월 추천 수",
    "metacritic_score": "Metacritic 점수; 결측·0의 정의 확인 필요",
    "average_playtime_forever": "누적 평균 플레이타임; 0의 의미는 데이터만으로 확정 불가",
    "median_playtime_forever": "누적 중앙값 플레이타임; 0의 의미는 데이터만으로 확정 불가",
    "average_playtime_2weeks": "최근 2주 평균 플레이타임; 스냅샷 기준",
    "median_playtime_2weeks": "최근 2주 중앙값 플레이타임; 스냅샷 기준",
    "full_audio_languages": "전체 음성 언어 리스트의 항목 수",
    "user_score": "데이터 제공처의 사용자 점수; 척도 및 0의 정의 확인 필요",
}


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 열을 찾습니다."""
    return next(
        (
            column
            for column in columns
            if column.casefold() == expected_name.casefold()
        ),
        None,
    )


def normalize_appid(values):
    """정수형 AppID와 숫자 문자열 AppID를 같은 형식으로 맞춥니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_numeric = (values.isna() | numeric_values.notna()).all()
    all_integers = non_missing_numeric.mod(1).eq(0).all()

    if all_numeric and all_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def load_training_rows():
    """기존 결합 및 분할 규칙으로 학습 행만 반환합니다."""
    may_headers = pd.read_csv(MAY_PATH, nrows=0).columns.tolist()
    march_headers = pd.read_csv(MARCH_PATH, nrows=0).columns.tolist()
    may_header_map = {column.casefold(): column for column in may_headers}
    may_id_column = find_column(may_headers, "appid")
    march_id_column = find_column(march_headers, "appid")
    may_price_column = find_column(may_headers, "price")
    march_price_column = find_column(march_headers, "price")
    if any(
        column is None
        for column in (
            may_id_column,
            march_id_column,
            may_price_column,
            march_price_column,
        )
    ):
        raise KeyError("두 CSV에 AppID와 price 열이 모두 있어야 합니다.")

    missing_predictors = [
        column for column in PREDICTOR_NAMES if column not in may_headers
    ]
    if missing_predictors:
        raise KeyError(
            f"2024년 CSV에서 기존 학습 입력 변수를 찾지 못했습니다: "
            f"{missing_predictors}"
        )

    # 존재하는 2024년 과거 열만 읽고, 2025년 자료는 AppID와 목표 가격만 읽습니다.
    may_rename = {
        may_id_column: "appid",
        may_price_column: "price_2024",
    }
    for column in SOURCE_FEATURE_COLUMNS:
        actual_column = may_header_map.get(column.casefold())
        if actual_column is not None:
            may_rename[actual_column] = column
    name_column = may_header_map.get("name")
    if name_column is not None:
        may_rename[name_column] = "name"

    may_read_columns = list(dict.fromkeys(may_rename))
    march_rename = {
        march_id_column: "appid",
        march_price_column: "price_2025",
    }
    march_data = pd.read_csv(
        MARCH_PATH,
        usecols=list(march_rename),
        low_memory=False,
    ).rename(columns=march_rename)
    may_data = pd.read_csv(
        MAY_PATH,
        usecols=may_read_columns,
        low_memory=False,
    ).rename(columns=may_rename)

    may_appid_dtype = str(may_data["appid"].dtype)
    march_appid_dtype = str(march_data["appid"].dtype)
    missing_appids = {
        "may_2024": int(may_data["appid"].isna().sum()),
        "march_2025": int(march_data["appid"].isna().sum()),
    }
    may_data["appid"] = normalize_appid(may_data["appid"])
    march_data["appid"] = normalize_appid(march_data["appid"])

    duplicate_appids = {
        "may_2024": int(may_data["appid"].dropna().duplicated().sum()),
        "march_2025": int(march_data["appid"].dropna().duplicated().sum()),
    }
    if any(duplicate_appids.values()):
        raise ValueError(
            "AppID 중복으로 일대일 결합이 불가능합니다. "
            f"중복 개수: {duplicate_appids}"
        )

    may_data = may_data.loc[may_data["appid"].notna()].copy()
    march_data = march_data.loc[march_data["appid"].notna()].copy()
    joined = may_data.merge(
        march_data[["appid", "price_2025"]],
        on="appid",
        how="inner",
        validate="one_to_one",
    )
    joined["price_2024"] = pd.to_numeric(
        joined["price_2024"],
        errors="coerce",
    )
    joined["price_2025"] = pd.to_numeric(
        joined["price_2025"],
        errors="coerce",
    )

    # 2024년 가격은 양수, 2025년 목표 가격은 0 이상이어야 합니다.
    prior_price_games = joined.loc[joined["price_2024"].gt(0)].copy()
    valid_target = (
        prior_price_games["price_2025"].notna()
        & prior_price_games["price_2025"].ge(0)
    )
    candidates = prior_price_games.loc[valid_target].copy()

    # 기존 학습 코드와 같은 80/20 split을 사용하되 holdout 행은 즉시 버립니다.
    X = candidates[RAW_INPUT_COLUMNS].copy()
    y = candidates["price_2025"]
    X_train, _holdout_X, y_train, _holdout_y = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    holdout_rows = len(_holdout_X)
    del _holdout_X, _holdout_y
    training_rows = candidates.loc[X_train.index].copy()
    training_rows["price_2025"] = y_train

    if (
        len(training_rows) != EXPECTED_TRAIN_ROWS
        or holdout_rows != EXPECTED_TEST_ROWS
    ):
        raise ValueError(
            "기존 학습/holdout 분할 크기와 다릅니다. "
            f"학습 {len(training_rows):,}/{EXPECTED_TRAIN_ROWS:,}, "
            f"holdout {holdout_rows:,}/{EXPECTED_TEST_ROWS:,}"
        )

    data_summary = {
        "may_rows": len(may_data),
        "march_rows": len(march_data),
        "joined_rows": len(joined),
        "candidate_rows": len(candidates),
        "train_rows": len(training_rows),
        "known_holdout_rows": len(candidates) - len(training_rows),
        "may_appid_dtype": may_appid_dtype,
        "march_appid_dtype": march_appid_dtype,
        "missing_appids": missing_appids,
        "duplicate_appids": duplicate_appids,
        "prior_price_excluded": int(len(joined) - len(prior_price_games)),
        "invalid_target_excluded": int(
            len(prior_price_games) - len(candidates)
        ),
        "target_zero_rows": int(candidates["price_2025"].eq(0).sum()),
        "available_may_columns": may_headers,
        "available_march_columns": march_headers,
    }
    return training_rows, data_summary


def parse_structured_value(value):
    """리스트·태그 사전 문자열을 안전하게 파싱합니다."""
    if value is None or (not isinstance(value, (list, tuple, set, dict)) and pd.isna(value)):
        return None, False
    if isinstance(value, (list, tuple, set, dict)):
        return value, False
    if not isinstance(value, str) or not value.strip():
        return None, False
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError, TypeError):
        return None, True
    if isinstance(parsed, (list, tuple, set, dict)):
        return parsed, False
    return None, True


def count_structured_values(data, column, expected_type):
    """구조화된 열에서 항목 수와 파싱 실패 수를 구합니다."""
    if column not in data:
        return pd.Series(np.nan, index=data.index), 0

    counts = []
    failures = 0
    for value in data[column]:
        parsed, failed = parse_structured_value(value)
        failures += int(failed)
        if parsed is None or not isinstance(parsed, expected_type):
            counts.append(np.nan)
        else:
            counts.append(len(parsed))
    return pd.Series(counts, index=data.index, dtype=float), failures


def parse_owner_bounds(value):
    """'0 - 20,000' 형태의 추정 소유자 범위에서 하한·상한을 읽습니다."""
    if not isinstance(value, str):
        return np.nan, np.nan
    match = re.fullmatch(
        r"\s*([\d,]+)\s*-\s*([\d,]+)\s*",
        value,
    )
    if match is None:
        return np.nan, np.nan
    lower = int(match.group(1).replace(",", ""))
    upper = int(match.group(2).replace(",", ""))
    if lower > upper:
        return np.nan, np.nan
    return lower, upper


def numeric_column(data, column):
    """원본 변수에서 숫자로 해석할 수 있는 값만 변환합니다."""
    if column not in data:
        return pd.Series(np.nan, index=data.index, dtype=float)
    return pd.to_numeric(data[column], errors="coerce").astype(float)


def engineer_features(training_rows):
    """2024년 5월 정보에서만 수치형 분석 후보를 만듭니다."""
    features = pd.DataFrame(index=training_rows.index)
    parse_failures = {}

    for column in [
        "price_2024",
        "required_age",
        "dlc_count",
        "achievements",
        "pct_pos_total",
        "num_reviews_total",
        "peak_ccu",
        "positive",
        "negative",
        "recommendations",
        "metacritic_score",
        "average_playtime_forever",
        "median_playtime_forever",
        "average_playtime_2weeks",
        "median_playtime_2weeks",
        "user_score",
    ]:
        if column in training_rows:
            features[column] = numeric_column(training_rows, column)

    for column in ["windows", "mac", "linux"]:
        if column in training_rows:
            features[column] = training_rows[column].map(
                {
                    True: 1,
                    False: 0,
                    "True": 1,
                    "False": 0,
                    "1": 1,
                    "0": 0,
                    1: 1,
                    0: 0,
                }
            ).astype(float)

    for column in [
        "genres",
        "categories",
        "supported_languages",
        "full_audio_languages",
        "developers",
        "publishers",
    ]:
        counts, failures = count_structured_values(
            training_rows,
            column,
            (list, tuple, set),
        )
        if column in training_rows:
            output_column = {
                "genres": "genre_count",
                "categories": "category_count",
                "supported_languages": "supported_language_count",
                "full_audio_languages": "full_audio_language_count",
                "developers": "developer_count",
                "publishers": "publisher_count",
            }[column]
            features[output_column] = counts
            parse_failures[column] = failures

    tag_counts = []
    tag_support_totals = []
    tag_top_support = []
    tag_parse_failures = 0
    if "tags" in training_rows:
        for value in training_rows["tags"]:
            parsed, failed = parse_structured_value(value)
            tag_parse_failures += int(failed)
            if isinstance(parsed, dict):
                numeric_votes = pd.to_numeric(
                    pd.Series(list(parsed.values())),
                    errors="coerce",
                ).dropna()
                tag_counts.append(len(parsed))
                tag_support_totals.append(
                    float(numeric_votes.sum()) if len(numeric_votes) else np.nan
                )
                tag_top_support.append(
                    float(numeric_votes.max()) if len(numeric_votes) else np.nan
                )
            elif isinstance(parsed, (list, tuple, set)):
                tag_counts.append(len(parsed))
                tag_support_totals.append(np.nan)
                tag_top_support.append(np.nan)
            else:
                tag_counts.append(np.nan)
                tag_support_totals.append(np.nan)
                tag_top_support.append(np.nan)
        features["tag_count"] = tag_counts
        features["tag_support_total"] = tag_support_totals
        features["tag_top_support"] = tag_top_support
        parse_failures["tags"] = tag_parse_failures

    if "estimated_owners" in training_rows:
        owner_bounds = training_rows["estimated_owners"].map(parse_owner_bounds)
        features["estimated_owners_min"] = owner_bounds.map(lambda value: value[0])
        features["estimated_owners_max"] = owner_bounds.map(lambda value: value[1])
        features["estimated_owners_midpoint"] = (
            features["estimated_owners_min"] + features["estimated_owners_max"]
        ) / 2

    if "release_date" in training_rows:
        release_dates = pd.to_datetime(
            training_rows["release_date"],
            errors="coerce",
        )
        features["days_since_release_2024"] = (
            REFERENCE_DATE - release_dates
        ).dt.days.astype(float)

    positive = numeric_column(training_rows, "positive")
    negative = numeric_column(training_rows, "negative")
    features["review_count_from_positive_negative"] = pd.concat(
        [positive, negative],
        axis=1,
    ).sum(axis=1, min_count=1)
    review_count = features["review_count_from_positive_negative"]
    valid_review_count = review_count.gt(0)
    features["positive_review_ratio"] = (
        positive / review_count.where(valid_review_count)
    )
    features["negative_review_ratio"] = (
        negative / review_count.where(valid_review_count)
    )
    if "pct_pos_total" in features:
        features["pct_pos_total_after_review_filter"] = (
            features["pct_pos_total"].copy()
        )
        existing_review_counts = features.get(
            "num_reviews_total",
            pd.Series(np.nan, index=features.index, dtype=float),
        )
        no_valid_reviews = (
            existing_review_counts.isna() | existing_review_counts.le(0)
        )
        features.loc[
            no_valid_reviews,
            "pct_pos_total_after_review_filter",
        ] = np.nan

    for column in [
        "num_reviews_total",
        "positive",
        "negative",
        "review_count_from_positive_negative",
        "peak_ccu",
        "average_playtime_forever",
        "median_playtime_forever",
        "average_playtime_2weeks",
        "median_playtime_2weeks",
        "recommendations",
        "tag_support_total",
        "tag_top_support",
        "estimated_owners_min",
        "estimated_owners_max",
        "estimated_owners_midpoint",
    ]:
        if column in features:
            values = features[column]
            features[f"log1p_{column}"] = np.log1p(
                values.where(values.ge(0))
            )

    if "num_reviews_total" in features:
        features["review_exists"] = features["num_reviews_total"].gt(0).astype(float)

    features["price_2025"] = numeric_column(training_rows, "price_2025")
    features["price_change"] = (
        features["price_2025"] - features["price_2024"]
    )
    return features, parse_failures


def sample_values(series, limit=3):
    """CSV 설명에 넣을 짧은 실제 예시를 만듭니다."""
    examples = []
    for value in series.dropna().head(limit):
        rendered = repr(value)
        examples.append(rendered[:160])
    return " | ".join(examples)


def build_feature_summary(training_rows, features, parse_failures):
    """원본 변수와 파생 변수의 타입·결측·0·고유값 통계를 만듭니다."""
    rows = []
    row_count = len(training_rows)

    def add_summary(
        name,
        series,
        source_column,
        role,
        note,
        parsing_failures=0,
        actual_examples=None,
    ):
        missing_count = int(series.isna().sum())
        numeric_values = pd.to_numeric(series, errors="coerce")
        numeric_count = int(numeric_values.notna().sum())
        zero_count = int(numeric_values.eq(0).sum())
        zero_rate = (
            zero_count / numeric_count * 100 if numeric_count else np.nan
        )
        rows.append(
            {
                "feature": name,
                "role": role,
                "source_column_or_formula": source_column,
                "available": True,
                "dtype": str(series.dtype),
                "rows": row_count,
                "missing_count": missing_count,
                "missing_pct": missing_count / row_count * 100,
                "numeric_value_count": numeric_count,
                "zero_count": zero_count,
                "zero_pct_of_numeric": zero_rate,
                "unique_nonmissing": int(series.nunique(dropna=True)),
                "parse_failure_count": parsing_failures,
                "sample_values": (
                    actual_examples
                    if actual_examples is not None
                    else sample_values(series)
                ),
                "interpretation_note": note,
            }
        )

    for column in SOURCE_FEATURE_COLUMNS:
        if column not in training_rows:
            rows.append(
                {
                    "feature": column,
                    "role": "2024년 원본 후보",
                    "source_column_or_formula": column,
                    "available": False,
                    "dtype": "",
                    "rows": row_count,
                    "missing_count": np.nan,
                    "missing_pct": np.nan,
                    "numeric_value_count": 0,
                    "zero_count": 0,
                    "zero_pct_of_numeric": np.nan,
                    "unique_nonmissing": 0,
                    "parse_failure_count": 0,
                    "sample_values": "",
                    "interpretation_note": "2024년 데이터셋에서 열을 찾지 못함",
                }
            )
            continue
        parse_count = parse_failures.get(column, 0)
        add_summary(
            column,
            training_rows[column],
            column,
            "2024년 원본 후보",
            FEATURE_NOTES.get(column, "2024년 5월 과거 정보"),
            parsing_failures=parse_count,
        )

    derived_notes = {
        "genre_count": "파싱 성공한 장르 항목 수",
        "category_count": "파싱 성공한 카테고리 항목 수",
        "supported_language_count": "파싱 성공한 지원 언어 항목 수",
        "full_audio_language_count": "파싱 성공한 전체 음성 언어 항목 수",
        "developer_count": "파싱 성공한 개발사 항목 수",
        "publisher_count": "파싱 성공한 배급사 항목 수",
        "tag_count": "태그 사전 항목 수",
        "tag_support_total": "태그 사전의 숫자 투표 수 합계",
        "tag_top_support": "한 태그의 최대 숫자 투표 수",
        "estimated_owners_min": "추정 소유자 범위의 하한",
        "estimated_owners_max": "추정 소유자 범위의 상한",
        "estimated_owners_midpoint": "하한·상한의 산술 중간값; 근사치",
        "days_since_release_2024": "2024-05-31 - 출시일; 미래 출시일은 음수",
        "review_count_from_positive_negative": "positive + negative",
        "positive_review_ratio": "positive / (positive + negative)",
        "negative_review_ratio": "negative / (positive + negative)",
        "review_exists": "num_reviews_total이 양수인지 여부",
        "pct_pos_total_after_review_filter": (
            "price_features.py와 같이 리뷰 수가 결측 또는 0 이하이면 결측 처리"
        ),
        "price_2025": "목표값; 2025년 가격이며 입력 특성으로 쓰지 않음",
        "price_change": "목표 분석값; price_2025 - price_2024",
    }
    for column in features.columns:
        if column in SOURCE_FEATURE_COLUMNS:
            continue
        if column in {"price_2025", "price_change"}:
            role = "목표 분석값"
        else:
            role = "2024년 파생 입력 후보"
        note = derived_notes.get(
            column,
            "log1p 변환 후보; 음수 입력은 결측 처리",
        )
        add_summary(
            column,
            features[column],
            note,
            role,
            note,
        )

    return pd.DataFrame(rows)


def calculate_correlations(features):
    """학습 데이터의 수치 입력 후보와 두 목표값의 상관을 계산합니다."""
    target_columns = ["price_2025", "price_change"]
    feature_columns = [
        column
        for column in features.columns
        if column not in target_columns
        and pd.api.types.is_numeric_dtype(features[column])
    ]
    rows = []
    for feature in feature_columns:
        for target in target_columns:
            pairs = features[[feature, target]].replace(
                [np.inf, -np.inf],
                np.nan,
            ).dropna()
            if len(pairs) < 2 or pairs[feature].nunique() < 2:
                pearson = np.nan
                spearman = np.nan
            else:
                pearson = pairs[feature].corr(pairs[target], method="pearson")
                spearman = pairs[feature].corr(pairs[target], method="spearman")
            rows.append(
                {
                    "feature": feature,
                    "target": target,
                    "pair_count": len(pairs),
                    "pearson": pearson,
                    "spearman": spearman,
                }
            )
    return pd.DataFrame(rows)


def persistence_cross_validation(training_rows):
    """5-fold CV에서 2024년 가격을 그대로 예측값으로 사용합니다."""
    splitter = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    actual_prices = training_rows["price_2025"].astype(float).reset_index(drop=True)
    previous_prices = training_rows["price_2024"].astype(float).reset_index(drop=True)
    fold_results = []

    for fold_number, (_, validation_indices) in enumerate(
        splitter.split(training_rows),
        start=1,
    ):
        actual = actual_prices.iloc[validation_indices].to_numpy()
        predictions = previous_prices.iloc[validation_indices].to_numpy()
        fold_results.append(
            {
                "fold": fold_number,
                "r2": float(r2_score(actual, predictions)),
                "mae": float(mean_absolute_error(actual, predictions)),
                "rmse": float(
                    np.sqrt(mean_squared_error(actual, predictions))
                ),
            }
        )
    return pd.DataFrame(fold_results)


def describe_price_changes(features):
    """가격 상승·하락·유지 그룹의 크기와 특성을 요약합니다."""
    change = features["price_change"]
    groups = {
        "상승": change.gt(0),
        "하락": change.lt(0),
        "유지": change.eq(0),
    }
    characteristics = [
        "price_2024",
        "price_2025",
        "price_change",
        "positive_review_ratio",
        "negative_review_ratio",
        "tag_count",
        "genre_count",
        "supported_language_count",
        "estimated_owners_midpoint",
        "peak_ccu",
        "log1p_peak_ccu",
        "average_playtime_forever",
        "log1p_average_playtime_forever",
        "median_playtime_forever",
        "log1p_median_playtime_forever",
        "recommendations",
    ]
    results = {}
    for group_name, mask in groups.items():
        group_features = features.loc[mask]
        results[group_name] = {
            "count": int(mask.sum()),
            "mean_change": float(change.loc[mask].mean()),
            "median_change": float(change.loc[mask].median()),
            "characteristics": {
                column: {
                    "mean": float(group_features[column].mean()),
                    "median": float(group_features[column].median()),
                }
                for column in characteristics
                if column in group_features
                and group_features[column].notna().any()
            },
        }
    return results


def summarize_playtime(training_rows):
    """플레이타임의 결측·0 비율과 극단 분위수를 계산합니다."""
    results = {}
    columns = [
        "average_playtime_forever",
        "median_playtime_forever",
        "average_playtime_2weeks",
        "median_playtime_2weeks",
    ]
    for column in columns:
        if column not in training_rows:
            results[column] = {"available": False}
            continue
        values = numeric_column(training_rows, column)
        valid = values.dropna()
        results[column] = {
            "available": True,
            "missing_count": int(values.isna().sum()),
            "zero_count": int(values.eq(0).sum()),
            "zero_pct_of_valid": (
                float(values.eq(0).sum() / len(valid) * 100)
                if len(valid)
                else np.nan
            ),
            "positive_count": int(values.gt(0).sum()),
            "p50": float(valid.quantile(0.50)) if len(valid) else np.nan,
            "p95": float(valid.quantile(0.95)) if len(valid) else np.nan,
            "p99": float(valid.quantile(0.99)) if len(valid) else np.nan,
            "max": float(valid.max()) if len(valid) else np.nan,
        }
    return results


def summarize_structured_examples(training_rows, parse_failures):
    """실제 구조화 필드의 예시와 파싱 결과를 보고서에 넣습니다."""
    result = {}
    for column in sorted(STRUCTURED_COLUMNS):
        if column not in training_rows:
            result[column] = {"available": False}
            continue
        examples = []
        parsed_examples = []
        for value in training_rows[column].dropna():
            examples.append(repr(value)[:220])
            parsed, _ = parse_structured_value(value)
            if parsed is not None:
                parsed_examples.append(
                    f"{type(parsed).__name__} (항목 {len(parsed)})"
                )
            if len(examples) >= 3:
                break
        result[column] = {
            "available": True,
            "dtype": str(training_rows[column].dtype),
            "examples": examples,
            "parsed_examples": parsed_examples,
            "parse_failures": parse_failures.get(column, 0),
        }
    return result


def format_metric(value, digits=6):
    """NaN과 유효한 수치를 일관된 텍스트로 표현합니다."""
    if pd.isna(value):
        return "계산 불가"
    return f"{value:.{digits}f}"


def build_report(
    training_rows,
    data_summary,
    correlations,
    cv_results,
    change_groups,
    playtime_summary,
    structured_examples,
    parse_failures,
):
    """분석에서 실제 계산한 값과 향후 실험 권장안을 기록합니다."""
    lines = [
        "PlayWorth 확장 특성 데이터 분석",
        "=" * 72,
        "",
        "분석 범위 및 누출 방지",
        (
            "2024년 5월 원본 데이터와 2025년 3월의 AppID·price만 내부 결합에 "
            "사용했습니다. 2025년 가격 이외의 2025년 열은 읽지 않았습니다."
        ),
        (
            "기존 조건을 유지했습니다: AppID 일대일 inner join, "
            "2024년 가격 > 0, 2025년 목표 가격 >= 0 (무료 전환 0 포함)."
        ),
        (
            f"기존과 동일하게 후보 {data_summary['candidate_rows']:,}행을 "
            f"80/20(random_state={RANDOM_STATE}) 분할했습니다. "
            f"이 분석에는 학습 {len(training_rows):,}행만 사용하고 "
            f"기존 holdout {data_summary['known_holdout_rows']:,}행은 버렸습니다."
        ),
        (
            "기존 최종 시험용 데이터는 이전 성능 확인에 사용된 데이터이며 "
            "새로운 독립 시험 데이터가 아닙니다. 이번 분석은 시험 점수를 "
            "재계산하거나 시험 데이터를 변수 선택에 사용하지 않았습니다."
        ),
        "train_price.py, tune_price.py, refine_price.py는 import하지 않았습니다. "
        "이번 스크립트는 어떤 머신러닝 모델도 학습하지 않습니다.",
        "",
        "결합 및 학습 분할 확인",
        f"2024년 5월 행: {data_summary['may_rows']:,}",
        f"2025년 3월 행: {data_summary['march_rows']:,}",
        f"AppID 결합 행: {data_summary['joined_rows']:,}",
        f"학습 후보 행: {data_summary['candidate_rows']:,}",
        f"학습 분할 행: {data_summary['train_rows']:,}",
        f"기존 holdout 행(분석하지 않음): {data_summary['known_holdout_rows']:,}",
        f"AppID 자료형: 2024년 {data_summary['may_appid_dtype']}, "
        f"2025년 {data_summary['march_appid_dtype']}",
        f"누락 AppID: {data_summary['missing_appids']}",
        f"중복 AppID: {data_summary['duplicate_appids']}",
        f"양수 기준 가격이 아니어서 제외: "
        f"{data_summary['prior_price_excluded']:,}",
        f"유효하지 않은 목표 가격으로 제외: "
        f"{data_summary['invalid_target_excluded']:,}",
        f"학습 데이터 내 2025년 가격 0: "
        f"{int(training_rows['price_2025'].eq(0).sum()):,}",
        "",
        "2024년 5월 원본 입력 후보 열의 존재 여부",
    ]
    for column in SOURCE_FEATURE_COLUMNS:
        lines.append(
            f"- {column}: {'있음' if column in training_rows.columns else '없음'}"
        )

    lines.extend(["", "실제 구조화 데이터 형식"])
    for column, details in structured_examples.items():
        if not details["available"]:
            lines.append(f"- {column}: 열 없음")
            continue
        lines.append(
            f"- {column}: dtype={details['dtype']}, "
            f"파싱 실패={details['parse_failures']:,}"
        )
        for example in details["examples"]:
            lines.append(f"  예시 원문: {example}")
        if details["parsed_examples"]:
            lines.append(
                f"  파싱 결과: {', '.join(details['parsed_examples'])}"
            )
    lines.append(
        "리스트·태그 사전은 ast.literal_eval로 파싱했습니다. "
        f"파싱 실패 개수: {parse_failures}"
    )

    lines.extend(["", "estimated_owners 범위 파싱"])
    if "estimated_owners" not in training_rows:
        lines.append("estimated_owners 열이 없어 분석하지 못했습니다.")
    else:
        owners = training_rows["estimated_owners"].map(parse_owner_bounds)
        lower = owners.map(lambda value: value[0])
        valid_count = int(lower.notna().sum())
        lines.append(
            f"유효한 '하한 - 상한' 문자열: {valid_count:,}/"
            f"{len(training_rows):,} ({valid_count / len(training_rows) * 100:.2f}%)"
        )
        lines.append(
            "쉼표를 제거해 정수 하한·상한으로 변환하고, 중간값은 "
            "(하한 + 상한) / 2로 계산했습니다."
        )
        lines.append(
            "중간값은 실제 판매량이 아니라 구간의 근사치입니다. "
            f"파싱 실패/결측: {int(lower.isna().sum()):,}"
        )
        lines.append(
            f"유효 범위 예시: "
            f"{training_rows.loc[lower.notna(), 'estimated_owners'].head(3).tolist()}"
        )

    lines.extend(["", "플레이타임 품질 및 극단값"])
    for column, details in playtime_summary.items():
        if not details["available"]:
            lines.append(f"- {column}: 열 없음")
            continue
        lines.append(
            f"- {column}: 결측 {details['missing_count']:,}, "
            f"0 {details['zero_count']:,} "
            f"({format_metric(details['zero_pct_of_valid'], 2)}%), "
            f"양수 {details['positive_count']:,}, "
            f"p50={format_metric(details['p50'], 2)}, "
            f"p95={format_metric(details['p95'], 2)}, "
            f"p99={format_metric(details['p99'], 2)}, "
            f"최대={format_metric(details['max'], 2)}"
        )
    lines.append(
        "플레이타임의 0은 실제 플레이 0시간인지, 미기록·수집 기준의 결과인지 "
        "이 파일만으로 단정하지 않았습니다. 로그 변환은 음수를 결측으로 "
        "처리하고 0은 log1p(0)=0으로 유지했습니다."
    )
    for column in ["num_reviews_total", "pct_pos_total"]:
        if column in training_rows:
            values = pd.to_numeric(training_rows[column], errors="coerce")
            lines.append(
                f"{column}에서 -1 값: {int(values.eq(-1).sum()):,}행 "
                "(원본 값을 결측과 동일하다고 단정하지 않았으며, "
                "기존 전처리 규칙은 리뷰 수 기준으로 적용)"
            )

    lines.extend(["", "가격 수준과 가격 변화"])
    change = training_rows["price_2025"] - training_rows["price_2024"]
    lines.append(
        f"학습 행 가격 기준: 2024 평균 {training_rows['price_2024'].mean():.4f}, "
        f"2025 평균 {training_rows['price_2025'].mean():.4f}"
    )
    lines.append(
        f"가격 변화(2025 - 2024): 평균 {change.mean():+.4f}, "
        f"중앙값 {change.median():+.4f}"
    )
    lines.append(
        "가격 상승/하락/유지: "
        + ", ".join(
            f"{name} {details['count']:,}행 "
            f"(평균 변화 {details['mean_change']:+.4f}, "
            f"중앙값 {details['median_change']:+.4f})"
            for name, details in change_groups.items()
        )
    )
    lines.append("가격 변화 그룹별 선택 특성의 평균 / 중앙값:")
    for group_name, details in change_groups.items():
        lines.append(f"- {group_name} (n={details['count']:,})")
        for feature, stats in details["characteristics"].items():
            lines.append(
                f"  {feature}: 평균 {format_metric(stats['mean'], 3)}, "
                f"중앙값 {format_metric(stats['median'], 3)}"
            )
    lines.append(
        "price_2025는 목표 가격 수준이고 price_change는 "
        "price_2025 - price_2024입니다. 두 대상을 구분해 상관 CSV에 저장했습니다."
    )
    lines.append(
        "price_change와 price_2024는 정의상 price_2024를 공유하므로 "
        "두 변수의 상관에는 수학적 결합 및 평균 회귀가 반영될 수 있으며 "
        "인과관계로 해석하지 않습니다."
    )

    lines.extend(["", "Persistence Baseline 학습 데이터 5-fold 교차검증"])
    lines.append(
        "예측값은 각 검증 행의 2024년 가격 자체이며, 모델 fit 없이 "
        "학습 분할에만 KFold(n_splits=5, shuffle=True, random_state=42)를 적용했습니다."
    )
    for _, row in cv_results.iterrows():
        lines.append(
            f"- fold {int(row['fold'])}: R²={row['r2']:.6f}, "
            f"MAE={row['mae']:.6f}, RMSE={row['rmse']:.6f}"
        )
    for metric in ["r2", "mae", "rmse"]:
        lines.append(
            f"- {metric.upper()} 평균 ± 표본 표준편차: "
            f"{cv_results[metric].mean():.6f} ± "
            f"{cv_results[metric].std(ddof=1):.6f}"
        )

    lines.extend(["", "상관계수 분석"])
    lines.append(
        "expanded_feature_correlations.csv에는 각 수치형 입력 후보와 "
        "price_2025 및 price_change의 pairwise Pearson·Spearman 상관을 "
        "학습 데이터에서 계산해 저장했습니다."
    )
    strongest = correlations.loc[
        correlations["target"].eq("price_2025")
    ].copy()
    strongest = strongest.dropna(subset=["spearman"])
    strongest["abs_spearman"] = strongest["spearman"].abs()
    lines.append("price_2025와 절대 Spearman 상관이 큰 수치 변수 상위 10개:")
    for _, row in strongest.nlargest(10, "abs_spearman").iterrows():
        lines.append(
            f"- {row['feature']}: Pearson={row['pearson']:.4f}, "
            f"Spearman={row['spearman']:.4f}, n={int(row['pair_count']):,}"
        )
    lines.append(
        "낮은 선형·단조 상관만으로 후보를 제외하지 않습니다. "
        "태그·장르·개발사 효과, 임계값, 상호작용은 비선형 모델에서 유용할 수 "
        "있으므로 학습 분할 내부 교차검증으로 확인해야 합니다."
    )

    lines.extend(["", "확장 후보의 품질 해석과 한계"])
    lines.extend(
        [
            "- tags: 사전의 태그 수·투표 합계·최댓값과 log1p 후보를 만들었습니다. "
            "투표 수는 게임 인기도와 얽힐 수 있고 분포가 치우칠 수 있습니다.",
            "- developers/publishers: 우선 목록 개수와 범주형 ID 후보입니다. "
            "개발사별 평균 가격 같은 target encoding은 각 CV fold의 학습 자료에서만 "
            "계산하고, 학습 행 자체의 target 누출을 막도록 cross-fitting과 smoothing을 적용해야 합니다.",
            "- estimated_owners: 범위의 하한·상한·중간값을 만들었습니다. "
            "원본이 구간 추정치이므로 정밀 판매량으로 해석하지 않아야 합니다.",
            "- positive/negative: 각각의 수와 전체 합계·긍정/부정 비율을 만들었습니다. "
            "num_reviews_total 및 pct_pos_total과 중복 정보가 있어 동시 투입 시 "
            "중복·공선성을 점검해야 합니다.",
            "- peak_ccu, recommendations, 소유자 수, 태그 투표 수, 플레이타임은 "
            "긴 꼬리가 예상되어 log1p 후보도 함께 만들었습니다.",
            "- metacritic_score/user_score: 결측률, 값의 척도, 0의 의미를 확인하고 "
            "결측 indicator와 함께 검증할 후보입니다.",
            "- 출시 후 경과 기간은 2024-05-31을 기준으로 계산했습니다. "
            "출시 예정 게임은 음수이며, 날짜 결측은 결측으로 유지했습니다.",
        ]
    )
    lines.append(
        "원본 열의 dtype·결측률·0 비율(숫자로 변환되는 값 기준)·고유값 수와 "
        "파생 변수 통계는 expanded_feature_summary.csv에서 확인할 수 있습니다."
    )

    lines.extend(["", "향후 모델 실험 권장 입력 변수"])
    lines.extend(
        [
            "1. 기존 검증된 가격·리뷰·플랫폼·출시일·장르·카테고리 변수를 기준선으로 유지합니다.",
            "2. positive, negative, review_count_from_positive_negative, "
            "positive_review_ratio, negative_review_ratio를 추가 후보로 비교합니다. "
            "기존 리뷰 수/비율과의 중복은 fold별 검증으로 판단합니다.",
            "3. tag_count, tag_support_total/top_support, genre_count, "
            "supported_language_count, full_audio_language_count, developer_count, "
            "publisher_count를 우선적인 저위험 파생 후보로 시험합니다.",
            "4. estimated_owners_min/max/midpoint, peak_ccu, recommendations, "
            "Metacritic 및 플레이타임 원값과 log1p 변환을 대조합니다. "
            "0의 의미가 확인되지 않은 변수는 0 indicator/결측 indicator도 후보로 둡니다.",
            "5. 개발사·배급사 ID와 태그/장르 범주 인코딩은 각 CV fold 안에서 fit합니다. "
            "Target encoding은 fold 외부 target을 사용하지 않도록 cross-fit합니다.",
            "6. 상관 분석은 탐색용일 뿐 성능 향상을 입증하지 않습니다. "
            "이번 단계에서는 새 모델을 학습하지 않았고 시험 점수를 측정하지 않았습니다.",
        ]
    )

    lines.extend(
        [
            "",
            "생성 파일",
            str(TEXT_RESULT_PATH),
            str(SUMMARY_PATH),
            str(CORRELATION_PATH),
        ]
    )
    return "\n".join(lines)


def main():
    """분석 결과 CSV 두 개와 한국어 결과 보고서를 저장합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    training_rows, data_summary = load_training_rows()
    features, parse_failures = engineer_features(training_rows)
    feature_summary = build_feature_summary(
        training_rows,
        features,
        parse_failures,
    )
    correlations = calculate_correlations(features)
    cv_results = persistence_cross_validation(training_rows)
    change_groups = describe_price_changes(features)
    playtime_summary = summarize_playtime(training_rows)
    structured_examples = summarize_structured_examples(
        training_rows,
        parse_failures,
    )

    parse_failure_text = ", ".join(
        f"{column}={count:,}" for column, count in sorted(parse_failures.items())
    ) or "없음"
    report = build_report(
        training_rows,
        data_summary,
        correlations,
        cv_results,
        change_groups,
        playtime_summary,
        structured_examples,
        parse_failure_text,
    )
    feature_summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    correlations.to_csv(CORRELATION_PATH, index=False, encoding="utf-8-sig")
    TEXT_RESULT_PATH.write_text(report, encoding="utf-8")

    print(
        f"확장 데이터 분석 완료: 학습 데이터 {len(training_rows):,}행, "
        f"상관 분석 변수 {correlations['feature'].nunique():,}개"
    )
    print(f"결과 보고서: {TEXT_RESULT_PATH}")
    print(f"특성 요약 CSV: {SUMMARY_PATH}")
    print(f"상관 분석 CSV: {CORRELATION_PATH}")


if __name__ == "__main__":
    main()
