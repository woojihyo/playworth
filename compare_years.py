import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Windows 터미널에서 한국어 결과가 올바르게 보이도록 UTF-8로 출력합니다.
sys.stdout.reconfigure(encoding="utf-8")

# 두 원본 파일과 분석 결과 파일의 위치를 정합니다.
project_folder = Path(__file__).resolve().parent
may_path = project_folder / "dataset" / "games_may2024_cleaned.csv"
march_path = project_folder / "dataset" / "games_march2025_cleaned.csv"
result_path = project_folder / "year_comparison_result.txt"
target_name = "average_playtime_forever"


def find_column(columns, expected_name):
    """열 이름의 대소문자만 다른 경우에도 실제 열을 찾아줍니다."""
    return next(
        (column for column in columns if column.casefold() == expected_name.casefold()),
        None,
    )


def normalize_appid(values):
    """정수형 또는 숫자 문자열 appid를 같은 형식으로 비교합니다."""
    numeric_values = pd.to_numeric(values, errors="coerce")
    non_missing_numeric = numeric_values.dropna()
    all_values_are_numeric = (
        values.isna() | numeric_values.notna()
    ).all()
    all_numeric_values_are_integers = (
        non_missing_numeric.mod(1).eq(0).all()
    )

    if all_values_are_numeric and all_numeric_values_are_integers:
        return numeric_values.astype("Int64").astype("string")
    return values.astype("string").str.strip()


def describe_appid(data, id_column):
    """appid의 자료형, 결측값 및 중복 상태를 계산합니다."""
    if id_column is None:
        return None, {
            "dtype": "열 없음",
            "missing": None,
            "duplicate_rows": None,
            "duplicate_ids": None,
        }

    original_ids = data[id_column]
    normalized_ids = normalize_appid(original_ids)
    valid_ids = normalized_ids.dropna()
    duplicate_rows = int(valid_ids.duplicated().sum())
    duplicate_ids = int(
        valid_ids[valid_ids.duplicated(keep=False)].nunique()
    )
    return normalized_ids, {
        "dtype": str(original_ids.dtype),
        "missing": int(original_ids.isna().sum()),
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
    }


def get_representative_columns(common_columns):
    """실제 공통 열 중 비교할 입력 변수의 이름을 골라냅니다."""
    common_examples = {
        "price",
        "genres",
        "categories",
        "tags",
        "supported_languages",
        "release_date",
        "required_age",
        "dlc_count",
        "achievements",
        "windows",
        "mac",
        "linux",
        "recommendations",
        "positive",
        "negative",
        "user_score",
        "metacritic_score",
    }
    selected = []
    for column in common_columns:
        lowered = column.casefold()
        is_review_metric = (
            "review" in lowered
            and any(token in lowered for token in ("num", "pct", "count", "rate"))
        )
        if lowered in common_examples or is_review_metric:
            selected.append(column)
    return selected


def append_representative_values(lines, column, may_data, march_data):
    """두 파일에서 열 자료형과 결측이 아닌 대표값을 각각 출력할 줄을 추가합니다."""
    lines.append(f"\n{column}")
    for label, data in [
        ("2024년 5월", may_data),
        ("2025년 3월", march_data),
    ]:
        if column not in data.columns:
            lines.append(f"  {label}: 해당 열이 없습니다.")
            continue
        examples = data[column].dropna().drop_duplicates().head(5).tolist()
        lines.append(f"  {label} 자료형: {data[column].dtype}")
        if examples:
            for index, value in enumerate(examples, start=1):
                lines.append(f"    {index}. {value!r}")
        else:
            lines.append("    결측이 아닌 대표값이 없습니다.")


# 먼저 헤더만 읽어 전체 열 이름을 확인하고, 필요한 열만 실제 데이터로 읽습니다.
may_columns = pd.read_csv(may_path, nrows=0).columns.tolist()
march_columns = pd.read_csv(march_path, nrows=0).columns.tolist()
may_id_column = find_column(may_columns, "appid")
march_id_column = find_column(march_columns, "appid")
may_target_column = find_column(may_columns, target_name)
march_target_column = find_column(march_columns, target_name)
may_price_column = find_column(may_columns, "price")
march_price_column = find_column(march_columns, "price")
may_name_column = find_column(may_columns, "name")
march_name_column = find_column(march_columns, "name")

# 공통 입력 열과 비교 열을 골라 불필요하게 큰 설명문 열은 메모리에 올리지 않습니다.
common_columns = sorted(set(may_columns) & set(march_columns))
representative_columns = get_representative_columns(common_columns)
may_read_candidates = set(representative_columns)
march_read_candidates = set(representative_columns)
for column in [
    may_id_column,
    may_target_column,
    may_price_column,
    may_name_column,
]:
    if column is not None:
        may_read_candidates.add(column)
for column in [
    march_id_column,
    march_target_column,
    march_price_column,
    march_name_column,
]:
    if column is not None:
        march_read_candidates.add(column)

may_read_columns = [column for column in may_columns if column in may_read_candidates]
march_read_columns = [
    column for column in march_columns if column in march_read_candidates
]
if not may_read_columns and may_columns:
    may_read_columns = [may_columns[0]]
if not march_read_columns and march_columns:
    march_read_columns = [march_columns[0]]

may_data = pd.read_csv(may_path, usecols=may_read_columns, low_memory=False)
march_data = pd.read_csv(march_path, usecols=march_read_columns, low_memory=False)

# appid 이름의 대소문자 차이를 포함해 자료형, 결측값, 중복 및 공통 게임 수를 확인합니다.
may_ids, may_id_summary = describe_appid(may_data, may_id_column)
march_ids, march_id_summary = describe_appid(march_data, march_id_column)
if may_ids is not None and march_ids is not None:
    common_appids = set(may_ids.dropna()) & set(march_ids.dropna())
else:
    common_appids = set()

# 결과를 터미널과 텍스트 파일에 함께 기록할 수 있도록 문자열 목록을 준비합니다.
report_lines = [
    "PlayWorth 2024년 5월·2025년 3월 데이터 비교 결과",
    "=" * 58,
    "",
    "1. 데이터 크기",
    f"2024년 5월: {len(may_data):,}행, {len(may_columns):,}열",
    f"2025년 3월: {len(march_data):,}행, {len(march_columns):,}열",
    "",
    "2. 전체 열 이름과 공통·서로 다른 열",
    f"2024년 5월 열 ({len(may_columns)}개): {', '.join(may_columns)}",
    f"2025년 3월 열 ({len(march_columns)}개): {', '.join(march_columns)}",
    f"이름이 정확히 같은 공통 열 ({len(common_columns)}개): "
    f"{', '.join(common_columns) if common_columns else '없음'}",
]
may_only_columns = sorted(set(may_columns) - set(march_columns))
march_only_columns = sorted(set(march_columns) - set(may_columns))
report_lines.append(
    f"2024년 5월에만 있는 열: "
    f"{', '.join(may_only_columns) if may_only_columns else '없음'}"
)
report_lines.append(
    f"2025년 3월에만 있는 열: "
    f"{', '.join(march_only_columns) if march_only_columns else '없음'}"
)
if may_id_column and march_id_column and may_id_column != march_id_column:
    report_lines.append(
        f"참고: 식별자 열 이름은 {may_id_column!r}과 "
        f"{march_id_column!r}로 다르지만, 대소문자를 무시해 appid로 대응했습니다."
    )

report_lines.extend(
    [
        "",
        "3. appid 자료형·결측값·중복 여부",
        (
            f"2024년 5월 ({may_id_column or 'appid 열 없음'}): "
            f"자료형 {may_id_summary['dtype']}, "
            f"결측 {may_id_summary['missing']:,}개, "
            f"중복 appid 종류 {may_id_summary['duplicate_ids']:,}개, "
            f"중복 행 {may_id_summary['duplicate_rows']:,}개"
            if may_id_column
            else "2024년 5월: appid 열이 없어 확인할 수 없습니다."
        ),
        (
            f"2025년 3월 ({march_id_column or 'appid 열 없음'}): "
            f"자료형 {march_id_summary['dtype']}, "
            f"결측 {march_id_summary['missing']:,}개, "
            f"중복 appid 종류 {march_id_summary['duplicate_ids']:,}개, "
            f"중복 행 {march_id_summary['duplicate_rows']:,}개"
            if march_id_column
            else "2025년 3월: appid 열이 없어 확인할 수 없습니다."
        ),
        "중복 appid는 임의로 제거하지 않았습니다.",
        "",
        "4. 두 데이터셋에 공통으로 존재하는 게임 수",
        f"공통 appid 수 (고유 appid 기준): {len(common_appids):,}",
    ]
)

# ID가 양쪽에서 유일할 때만 한 게임을 한 행으로 안전하게 짝지어 비교합니다.
has_duplicate_ids = (
    may_id_summary["duplicate_rows"] not in (None, 0)
    or march_id_summary["duplicate_rows"] not in (None, 0)
)
can_compare_playtime = (
    may_id_column is not None
    and march_id_column is not None
    and may_target_column is not None
    and march_target_column is not None
    and not has_duplicate_ids
)

paired_games = None
if can_compare_playtime:
    may_pair_data = pd.DataFrame(
        {
            "appid_key": may_ids,
            "playtime_may2024": may_data[may_target_column],
        }
    )
    march_pair_data = pd.DataFrame(
        {
            "appid_key": march_ids,
            "playtime_march2025": march_data[march_target_column],
        }
    )
    if may_price_column is not None:
        may_pair_data["price_may2024"] = may_data[may_price_column]
    if march_price_column is not None:
        march_pair_data["price_march2025"] = march_data[march_price_column]
    if may_name_column is not None:
        may_pair_data["name_may2024"] = may_data[may_name_column]
    if march_name_column is not None:
        march_pair_data["name_march2025"] = march_data[march_name_column]

    paired_games = may_pair_data.merge(
        march_pair_data,
        on="appid_key",
        how="inner",
        validate="one_to_one",
    )

if not can_compare_playtime:
    report_lines.extend(
        [
            "",
            "플레이타임 짝지은 비교는 진행하지 않았습니다.",
            (
                "중복 appid가 있어 게임별 일대일 대응이 모호합니다. "
                "중복 행은 제거하지 않았습니다."
                if has_duplicate_ids
                else "양쪽에 appid 또는 average_playtime_forever 열이 모두 있어야 합니다."
            ),
        ]
    )
else:
    may_playtime = pd.to_numeric(
        paired_games["playtime_may2024"], errors="coerce"
    )
    march_playtime = pd.to_numeric(
        paired_games["playtime_march2025"], errors="coerce"
    )
    both_playtimes_positive = may_playtime.gt(0) & march_playtime.gt(0)
    positive_playtime_count = int(both_playtimes_positive.sum())

    report_lines.extend(
        [
            "",
            "5. 양쪽 average_playtime_forever 열 및 공통 게임 플레이타임",
            f"2024년 5월 열 이름: {may_target_column}",
            f"2025년 3월 열 이름: {march_target_column}",
            f"두 시점 플레이타임이 모두 0보다 큰 공통 게임: {positive_playtime_count:,}개",
        ]
    )

    both_prices_available = (
        may_price_column is not None and march_price_column is not None
    )
    if both_prices_available:
        may_price = pd.to_numeric(
            paired_games["price_may2024"], errors="coerce"
        )
        march_price = pd.to_numeric(
            paired_games["price_march2025"], errors="coerce"
        )
        both_prices_positive = may_price.gt(0) & march_price.gt(0)
        eligible_mask = both_playtimes_positive & both_prices_positive
        report_lines.extend(
            [
                "",
                "6. 양쪽 가격이 모두 0보다 큰 조건을 추가한 결과",
                f"양쪽 플레이타임과 양쪽 가격이 모두 0보다 큰 공통 게임: "
                f"{int(eligible_mask.sum()):,}개",
            ]
        )
    else:
        eligible_mask = both_playtimes_positive
        report_lines.extend(
            [
                "",
                "6. 양쪽 가격이 모두 0보다 큰 조건",
                "두 파일에 공통 가격 열이 없어 가격 조건을 적용할 수 없습니다.",
                f"가격 조건을 적용하지 않은 양쪽 양수 플레이타임 게임: "
                f"{positive_playtime_count:,}개",
            ]
        )

    comparison = pd.DataFrame(
        {
            "appid": paired_games.loc[eligible_mask, "appid_key"],
            "playtime_may2024": may_playtime.loc[eligible_mask],
            "playtime_march2025": march_playtime.loc[eligible_mask],
        }
    )
    if "name_may2024" in paired_games:
        comparison["name_may2024"] = paired_games.loc[
            eligible_mask, "name_may2024"
        ].values
    elif "name_march2025" in paired_games:
        comparison["name_march2025"] = paired_games.loc[
            eligible_mask, "name_march2025"
        ].values

    report_lines.extend(
        [
            "",
            "7. 조건 충족 게임의 플레이타임 기초 통계량",
            "단위는 CSV의 원본 값이며, 두 파일에서 동일한 단위인지는 확인되지 않았습니다.",
        ]
    )
    if not comparison.empty:
        may_stats = comparison["playtime_may2024"].describe()
        march_stats = comparison["playtime_march2025"].describe()
        stats_table = pd.DataFrame(
            {
                "2024년 5월": may_stats,
                "2025년 3월": march_stats,
            }
        )
        report_lines.append(stats_table.to_string(float_format=lambda value: f"{value:,.4f}"))
    else:
        report_lines.append("조건을 충족하는 게임이 없어 통계량을 계산할 수 없습니다.")

    report_lines.extend(
        [
            "",
            "8. 두 시점 플레이타임 상관계수",
        ]
    )
    if len(comparison) >= 2:
        raw_pearson = comparison["playtime_may2024"].corr(
            comparison["playtime_march2025"], method="pearson"
        )
        raw_spearman = comparison["playtime_may2024"].corr(
            comparison["playtime_march2025"], method="spearman"
        )
        log_may = np.log1p(comparison["playtime_may2024"])
        log_march = np.log1p(comparison["playtime_march2025"])
        log_pearson = log_may.corr(log_march, method="pearson")
        log_spearman = log_may.corr(log_march, method="spearman")
        report_lines.extend(
            [
                f"원본 값 - Pearson: {raw_pearson:.6f}",
                f"원본 값 - Spearman: {raw_spearman:.6f}",
                f"log1p 값 - Pearson: {log_pearson:.6f}",
                f"log1p 값 - Spearman: {log_spearman:.6f}",
            ]
        )
    else:
        report_lines.append("조건을 충족하는 게임이 2개 미만이라 계산할 수 없습니다.")

    comparison["change"] = (
        comparison["playtime_march2025"] - comparison["playtime_may2024"]
    )
    report_lines.extend(
        [
            "",
            "9. 플레이타임 변화량 (2025년 3월 - 2024년 5월, CSV 원본 단위)",
        ]
    )
    if not comparison.empty:
        change = comparison["change"]
        report_lines.append(f"평균: {change.mean():,.4f}")
        report_lines.append(f"중앙값: {change.median():,.4f}")
        report_lines.append(f"최솟값: {change.min():,.4f}")
        report_lines.append(f"최댓값: {change.max():,.4f}")
        report_lines.append("분위수:")
        for quantile in [0.01, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]:
            value = change.quantile(quantile)
            report_lines.append(f"  {quantile * 100:g}%: {value:,.4f}")

        # 변화 방향별 비율은 가격·플레이타임 조건을 충족한 게임 수를 분모로 합니다.
        eligible_count = len(comparison)
        decreased_count = int(change.lt(0).sum())
        increased_count = int(change.gt(0).sum())
        unchanged_count = int(change.eq(0).sum())
        report_lines.extend(
            [
                "",
                "10. 플레이타임 변화 방향별 게임 수와 비율",
                f"감소: {decreased_count:,}개 ({decreased_count / eligible_count * 100:.2f}%)",
                f"증가: {increased_count:,}개 ({increased_count / eligible_count * 100:.2f}%)",
                f"동일: {unchanged_count:,}개 ({unchanged_count / eligible_count * 100:.2f}%)",
                f"비율 분모: 조건 충족 게임 {eligible_count:,}개",
            ]
        )

        # 절댓값 기준으로 차이가 큰 게임을 골라 증가·감소 방향도 함께 표시합니다.
        comparison["absolute_change"] = comparison["change"].abs()
        report_lines.extend(
            [
                "",
                "11. 두 시점 플레이타임 차이가 가장 큰 게임 10개 "
                "(절댓값 기준, CSV 원본 단위)",
            ]
        )
        top_columns = [
            column
            for column in ["name_may2024", "name_march2025", "appid"]
            if column in comparison.columns
        ]
        top_columns.extend(
            [
                "playtime_may2024",
                "playtime_march2025",
                "change",
                "absolute_change",
            ]
        )
        report_lines.append(
            comparison.nlargest(10, "absolute_change")[top_columns].to_string(
                index=False,
                float_format=lambda value: f"{value:,.2f}",
            )
        )
    else:
        report_lines.append("조건을 충족하는 게임이 없어 변화량을 계산할 수 없습니다.")

# 실제로 양쪽에 있는 공통 입력 변수의 자료형과 대표값을 출력합니다.
report_lines.extend(
    [
        "",
        "12. 공통 입력 변수의 자료형과 대표값 (시점별 최대 5개)",
    ]
)
if representative_columns:
    for column in representative_columns:
        append_representative_values(
            report_lines,
            column,
            may_data,
            march_data,
        )
else:
    report_lines.append("요청한 유형의 공통 입력 변수가 없습니다.")

# CSV만으로 알 수 없는 수집 방식과 향후 평가 시 주의점을 분명하게 기록합니다.
report_lines.extend(
    [
        "",
        "13. 데이터 비교의 한계와 향후 평가",
        "CSV 파일만으로 두 데이터셋의 수집 방식, 집계 기간, 플레이타임·가격·리뷰 지표의 "
        "정의와 단위가 동일한지 확정할 수 없습니다.",
        "따라서 이번 결과는 대안 프로젝트의 실현 가능성을 살펴보는 탐색적 분석입니다.",
        "향후 예측 모델의 최종 성능을 평가할 때는 학습·분석에 사용하지 않은 별도의 "
        "데이터 분할을 마련해야 합니다.",
        "이번 분석에서는 머신러닝 모델을 학습하지 않았고 원본 CSV도 수정하지 않았습니다.",
    ]
)

# 동일한 결과를 UTF-8 텍스트 파일과 터미널에 출력합니다.
report = "\n".join(report_lines)
result_path.write_text(report, encoding="utf-8")
print(report)
print(f"\n결과를 저장했습니다: {result_path}")
