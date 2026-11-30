from pathlib import Path
import sys

import pandas as pd


# Windows 터미널에서도 한국어 분석 결과가 올바르게 보이도록 UTF-8로 출력합니다.
sys.stdout.reconfigure(encoding="utf-8")

# 프로젝트 폴더와 입력·출력 파일의 위치를 정합니다.
project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "dataset" / "games_march2025_cleaned.csv"
filtered_csv_path = project_folder / "dataset" / "filtered_games.csv"
result_path = project_folder / "preprocessing_result.txt"

# 필터링과 분석에 사용할 열이 실제 CSV에 있는지 먼저 확인합니다.
required_columns = [
    "appid",
    "name",
    "price",
    "average_playtime_forever",
    "genres",
    "categories",
    "tags",
    "supported_languages",
    "release_date",
    "metacritic_score",
    "pct_pos_total",
    "num_reviews_total",
]

# pandas로 CSV 파일을 불러옵니다. 원본 파일은 읽기만 하고 수정하지 않습니다.
games = pd.read_csv(csv_path, low_memory=False)
missing_columns = [
    column for column in required_columns if column not in games.columns
]
if missing_columns:
    raise KeyError(f"CSV 파일에 필요한 열이 없습니다: {missing_columns}")

# 이후 터미널과 결과 파일에 함께 기록할 내용을 모읍니다.
report_lines = []
report_lines.append("PlayWorth 데이터 전처리 및 점검 결과")
report_lines.append("=" * 45)
report_lines.append(f"불러온 데이터 크기: {games.shape[0]:,}행, {games.shape[1]:,}열")

# appid가 중복된 행과 중복 appid의 개수를 확인합니다.
# 중복 여부만 확인하며, 이 단계에서는 중복 데이터를 삭제하지 않습니다.
duplicate_rows = int(games["appid"].duplicated().sum())
duplicate_appids = int(
    games.loc[games["appid"].duplicated(keep=False), "appid"].nunique()
)
report_lines.append("\n1. appid 중복 확인")
report_lines.append(f"중복된 appid 종류 수: {duplicate_appids:,}")
report_lines.append(f"중복 appid로 인해 추가로 중복된 행 수: {duplicate_rows:,}")
report_lines.append("중복 데이터는 확인만 했으며 삭제하지 않았습니다.")

# 플레이타임이 0 이하인 게임을 제외하고, 제외·잔여 개수를 기록합니다.
report_lines.append("\n2. 플레이타임 기준 필터링")
before_filter = len(games)
playtime_mask = games["average_playtime_forever"] > 0
filtered_games = games.loc[playtime_mask].copy()
excluded_count = before_filter - len(filtered_games)
report_lines.append(
    f"제외한 게임 수 (플레이타임 0 이하 또는 결측): {excluded_count:,}"
)
report_lines.append(f"남은 게임 수: {len(filtered_games):,}")
del games, playtime_mask

# 가격이 0 이하인 게임을 제외하고, 두 번째 필터링 결과를 기록합니다.
report_lines.append("\n3. 가격 기준 필터링")
before_filter = len(filtered_games)
price_mask = filtered_games["price"] > 0
filtered_games = filtered_games.loc[price_mask].copy()
excluded_count = before_filter - len(filtered_games)
report_lines.append(f"제외한 게임 수 (가격 0 이하 또는 결측): {excluded_count:,}")
report_lines.append(f"남은 게임 수: {len(filtered_games):,}")
del price_mask

# 원본 플레이타임 값은 분 단위라고 가정하고, 시간을 나타내는 새 열을 만듭니다.
# 원본 average_playtime_forever 열은 그대로 유지합니다.
filtered_games["playtime_hours"] = (
    filtered_games["average_playtime_forever"] / 60
)
report_lines.append("\n4. 플레이타임 시간 단위 열 생성")
report_lines.append(
    "단위 가정: average_playtime_forever 값은 분 단위이며, 60으로 나누어 "
    "playtime_hours 열을 만들었습니다."
)
report_lines.append("원본 average_playtime_forever 열은 유지했습니다.")

# 필터링된 데이터에서 플레이타임 요약 통계와 지정한 분위수를 계산합니다.
playtime_hours = filtered_games["playtime_hours"]
report_lines.append("\n5. 플레이타임 기초 통계량 (시간)")
report_lines.append(f"평균: {playtime_hours.mean():,.4f}")
report_lines.append(f"중앙값: {playtime_hours.median():,.4f}")
report_lines.append(f"최솟값: {playtime_hours.min():,.4f}")
report_lines.append(f"최댓값: {playtime_hours.max():,.4f}")
report_lines.append("분위수:")
quantile_levels = [0.01, 0.25, 0.75, 0.90, 0.95, 0.99, 0.999]
playtime_quantiles = playtime_hours.quantile(quantile_levels)
for quantile_level, value in playtime_quantiles.items():
    report_lines.append(f"  {quantile_level * 100:g}%: {value:,.4f}")

# 시간이 가장 긴 게임 10개의 이름, appid, 가격, 플레이타임을 출력합니다.
report_lines.append("\n6. 플레이타임이 가장 긴 게임 10개")
top_games = filtered_games.nlargest(10, "playtime_hours")[
    ["name", "appid", "price", "playtime_hours"]
]
report_lines.append(top_games.to_string(index=False))

# 범주형·날짜 관련 열의 pandas 자료형과 대표값 5개를 확인합니다.
# 리스트나 딕셔너리처럼 보이는 값도 문자열 그대로 두며 변환하지 않습니다.
report_lines.append("\n7. 주요 열의 실제 자료형과 대표값")
sample_columns = [
    "genres",
    "categories",
    "tags",
    "supported_languages",
    "release_date",
]
for column in sample_columns:
    report_lines.append(f"\n{column} (pandas 자료형: {filtered_games[column].dtype})")
    sample_values = (
        filtered_games[column].dropna().drop_duplicates().head(5).tolist()
    )
    if sample_values:
        for sample_number, value in enumerate(sample_values, start=1):
            report_lines.append(f"  {sample_number}. {value!r}")
    else:
        report_lines.append("  표시할 결측값이 아닌 대표값이 없습니다.")
report_lines.append(
    "참고: 대괄호나 중괄호로 보이는 내용도 원본에서 읽은 문자열이며, "
    "Python 리스트나 딕셔너리로 변환하지 않았습니다."
)

# 필터링 후 데이터에서 세 열의 결측값과 0 이하 값의 개수를 확인합니다.
report_lines.append("\n8. 주요 점수·리뷰 열의 결측값 및 0 이하 값")
quality_columns = ["metacritic_score", "pct_pos_total", "num_reviews_total"]
report_lines.append("아래 개수는 두 필터를 적용한 데이터 기준입니다.")
for column in quality_columns:
    missing_count = int(filtered_games[column].isna().sum())
    nonpositive_count = int((filtered_games[column] <= 0).sum())
    report_lines.append(
        f"{column}: 결측값 {missing_count:,}개, 0 또는 음수 {nonpositive_count:,}개"
    )

# 필터링된 데이터는 새 CSV로 저장하고, 원본 CSV는 덮어쓰지 않습니다.
filtered_games.to_csv(filtered_csv_path, index=False, encoding="utf-8")
report_lines.append("\n9. 저장 파일")
report_lines.append(f"필터링된 데이터: {filtered_csv_path}")
report_lines.append(f"필터링된 행 수: {len(filtered_games):,}")

# 동일한 분석 결과를 UTF-8 텍스트 파일에 저장하고 터미널에도 출력합니다.
report = "\n".join(report_lines)
result_path.write_text(report, encoding="utf-8")
print(report)
print(f"\n분석 결과를 저장했습니다: {result_path}")
