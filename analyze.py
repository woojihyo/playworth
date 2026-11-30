from pathlib import Path

import pandas as pd


# 이 파일이 있는 프로젝트 폴더를 기준으로 데이터와 결과 파일의 위치를 정합니다.
project_folder = Path(__file__).resolve().parent
csv_path = project_folder / "dataset" / "games_march2025_cleaned.csv"
result_path = project_folder / "analysis_result.txt"

# CSV 파일의 모든 행과 열을 pandas 데이터프레임으로 불러옵니다.
# low_memory=False를 사용해 열별 자료형을 전체 데이터 기준으로 일관되게 확인합니다.
games = pd.read_csv(csv_path, low_memory=False)
total_rows, total_columns = games.shape

# 이후 터미널과 텍스트 파일에 똑같이 출력할 분석 결과를 만듭니다.
report_lines = []
report_lines.append("PlayWorth 데이터 기초 분석 결과")
report_lines.append("=" * 40)

# 1. 데이터의 행과 열 개수를 출력합니다.
report_lines.append("\n1. 전체 데이터 크기")
report_lines.append(f"행 개수: {total_rows:,}")
report_lines.append(f"열 개수: {total_columns:,}")

# 2. 실제 CSV에서 읽은 모든 열 이름과 자료형을 출력합니다.
report_lines.append("\n2. 열 이름과 자료형")
column_types = pd.DataFrame(
    {
        "열 이름": games.columns,
        "자료형": [str(data_type) for data_type in games.dtypes],
    }
)
report_lines.append(column_types.to_string(index=False))

# 3. 각 열의 결측값 개수와 전체 행 중 비율을 계산합니다.
report_lines.append("\n3. 열별 결측값 개수와 비율")
missing_counts = games.isna().sum()
missing_rates = missing_counts / total_rows * 100 if total_rows else missing_counts
missing_summary = pd.DataFrame(
    {
        "결측값 개수": missing_counts,
        "결측값 비율(%)": missing_rates,
    }
)
report_lines.append(missing_summary.to_string())

# 4. 모든 열의 값이 같은 중복 행의 개수를 계산합니다.
duplicate_count = games.duplicated().sum()
report_lines.append("\n4. 중복 데이터")
report_lines.append(f"중복 행 개수: {duplicate_count:,}")

# 실제 열 이름 중 'playtime'이 들어간 열을 찾아 플레이타임 열로 분석합니다.
playtime_columns = [
    column for column in games.columns if "playtime" in column.lower()
]
report_lines.append("\n5. 플레이타임 관련 열과 기초 통계량")
if playtime_columns:
    report_lines.append(f"플레이타임 관련 열: {', '.join(playtime_columns)}")
    report_lines.append(games[playtime_columns].describe().to_string())

    # 플레이타임 열마다 값이 0인 행의 개수와 전체 데이터 대비 비율을 계산합니다.
    report_lines.append("\n6. 플레이타임이 0인 데이터 (열별, 전체 행 기준)")
    for column in playtime_columns:
        zero_count = games[column].eq(0).sum()
        zero_rate = zero_count / total_rows * 100 if total_rows else 0
        report_lines.append(
            f"{column}: {zero_count:,}개 ({zero_rate:.2f}%)"
        )
else:
    report_lines.append("이름에 'playtime'이 포함된 열을 찾지 못했습니다.")
    report_lines.append("\n6. 플레이타임이 0인 데이터")
    report_lines.append("플레이타임 관련 열이 없어 개수와 비율을 계산할 수 없습니다.")

# 실제 열 이름이 정확히 'price'인 열이 있을 때만 가격 분석을 진행합니다.
price_column = next(
    (column for column in games.columns if column.lower() == "price"),
    None,
)
report_lines.append("\n7. 가격 관련 기초 통계량")
if price_column is not None:
    report_lines.append(f"가격 열: {price_column}")
    report_lines.append(games[price_column].describe().to_string())

    # 가격이 0인 행을 무료 게임으로 세고, 전체 행을 기준으로 비율을 계산합니다.
    free_game_count = games[price_column].eq(0).sum()
    free_game_rate = free_game_count / total_rows * 100 if total_rows else 0
    report_lines.append("\n8. 무료 게임")
    report_lines.append(
        f"무료 게임 개수: {free_game_count:,}개 ({free_game_rate:.2f}%)"
    )
else:
    report_lines.append("이름이 'price'인 열을 찾지 못해 가격 분석을 건너뜁니다.")
    report_lines.append("\n8. 무료 게임")
    report_lines.append("가격 열이 없어 무료 게임 개수와 비율을 계산할 수 없습니다.")

# 분석 결과를 UTF-8 텍스트 파일로 저장하고, 같은 내용을 터미널에도 출력합니다.
report = "\n".join(report_lines)
result_path.write_text(report, encoding="utf-8")
print(report)
print(f"\n분석 결과를 저장했습니다: {result_path}")
