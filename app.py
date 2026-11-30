"""PlayWorth 한국어 터미널 프로그램의 사용자 인터페이스입니다."""

import sys
from typing import Callable

from price_service import Game, PricePrediction, PriceService, PriceServiceError
from value_service import (
    ValueAnalysis,
    ValueService,
    ValueServiceError,
    parse_playtime,
)


def _select_game(
    service: PriceService,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> Game | None:
    """검색과 결과 번호 선택을 반복합니다. 0을 입력하면 이전 메뉴로 돌아갑니다."""
    while True:
        query = input_fn("\n검색할 게임 이름 일부를 입력하세요 (0: 이전 메뉴): ").strip()
        if query == "0":
            return None
        if not query:
            output_fn("게임 이름을 입력해 주세요.")
            continue

        matches = service.search_games(query)
        if not matches:
            output_fn("검색 결과가 없습니다. 다른 게임 이름으로 다시 검색해 주세요.")
            continue

        output_fn("\n검색 결과:")
        for index, game in enumerate(matches, start=1):
            output_fn(
                f"{index}. {game.name} - 기준 가격: {game.base_price:.2f}"
            )

        while True:
            selection = input_fn("선택할 게임 번호를 입력하세요 (0: 다시 검색): ").strip()
            if selection == "0":
                break
            try:
                selected_index = int(selection)
            except ValueError:
                output_fn("목록에 표시된 번호를 입력해 주세요.")
                continue
            if 1 <= selected_index <= len(matches):
                return matches[selected_index - 1]
            output_fn("유효한 게임 번호가 아닙니다. 다시 입력해 주세요.")


def _print_prediction(
    prediction: PricePrediction,
    output_fn: Callable[[str], None],
) -> None:
    """예측 요약과 사용상 주의사항을 한국어로 출력합니다."""
    if prediction.price_change > 0:
        direction = "상승"
    elif prediction.price_change < 0:
        direction = "하락"
    else:
        direction = "변동 없음"

    output_fn("\n[게임 미래 가격 예측 결과]")
    output_fn(f"게임 이름: {prediction.game_name}")
    output_fn(f"기준 가격 (2024년 5월): {prediction.base_price:.2f}")
    output_fn(
        f"AI 예측 가격 ({prediction.target_period}): "
        f"{prediction.predicted_price:.2f}"
    )
    output_fn(f"예상 가격 변화 금액: {prediction.price_change:+.2f}")
    output_fn(f"예상 가격 변화율: {prediction.price_change_percent:+.2f}%")
    output_fn(f"예상 가격 변화 방향: {direction}")
    output_fn(f"가격 단위: {prediction.target_unit}")
    output_fn(f"최종 시험 R²: {prediction.test_r2}")
    output_fn(
        "안내: 이 결과는 2024년 5월 정보를 바탕으로 한 2025년 3월 "
        "데이터 스냅샷 예측입니다. 실제 할인 시점이나 실시간 Steam 가격을 "
        "예측하는 기능은 아닙니다."
    )


def _read_playtime(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> float | None:
    """유효한 플레이타임을 받을 때까지 다시 묻고, q면 분석 메뉴로 돌아갑니다."""
    while True:
        value = input_fn(
            "예상 플레이타임을 시간 단위로 입력하세요 (q: 취소): "
        ).strip()
        if value.casefold() == "q":
            return None
        try:
            return parse_playtime(value)
        except ValueServiceError as error:
            output_fn(str(error))


def _print_value_results(
    analyses: list[ValueAnalysis],
    output_fn: Callable[[str], None],
) -> None:
    """가성비 분석을 예측 가격 기준 시간당 비용 순서로 출력합니다."""
    sorted_analyses = ValueService.sort_by_predicted_hourly_cost(analyses)
    if not sorted_analyses:
        output_fn("등록한 게임이 없습니다. 먼저 게임을 추가해 주세요.")
        return

    output_fn("\n[게임 가성비 비교 결과]")
    output_fn("AI 예측 가격 기준 시간당 비용이 낮은 순서입니다.")
    for index, analysis in enumerate(sorted_analyses, start=1):
        prediction = analysis.prediction
        output_fn(f"\n{index}. {prediction.game_name}")
        output_fn(f"예상 플레이타임: {analysis.estimated_hours:g}시간")
        output_fn(f"기준 가격: {prediction.base_price:.2f}")
        output_fn(f"AI 예측 가격: {prediction.predicted_price:.2f}")
        output_fn(f"기준 가격 시간당 비용: {analysis.base_hourly_cost:.3f}")
        output_fn(
            f"예측 가격 시간당 비용: {analysis.predicted_hourly_cost:.3f}"
        )
        output_fn(f"시간당 예상 절약 금액: {analysis.hourly_savings:+.3f}")
        output_fn(f"전체 예상 절약 금액: {analysis.total_savings:+.2f}")
        output_fn(f"가격 단위: {prediction.target_unit}")
        output_fn(f"최종 시험 R²: {prediction.test_r2}")

    best_value = sorted_analyses[0]
    output_fn(
        "\n가장 예측 시간당 비용이 낮은 게임: "
        f"{best_value.prediction.game_name} "
        f"({best_value.predicted_hourly_cost:.3f}/시간)"
    )
    output_fn(
        "안내: 가성비는 사용자가 입력한 예상 플레이타임을 기준으로 한 "
        "경제적 지표이며, 게임의 재미·완성도·실제 만족도를 예측하지 않습니다."
    )
    output_fn(
        "가격 예측은 2024년 5월 정보를 바탕으로 한 2025년 3월 데이터 "
        "스냅샷입니다. 실시간 가격이나 실제 할인 일정을 예측하지 않습니다."
    )


def _run_value_feature(
    service: PriceService,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> None:
    """게임을 추가하고 시간당 비용 기준으로 비교하는 메뉴입니다."""
    analyses: list[ValueAnalysis] = []
    while True:
        output_fn("\n[게임 가성비 분석 및 비교]")
        output_fn("1. 비교할 게임 추가")
        output_fn("2. 비교 결과 확인")
        output_fn("0. 메인 메뉴로 돌아가기")
        choice = input_fn("메뉴 번호를 선택하세요: ").strip()

        if choice == "0":
            return
        if choice == "1":
            game = _select_game(service, input_fn, output_fn)
            if game is None:
                continue
            estimated_hours = _read_playtime(input_fn, output_fn)
            if estimated_hours is None:
                continue
            try:
                prediction = service.predict_price(game)
                analyses.append(
                    ValueService.analyze(prediction, estimated_hours)
                )
            except (PriceServiceError, ValueServiceError) as error:
                output_fn(f"가성비 분석 오류: {error}")
                continue
            output_fn(f"{game.name} 게임을 비교 목록에 추가했습니다.")
            continue
        if choice == "2":
            _print_value_results(analyses, output_fn)
            continue
        output_fn("잘못된 메뉴 번호입니다. 0부터 2 사이의 번호를 입력해 주세요.")


def run_cli(
    service: PriceService,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> None:
    """메뉴를 실행하며 게임 가격 예측 및 가성비 비교를 제공합니다."""
    while True:
        output_fn("\n========== PlayWorth ==========")
        output_fn("1. 게임 미래 가격 예측")
        output_fn("2. 게임 가성비 분석 및 비교")
        output_fn("3. 위시리스트 기반 구매 계획")
        output_fn("0. 프로그램 종료")
        choice = input_fn("메뉴 번호를 선택하세요: ").strip()

        if choice == "0":
            output_fn("PlayWorth를 종료합니다.")
            return
        if choice == "1":
            game = _select_game(service, input_fn, output_fn)
            if game is not None:
                try:
                    prediction = service.predict_price(game)
                except PriceServiceError as error:
                    output_fn(f"가격 예측 오류: {error}")
                    continue
                _print_prediction(prediction, output_fn)
            continue
        if choice == "2":
            _run_value_feature(service, input_fn, output_fn)
            continue
        if choice == "3":
            output_fn("해당 기능은 아직 개발 중입니다.")
            continue
        output_fn("잘못된 메뉴 번호입니다. 0부터 3 사이의 번호를 입력해 주세요.")


def main() -> None:
    """저장된 모델을 한 번 불러온 뒤 CLI를 시작합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        service = PriceService()
    except PriceServiceError as error:
        print(f"PlayWorth를 시작할 수 없습니다: {error}")
        return
    run_cli(service)


if __name__ == "__main__":
    main()
