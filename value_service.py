"""사용자가 입력한 플레이타임으로 게임 가성비를 계산합니다."""

import math
from dataclasses import dataclass

from price_service import PricePrediction


class ValueServiceError(ValueError):
    """예상 플레이타임 또는 가성비 입력 오류입니다."""


@dataclass(frozen=True)
class ValueAnalysis:
    """한 게임의 시간당 비용과 예상 절약액을 담습니다."""

    prediction: PricePrediction
    estimated_hours: float
    base_hourly_cost: float
    predicted_hourly_cost: float
    hourly_savings: float
    total_savings: float


def parse_playtime(value: str) -> float:
    """문자열을 양의 유한 플레이타임으로 변환합니다."""
    try:
        hours = float(value.strip())
    except (AttributeError, ValueError) as error:
        raise ValueServiceError("숫자로 된 플레이타임을 입력해 주세요.") from error

    if not math.isfinite(hours) or hours <= 0:
        raise ValueServiceError(
            "플레이타임은 0보다 큰 유한한 숫자여야 합니다."
        )
    return hours


class ValueService:
    """가격 예측 결과와 플레이타임을 이용해 가성비를 분석합니다."""

    @staticmethod
    def analyze(
        prediction: PricePrediction,
        estimated_hours: float,
    ) -> ValueAnalysis:
        """시간당 비용과 총 절약 금액을 반올림 없이 계산합니다."""
        try:
            hours = float(estimated_hours)
        except (TypeError, ValueError) as error:
            raise ValueServiceError(
                "플레이타임은 숫자로 입력해야 합니다."
            ) from error

        if not math.isfinite(hours) or hours <= 0:
            raise ValueServiceError(
                "플레이타임은 0보다 큰 유한한 숫자여야 합니다."
            )

        base_hourly_cost = prediction.base_price / hours
        predicted_hourly_cost = prediction.predicted_price / hours
        hourly_savings = base_hourly_cost - predicted_hourly_cost
        total_savings = hourly_savings * hours
        return ValueAnalysis(
            prediction=prediction,
            estimated_hours=hours,
            base_hourly_cost=base_hourly_cost,
            predicted_hourly_cost=predicted_hourly_cost,
            hourly_savings=hourly_savings,
            total_savings=total_savings,
        )

    @staticmethod
    def sort_by_predicted_hourly_cost(
        analyses: list[ValueAnalysis],
    ) -> list[ValueAnalysis]:
        """AI 예측 기준 시간당 비용이 낮은 순서로 정렬합니다."""
        return sorted(
            analyses,
            key=lambda analysis: analysis.predicted_hourly_cost,
        )
