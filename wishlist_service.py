"""위시리스트와 예산별 구매 계획 계산을 담당합니다."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Callable

from price_service import Game, PricePrediction


ZERO = Decimal("0")


class WishlistServiceError(ValueError):
    """위시리스트 관리 또는 예산 입력 오류입니다."""


@dataclass(frozen=True)
class WishlistItem:
    """위시리스트에 저장할 게임과 가격 정보입니다."""

    appid: str
    game_name: str
    base_price: Decimal
    predicted_price: Decimal
    cv_r2: float
    holdout_r2: float
    model_name: str
    target_unit: str
    target_period: str


@dataclass(frozen=True)
class PurchasePlan:
    """한 가지 가격 기준으로 계산한 구매 추천 조합입니다."""

    price_basis: str
    selected_items: tuple[WishlistItem, ...]
    excluded_items: tuple[WishlistItem, ...]
    total_cost: Decimal
    budget: Decimal

    @property
    def game_count(self) -> int:
        return len(self.selected_items)

    @property
    def remaining_budget(self) -> Decimal:
        return self.budget - self.total_cost


@dataclass(frozen=True)
class WishlistSummary:
    """위시리스트 전체 합계와 기준별 구매 계획입니다."""

    item_count: int
    total_base_price: Decimal
    total_predicted_price: Decimal
    total_expected_savings: Decimal
    budget: Decimal
    base_plan: PurchasePlan
    predicted_plan: PurchasePlan
    all_base_affordable: bool
    all_predicted_affordable: bool
    additional_base_budget: Decimal
    additional_predicted_budget: Decimal


def parse_budget(value: str) -> Decimal:
    """문자열을 0 이상의 유한한 Decimal 예산으로 변환합니다."""
    try:
        budget = Decimal(value.strip())
    except (AttributeError, InvalidOperation, ValueError) as error:
        raise WishlistServiceError(
            "예산은 숫자로 입력해 주세요."
        ) from error

    if not budget.is_finite() or budget < ZERO:
        raise WishlistServiceError(
            "예산은 0 이상의 유한한 숫자여야 합니다."
        )
    return budget


def _to_decimal_price(value: float, description: str) -> Decimal:
    """부동소수점 가격을 10진수로 바꾸고 잘못된 값을 거릅니다."""
    try:
        price = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise WishlistServiceError(
            f"{description}을(를) 금액으로 변환할 수 없습니다."
        ) from error

    if not price.is_finite() or price < ZERO:
        raise WishlistServiceError(
            f"{description}이(가) 음수이거나 유한한 값이 아닙니다."
        )
    return price


class WishlistService:
    """게임을 중복 없이 저장하고 예산별 구매 조합을 계산합니다."""

    def __init__(self) -> None:
        self._items: list[WishlistItem] = []

    @property
    def items(self) -> tuple[WishlistItem, ...]:
        """등록한 게임을 변경 불가능한 목록으로 반환합니다."""
        return tuple(self._items)

    def contains_appid(self, appid: str) -> bool:
        """이미 같은 AppID가 등록되어 있는지 확인합니다."""
        normalized_appid = str(appid).strip().casefold()
        return any(item.appid.casefold() == normalized_appid for item in self._items)

    def add_game(self, game: Game, prediction: PricePrediction) -> bool:
        """예측된 가격을 위시리스트에 추가하고, 중복은 추가하지 않습니다."""
        appid = str(game.appid).strip()
        if not appid:
            raise WishlistServiceError(
                "게임 AppID를 확인할 수 없어 위시리스트에 추가할 수 없습니다."
            )
        if self.contains_appid(appid):
            return False

        base_price = _to_decimal_price(game.base_price, "기준 가격")
        predicted_price = _to_decimal_price(
            prediction.predicted_price,
            "AI 예측 가격",
        )
        self._items.append(
            WishlistItem(
                appid=appid,
                game_name=game.name,
                base_price=base_price,
                predicted_price=predicted_price,
                cv_r2=prediction.cv_r2,
                holdout_r2=prediction.holdout_r2,
                model_name=prediction.model_name,
                target_unit=prediction.target_unit,
                target_period=prediction.target_period,
            )
        )
        return True

    def remove_game(self, selection: int) -> WishlistItem:
        """사용자에게 보이는 1부터 시작하는 번호로 게임을 삭제합니다."""
        if selection < 1 or selection > len(self._items):
            raise WishlistServiceError("유효한 위시리스트 번호가 아닙니다.")
        return self._items.pop(selection - 1)

    def analyze_budget(self, budget: Decimal | str | int | float) -> WishlistSummary:
        """전체 가격과 기준별로 가장 많은 게임을 살 조합을 계산합니다."""
        if isinstance(budget, str):
            validated_budget = parse_budget(budget)
        else:
            try:
                validated_budget = Decimal(str(budget))
            except (InvalidOperation, ValueError) as error:
                raise WishlistServiceError(
                    "예산은 숫자로 입력해야 합니다."
                ) from error
            if not validated_budget.is_finite() or validated_budget < ZERO:
                raise WishlistServiceError(
                    "예산은 0 이상의 유한한 숫자여야 합니다."
                )

        total_base = sum(
            (item.base_price for item in self._items),
            start=ZERO,
        )
        total_predicted = sum(
            (item.predicted_price for item in self._items),
            start=ZERO,
        )
        base_plan = self._recommend(
            self._items,
            validated_budget,
            "기준 가격",
            lambda item: item.base_price,
        )
        predicted_plan = self._recommend(
            self._items,
            validated_budget,
            "AI 예측 가격",
            lambda item: item.predicted_price,
        )

        return WishlistSummary(
            item_count=len(self._items),
            total_base_price=total_base,
            total_predicted_price=total_predicted,
            total_expected_savings=total_base - total_predicted,
            budget=validated_budget,
            base_plan=base_plan,
            predicted_plan=predicted_plan,
            all_base_affordable=total_base <= validated_budget,
            all_predicted_affordable=total_predicted <= validated_budget,
            additional_base_budget=max(total_base - validated_budget, ZERO),
            additional_predicted_budget=max(
                total_predicted - validated_budget,
                ZERO,
            ),
        )

    @staticmethod
    def _recommend(
        items: list[WishlistItem],
        budget: Decimal,
        price_basis: str,
        price_getter: Callable[[WishlistItem], Decimal],
    ) -> PurchasePlan:
        """저렴한 게임부터 담아 구매 수를 최대화하고 비용을 최소화합니다."""
        # 정렬이 안정적이므로 가격이 같으면 등록 순서를 유지합니다.
        sorted_items = sorted(items, key=price_getter)
        selected_items = []
        excluded_items = []
        total_cost = ZERO

        for item in sorted_items:
            price = price_getter(item)
            if total_cost + price <= budget:
                selected_items.append(item)
                total_cost += price
            else:
                excluded_items.append(item)

        return PurchasePlan(
            price_basis=price_basis,
            selected_items=tuple(selected_items),
            excluded_items=tuple(excluded_items),
            total_cost=total_cost,
            budget=budget,
        )
