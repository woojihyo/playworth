import unittest

from price_service import Game, PricePrediction
from wishlist_service import (
    WishlistService,
    WishlistServiceError,
    parse_budget,
)


def make_game(appid, name, base_price):
    return Game(
        name=name,
        base_price=base_price,
        raw_features={},
        appid=appid,
    )


def make_prediction(name, predicted_price):
    return PricePrediction(
        game_name=name,
        base_price=0.0,
        predicted_price=predicted_price,
        cv_r2=0.8122800758303963,
        holdout_r2=0.7512331586928779,
        model_name="RandomForest + 가격 변화량 ExtraTrees (50:50 앙상블)",
        target_unit="원본 CSV의 price 단위; 통화/정의는 확인되지 않음",
        target_period="2025-03 dataset snapshot",
    )


def add_game(wishlist, appid, name, base_price, predicted_price):
    game = make_game(appid, name, base_price)
    prediction = make_prediction(name, predicted_price)
    return wishlist.add_game(game, prediction)


class WishlistServiceTests(unittest.TestCase):
    def test_multiple_games_can_be_added_and_duplicate_appid_is_rejected(self):
        wishlist = WishlistService()

        self.assertTrue(add_game(wishlist, "1001", "First", 8.0, 6.0))
        self.assertTrue(add_game(wishlist, "1002", "Second", 5.0, 4.0))
        self.assertFalse(add_game(wishlist, "1001", "Duplicate", 2.0, 1.0))

        self.assertEqual(len(wishlist.items), 2)
        self.assertEqual([item.appid for item in wishlist.items], ["1001", "1002"])

    def test_game_can_be_removed_by_one_based_number(self):
        wishlist = WishlistService()
        add_game(wishlist, "1001", "First", 8.0, 6.0)
        add_game(wishlist, "1002", "Second", 5.0, 4.0)

        removed = wishlist.remove_game(1)

        self.assertEqual(removed.game_name, "First")
        self.assertEqual([item.game_name for item in wishlist.items], ["Second"])
        with self.assertRaises(WishlistServiceError):
            wishlist.remove_game(2)

    def test_empty_wishlist_produces_zero_cost_plans(self):
        summary = WishlistService().analyze_budget("0")

        self.assertEqual(summary.item_count, 0)
        self.assertEqual(summary.total_base_price, 0)
        self.assertEqual(summary.total_predicted_price, 0)
        self.assertTrue(summary.all_base_affordable)
        self.assertTrue(summary.all_predicted_affordable)
        self.assertEqual(summary.base_plan.game_count, 0)
        self.assertEqual(summary.predicted_plan.game_count, 0)

    def test_budget_parser_accepts_zero_and_rejects_invalid_values(self):
        self.assertEqual(parse_budget("0"), 0)
        self.assertEqual(parse_budget(" 12.50 "), 12.5)

        for value in ("-1", "NaN", "Infinity", "-Infinity", "money"):
            with self.subTest(value=value):
                with self.assertRaises(WishlistServiceError):
                    parse_budget(value)
        self.assertTrue(parse_budget("1e9999999").is_finite())

    def test_baseline_and_predicted_prices_make_different_recommendations(self):
        wishlist = WishlistService()
        add_game(wishlist, "1001", "First", 10.0, 2.0)
        add_game(wishlist, "1002", "Second", 8.0, 4.0)
        add_game(wishlist, "1003", "Third", 5.0, 8.0)

        summary = wishlist.analyze_budget("12")

        self.assertEqual(summary.total_base_price, 23)
        self.assertEqual(summary.total_predicted_price, 14)
        self.assertEqual(summary.total_expected_savings, 9)
        self.assertFalse(summary.all_base_affordable)
        self.assertFalse(summary.all_predicted_affordable)
        self.assertEqual(summary.additional_base_budget, 11)
        self.assertEqual(summary.additional_predicted_budget, 2)
        self.assertEqual(
            [item.game_name for item in summary.base_plan.selected_items],
            ["Third"],
        )
        self.assertEqual(summary.base_plan.total_cost, 5)
        self.assertEqual(
            [item.game_name for item in summary.predicted_plan.selected_items],
            ["First", "Second"],
        )
        self.assertEqual(summary.predicted_plan.total_cost, 6)
        self.assertEqual(summary.predicted_plan.remaining_budget, 6)

    def test_zero_budget_and_zero_predicted_price_are_handled(self):
        wishlist = WishlistService()
        add_game(wishlist, "1001", "Free prediction", 5.0, 0.0)

        summary = wishlist.analyze_budget(0)

        self.assertEqual(summary.base_plan.game_count, 0)
        self.assertEqual(summary.predicted_plan.game_count, 1)
        self.assertEqual(summary.predicted_plan.total_cost, 0)
        self.assertEqual(summary.predicted_plan.remaining_budget, 0)

    def test_decimal_budget_does_not_exclude_a_game_due_to_float_rounding(self):
        wishlist = WishlistService()
        add_game(wishlist, "1001", "First", 0.1, 0.1)
        add_game(wishlist, "1002", "Second", 0.2, 0.2)

        summary = wishlist.analyze_budget("0.3")

        self.assertEqual(summary.base_plan.game_count, 2)
        self.assertEqual(summary.base_plan.total_cost, parse_budget("0.3"))
        self.assertEqual(summary.base_plan.remaining_budget, 0)

    def test_no_game_is_affordable_and_all_games_can_be_affordable(self):
        wishlist = WishlistService()
        add_game(wishlist, "1001", "First", 2.0, 3.0)
        add_game(wishlist, "1002", "Second", 4.0, 5.0)

        no_purchase = wishlist.analyze_budget(1)
        self.assertEqual(no_purchase.base_plan.game_count, 0)
        self.assertEqual(no_purchase.predicted_plan.game_count, 0)

        enough_budget = wishlist.analyze_budget(20)
        self.assertTrue(enough_budget.all_base_affordable)
        self.assertTrue(enough_budget.all_predicted_affordable)
        self.assertEqual(enough_budget.base_plan.game_count, 2)
        self.assertEqual(enough_budget.predicted_plan.game_count, 2)

    def test_rejects_negative_or_nonfinite_game_prices(self):
        wishlist = WishlistService()
        bad_prices = (-1.0, float("nan"), float("inf"), float("-inf"))

        for index, price in enumerate(bad_prices):
            with self.subTest(price=price):
                with self.assertRaises(WishlistServiceError):
                    wishlist.add_game(
                        make_game(str(index), "Invalid", 5.0),
                        make_prediction("Invalid", price),
                    )


if __name__ == "__main__":
    unittest.main()
