import unittest

from price_service import PricePrediction
from value_service import (
    ValueService,
    ValueServiceError,
    parse_playtime,
)


def prediction(name, base_price, predicted_price):
    return PricePrediction(
        game_name=name,
        base_price=base_price,
        predicted_price=predicted_price,
        cv_r2=0.8122800758303963,
        holdout_r2=0.7512331586928779,
        model_name="RandomForest + 가격 변화량 ExtraTrees (50:50 앙상블)",
        target_unit="원본 CSV의 price 단위; 통화/정의는 확인되지 않음",
        target_period="2025-03 dataset snapshot",
    )


class ValueServiceTests(unittest.TestCase):
    def test_single_game_value_uses_unrounded_values(self):
        analysis = ValueService.analyze(
            prediction("Example", 10.0, 7.0),
            4.0,
        )

        self.assertEqual(analysis.base_hourly_cost, 2.5)
        self.assertEqual(analysis.predicted_hourly_cost, 1.75)
        self.assertEqual(analysis.hourly_savings, 0.75)
        self.assertEqual(analysis.total_savings, 3.0)

    def test_price_increase_keeps_negative_savings(self):
        analysis = ValueService.analyze(
            prediction("Price increase", 10.0, 12.0),
            4.0,
        )

        self.assertEqual(analysis.hourly_savings, -0.5)
        self.assertEqual(analysis.total_savings, -2.0)

    def test_comparison_sorts_by_unrounded_predicted_hourly_cost(self):
        higher_cost = ValueService.analyze(
            prediction("Higher", 10.0, 1.0004),
            1.0,
        )
        lower_cost = ValueService.analyze(
            prediction("Lower", 10.0, 1.0003),
            1.0,
        )

        sorted_analyses = ValueService.sort_by_predicted_hourly_cost(
            [higher_cost, lower_cost]
        )

        self.assertEqual(
            [analysis.prediction.game_name for analysis in sorted_analyses],
            ["Lower", "Higher"],
        )

    def test_playtime_parser_rejects_nonpositive_nonfinite_and_non_numeric(self):
        for value in ("0", "-1", "nan", "inf", "-inf", "1e999", "hours"):
            with self.subTest(value=value):
                with self.assertRaises(ValueServiceError):
                    parse_playtime(value)

        self.assertEqual(parse_playtime(" 2.5 "), 2.5)

    def test_empty_comparison_is_valid(self):
        self.assertEqual(ValueService.sort_by_predicted_hourly_cost([]), [])


if __name__ == "__main__":
    unittest.main()
