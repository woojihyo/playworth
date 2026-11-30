import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from app import run_cli
from ensemble_model import EnsemblePriceModel, REQUIRED_INPUT_COLUMNS
from price_service import (
    DATA_COLUMNS,
    Game,
    PricePrediction,
    PriceService,
    PriceServiceError,
)


class StubModel:
    def predict(self, data):
        if list(data.columns) != REQUIRED_INPUT_COLUMNS:
            raise AssertionError("모델 입력 변수가 예상과 다릅니다.")
        return [12.5]


class StubService:
    def __init__(self):
        self.games = [
            Game("Example Game", 10.0, {}, appid="1001"),
            Game("Other Game", 8.0, {}, appid="1002"),
            Game("Third Game", 5.0, {}, appid="1003"),
        ]

    def search_games(self, query):
        if query.casefold() == "missing":
            return []
        return [
            game for game in self.games if query.casefold() in game.name.casefold()
        ]

    def predict_price(self, game):
        predicted_prices = {
            "Example Game": 12.5,
            "Other Game": 4.0,
            "Third Game": 3.0,
        }
        return PricePrediction(
            game_name=game.name,
            base_price=game.base_price,
            predicted_price=predicted_prices[game.name],
            cv_r2=0.8122800758303963,
            holdout_r2=0.7512331586928779,
            model_name="RandomForest + 가격 변화량 ExtraTrees (50:50 앙상블)",
            target_unit="원본 CSV의 price 단위; 통화/정의는 확인되지 않음",
            target_period="2025-03 dataset snapshot",
        )


class PlayWorthTests(unittest.TestCase):
    def test_real_model_search_and_prediction(self):
        service = PriceService()
        games = service.search_games("portal 2")
        self.assertTrue(games)
        game = games[0]
        self.assertGreater(game.base_price, 0)
        self.assertEqual(list(game.raw_features), REQUIRED_INPUT_COLUMNS)
        self.assertIsInstance(service._model, EnsemblePriceModel)

        prediction = service.predict_price(game)
        self.assertEqual(prediction.game_name, game.name)
        self.assertGreaterEqual(prediction.predicted_price, 0)
        self.assertEqual(prediction.cv_r2, 0.8122800758303963)
        self.assertEqual(prediction.holdout_r2, 0.7512331586928779)

    def test_prediction_rejects_missing_expanded_input(self):
        service = PriceService()
        game = Game(
            name="Incomplete Game",
            base_price=10.0,
            raw_features={"price_2024": 10.0},
            appid="999",
        )

        with self.assertRaisesRegex(PriceServiceError, "필요한 2024년 열이 없습니다"):
            service.predict_price(game)

    def test_game_search_reports_missing_expanded_dataset_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            data_path = Path(temporary_directory) / "games.csv"
            columns = [column for column in DATA_COLUMNS if column != "tags"]
            pd.DataFrame(columns=columns).to_csv(data_path, index=False)
            service = PriceService(data_path=data_path)

            with self.assertRaisesRegex(PriceServiceError, "필요한 열이 없습니다"):
                service.search_games("example")

    def test_search_is_case_insensitive_and_missing_query_returns_no_results(self):
        service = PriceService()
        self.assertEqual(
            [game.name for game in service.search_games("PORTAL 2")],
            [game.name for game in service.search_games("portal 2")],
        )
        self.assertEqual(service.search_games("this game does not exist"), [])

    def test_invalid_menu_and_game_numbers_can_be_retried(self):
        answers = iter(["invalid", "1", "missing", "example", "9", "not a number", "1", "0"])
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        text = "\n".join(output)
        self.assertIn("잘못된 메뉴 번호", text)
        self.assertIn("검색 결과가 없습니다", text)
        self.assertIn("유효한 게임 번호가 아닙니다", text)
        self.assertIn("목록에 표시된 번호를 입력", text)
        self.assertIn("5-fold 교차검증 평균 R²: 0.812280", text)
        self.assertIn("기존 holdout R²: 0.751233", text)
        self.assertIn("새로운 독립 시험 데이터가 아닙니다", text)
        self.assertIn("실제 할인 시점이나 실시간 Steam 가격", text)
        self.assertIn("PlayWorth를 종료합니다", text)

    def test_menu_opens_wishlist_and_returns_to_main_menu(self):
        answers = iter(["3", "0", "0"])
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        self.assertTrue(any("구매 희망 게임 추가" in line for line in output))
        self.assertTrue(any("위시리스트 기반 구매 계획" in line for line in output))
        self.assertTrue(any("PlayWorth를 종료합니다" in line for line in output))

    def test_value_comparison_retries_invalid_playtime_and_sorts_games(self):
        answers = iter(
            [
                "2",
                "1",
                "example",
                "1",
                "0",
                "nan",
                "inf",
                "not a number",
                "2",
                "1",
                "other",
                "1",
                "4",
                "2",
                "0",
                "1",
                "example",
                "1",
                "0",
            ]
        )
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        text = "\n".join(output)
        self.assertIn("숫자로 된 플레이타임", text)
        self.assertIn("0보다 큰 유한한 숫자", text)
        comparison_results = text.split("[게임 가성비 비교 결과]", 1)[1]
        comparison_results = comparison_results.split("가장 예측", 1)[0]
        self.assertLess(
            comparison_results.index("1. Other Game"),
            comparison_results.index("2. Example Game"),
        )
        self.assertIn("가장 예측 시간당 비용이 낮은 게임: Other Game", text)
        self.assertIn("재미·완성도·실제 만족도를 예측하지 않습니다", text)
        self.assertIn("실시간 가격이나 실제 할인 일정을 예측하지 않습니다", text)
        self.assertIn("5-fold 교차검증 평균 R²: 0.812280", text)
        self.assertIn("기존 holdout R²: 0.751233", text)
        self.assertIn("게임 미래 가격 예측 결과", text)
        self.assertIn("PlayWorth를 종료합니다", text)

    def test_empty_value_comparison_returns_to_main_menu(self):
        answers = iter(["2", "2", "0", "0"])
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        self.assertTrue(
            any("등록한 게임이 없습니다" in line for line in output)
        )
        self.assertTrue(
            any("PlayWorth를 종료합니다" in line for line in output)
        )

    def test_wishlist_duplicate_delete_empty_and_invalid_budget_flow(self):
        answers = iter(
            [
                "3",
                "1",
                "example",
                "1",
                "1",
                "example",
                "1",
                "2",
                "3",
                "1",
                "2",
                "4",
                "-1",
                "NaN",
                "Infinity",
                "not a number",
                "0",
                "0",
                "0",
            ]
        )
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        text = "\n".join(output)
        self.assertIn("이미 위시리스트에 있습니다", text)
        self.assertIn("Example Game 게임을 삭제했습니다", text)
        self.assertIn("위시리스트가 비어 있습니다", text)
        self.assertIn("예산은 숫자로 입력해 주세요", text)
        self.assertIn("0 이상의 유한한 숫자", text)
        self.assertIn("등록된 게임 수: 0개", text)
        self.assertIn("가격 단위: 원본 CSV의 price 단위", text)
        self.assertIn("메인 메뉴로 돌아가기", text)
        self.assertIn("PlayWorth를 종료합니다", text)

    def test_wishlist_recommends_baseline_and_predicted_combinations(self):
        answers = iter(
            [
                "3",
                "1",
                "example",
                "1",
                "1",
                "other",
                "1",
                "1",
                "third",
                "1",
                "4",
                "12",
                "0",
                "0",
            ]
        )
        output = []

        run_cli(StubService(), lambda _prompt: next(answers), output.append)

        text = "\n".join(output)
        self.assertIn("전체 기준 가격 합계: 23.00", text)
        self.assertIn("전체 AI 예측 가격 합계: 19.50", text)
        self.assertIn("전체 예상 절약 금액: +3.50", text)
        self.assertIn("모든 게임 구매 가능 여부 (기준 가격): 불가능", text)
        self.assertIn("모든 게임 구매 가능 여부 (AI 예측 가격): 불가능", text)
        self.assertIn("[기준 가격 기준 추천 조합]", text)
        self.assertIn("[AI 예측 가격 기준 추천 조합]", text)
        self.assertIn("AI 예측 가격 기준 추가 구매 가능 게임 수: +1개", text)
        self.assertIn("5-fold 교차검증 평균 R²: 0.812280", text)
        self.assertIn("기존 holdout R²: 0.751233", text)
        self.assertIn("실제 할인 일정이나 실시간 Steam 가격", text)
        self.assertIn("PlayWorth를 종료합니다", text)

    def test_missing_model_and_data_files_have_korean_errors(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            folder = Path(temporary_directory)
            metrics_path = folder / "metrics.json"
            data_path = folder / "games.csv"
            model_path = folder / "model.joblib"
            metrics_path.write_text(
                json.dumps(
                    {
                        "model": {
                            "required_input_columns": REQUIRED_INPUT_COLUMNS,
                            "random_forest_weight": 0.5,
                            "delta_extra_trees_weight": 0.5,
                            "random_forest_parameters": {},
                            "delta_extra_trees_parameters": {},
                        },
                        "selected_cv_metrics": {"r2": {"mean": 0.812280}},
                        "holdout_metrics": {"ensemble": {"r2": 0.751233}},
                        "holdout_is_new_independent_test_data": False,
                    }
                ),
                encoding="utf-8",
            )
            data_path.write_text("name,price\nExample,1\n", encoding="utf-8")

            with self.assertRaisesRegex(PriceServiceError, "가격 예측 모델 파일"):
                PriceService(model_path, metrics_path, data_path)

            model_path.write_bytes(b"not a valid joblib archive")
            with self.assertRaisesRegex(
                PriceServiceError, "앙상블 가격 예측 모델을 불러오지 못했습니다"
            ):
                PriceService(model_path, metrics_path, data_path)

            joblib.dump(StubModel(), model_path)
            with self.assertRaisesRegex(
                PriceServiceError, "EnsemblePriceModel 형식이 아닙니다"
            ):
                PriceService(model_path, metrics_path, data_path)

            data_path.unlink()
            with self.assertRaisesRegex(
                PriceServiceError, "2024년 5월 게임 데이터 파일"
            ):
                PriceService(model_path, metrics_path, data_path)


if __name__ == "__main__":
    unittest.main()
