"""PlayWorth 가격 모델과 게임 데이터 검색을 담당합니다."""

import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

# joblib이 저장된 사용자 정의 앙상블 클래스를 찾도록 먼저 import합니다.
from ensemble_model import (
    EnsemblePriceModel,
    RANDOM_FOREST_WEIGHT,
    REQUIRED_INPUT_COLUMNS,
)
from expanded_price_features import EXTRA_INPUT_COLUMNS
from price_features import PREDICTOR_NAMES


PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "models" / "price_ensemble_model.joblib"
METRICS_PATH = PROJECT_FOLDER / "final_ensemble_metrics.json"
DATA_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"

DATA_COLUMNS = [
    "appid",
    "name",
    "price",
    *PREDICTOR_NAMES,
    *EXTRA_INPUT_COLUMNS,
]
MODEL_NAME = "RandomForest + 가격 변화량 ExtraTrees (50:50 앙상블)"
TARGET_UNIT = "원본 CSV의 price 단위 (통화 및 정의 미확인)"
TARGET_PERIOD = "2025년 3월 데이터 스냅샷"


class PriceServiceError(Exception):
    """사용자에게 한국어 안내가 필요한 서비스 오류입니다."""


@dataclass(frozen=True)
class Game:
    """검색 결과와 모델 입력에 필요한 게임 정보입니다."""

    name: str
    base_price: float
    raw_features: dict[str, Any]
    appid: str = ""


@dataclass(frozen=True)
class PricePrediction:
    """가격 예측 결과와 기준 정보를 담습니다."""

    game_name: str
    base_price: float
    predicted_price: float
    cv_r2: float
    holdout_r2: float
    model_name: str
    target_unit: str
    target_period: str

    @property
    def price_change(self) -> float:
        return self.predicted_price - self.base_price

    @property
    def price_change_percent(self) -> float:
        return self.price_change / self.base_price * 100


class PriceService:
    """게임 검색 및 저장된 모델의 가격 예측을 제공합니다."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metrics_path: Path = METRICS_PATH,
        data_path: Path = DATA_PATH,
    ) -> None:
        self._data_path = Path(data_path)
        for path, description in (
            (Path(model_path), "앙상블 가격 예측 모델"),
            (Path(metrics_path), "최종 앙상블 성능 정보"),
            (self._data_path, "2024년 5월 게임 데이터"),
        ):
            if not path.is_file():
                raise PriceServiceError(
                    f"{description} 파일을 찾을 수 없습니다: "
                    f"{path.relative_to(PROJECT_FOLDER) if path.is_relative_to(PROJECT_FOLDER) else path}"
                )

        self._metrics = self._load_metrics(Path(metrics_path))
        self._validate_input_contract()
        self._model = self._load_model(Path(model_path))
        self._validate_loaded_model()
        self._games: pd.DataFrame | None = None

    @staticmethod
    def _load_metrics(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as file:
                metrics = json.load(file)
        except json.JSONDecodeError as error:
            raise PriceServiceError(
                f"최종 앙상블 성능 정보 JSON 형식이 올바르지 않습니다: {path}"
            ) from error
        except (OSError, UnicodeDecodeError) as error:
            raise PriceServiceError(
                f"최종 앙상블 성능 정보를 읽을 수 없습니다: {path} ({error})"
            ) from error

        if not isinstance(metrics, dict):
            raise PriceServiceError("최종 앙상블 성능 정보의 형식이 올바르지 않습니다.")
        return metrics

    @staticmethod
    def _load_model(path: Path) -> Any:
        try:
            return joblib.load(path)
        except (
            OSError,
            EOFError,
            KeyError,
            ValueError,
            ImportError,
            AttributeError,
            pickle.UnpicklingError,
        ) as error:
            raise PriceServiceError(
                f"저장된 앙상블 가격 예측 모델을 불러오지 못했습니다: "
                f"{path} ({error})"
            ) from error

    def _validate_input_contract(self) -> None:
        model_metrics = self._metrics.get("model")
        if not isinstance(model_metrics, dict):
            raise PriceServiceError(
                "최종 앙상블 성능 정보에 모델 입력 구성이 없습니다."
            )

        expected_columns = model_metrics.get("required_input_columns")
        if expected_columns != REQUIRED_INPUT_COLUMNS:
            raise PriceServiceError(
                "앙상블 모델 입력 변수가 현재 전처리 코드와 다릅니다. "
                "모델과 expanded_price_features.py의 버전을 확인해 주세요."
            )

        if (
            model_metrics.get("random_forest_weight") != RANDOM_FOREST_WEIGHT
            or model_metrics.get("delta_extra_trees_weight")
            != 1.0 - RANDOM_FOREST_WEIGHT
        ):
            raise PriceServiceError(
                "성능 정보의 앙상블 비중이 50:50 설정과 일치하지 않습니다."
            )

        cv_metrics = self._metrics.get("selected_cv_metrics")
        holdout_metrics = self._metrics.get("holdout_metrics")
        if not isinstance(cv_metrics, dict) or not isinstance(holdout_metrics, dict):
            raise PriceServiceError(
                "최종 앙상블 성능 정보에 CV 또는 holdout 평가 결과가 없습니다."
            )
        ensemble_holdout = holdout_metrics.get("ensemble")
        if not isinstance(ensemble_holdout, dict):
            raise PriceServiceError(
                "최종 앙상블 성능 정보에 앙상블 holdout 결과가 없습니다."
            )
        try:
            self._cv_r2 = float(cv_metrics["r2"]["mean"])
            self._holdout_r2 = float(ensemble_holdout["r2"])
        except (KeyError, TypeError, ValueError) as error:
            raise PriceServiceError(
                "최종 앙상블 성능 정보의 R² 값이 올바르지 않습니다."
            ) from error
        if not math.isfinite(self._cv_r2) or not math.isfinite(self._holdout_r2):
            raise PriceServiceError(
                "최종 앙상블 성능 정보에 유한하지 않은 R² 값이 있습니다."
            )
        if self._metrics.get("holdout_is_new_independent_test_data") is not False:
            raise PriceServiceError(
                "holdout 평가가 독립 시험 데이터가 아님을 확인할 수 없습니다."
            )

    def _validate_loaded_model(self) -> None:
        if not isinstance(self._model, EnsemblePriceModel):
            raise PriceServiceError(
                "지정된 모델 파일이 EnsemblePriceModel 형식이 아닙니다. "
                "기존 RandomForest 모델로 자동 전환하지 않습니다."
            )

        model_columns = list(
            getattr(self._model, "required_input_columns", ())
        )
        if model_columns != REQUIRED_INPUT_COLUMNS:
            raise PriceServiceError(
                "저장된 앙상블 모델의 입력 열 구성이 성능 정보와 다릅니다."
            )
        if (
            self._model.random_forest_params
            != self._metrics["model"].get("random_forest_parameters")
            or self._model.delta_extra_trees_params
            != self._metrics["model"].get("delta_extra_trees_parameters")
        ):
            raise PriceServiceError(
                "저장된 앙상블 모델의 하이퍼파라미터가 성능 정보와 다릅니다."
            )

    def _load_games(self) -> pd.DataFrame:
        if self._games is not None:
            return self._games

        try:
            headers = pd.read_csv(self._data_path, nrows=0).columns.tolist()
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            raise PriceServiceError(
                f"게임 데이터 파일을 읽을 수 없습니다: {self._data_path} ({error})"
            ) from error

        actual_columns = {
            column.casefold(): column for column in headers
        }
        missing_columns = [
            column
            for column in DATA_COLUMNS
            if column.casefold() not in actual_columns
        ]
        if missing_columns:
            raise PriceServiceError(
                f"게임 데이터에 필요한 열이 없습니다: {missing_columns}"
            )

        selected_columns = [
            actual_columns[column.casefold()] for column in DATA_COLUMNS
        ]
        try:
            games = pd.read_csv(
                self._data_path,
                usecols=selected_columns,
                low_memory=False,
            )
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
            raise PriceServiceError(
                f"게임 데이터 파일을 읽을 수 없습니다: {self._data_path} ({error})"
            ) from error

        games = games.rename(
            columns={
                actual_columns["appid"]: "appid",
                actual_columns["name"]: "name",
                actual_columns["price"]: "price",
                **{
                    actual_columns[column.casefold()]: column
                    for column in [*PREDICTOR_NAMES, *EXTRA_INPUT_COLUMNS]
                },
            }
        )
        games["appid"] = games["appid"].astype("string").str.strip()
        numeric_appids = pd.to_numeric(games["appid"], errors="coerce")
        integer_appids = numeric_appids.notna() & numeric_appids.mod(1).eq(0)
        games.loc[integer_appids, "appid"] = (
            numeric_appids.loc[integer_appids]
            .astype("Int64")
            .astype("string")
        )
        games["price"] = pd.to_numeric(games["price"], errors="coerce")
        games = games.loc[
            games["appid"].notna()
            & games["appid"].ne("")
            & games["name"].notna()
            & games["price"].gt(0)
        ].copy()
        games["name"] = games["name"].astype(str)
        games = games.reset_index(drop=True)
        self._games = games
        return games

    def search_games(self, query: str) -> list[Game]:
        """게임 이름 일부를 대소문자 구분 없이 찾아 반환합니다."""
        normalized_query = query.strip().casefold()
        if not normalized_query:
            return []

        games = self._load_games()
        matches = games.loc[
            games["name"].str.casefold().str.contains(
                normalized_query,
                regex=False,
                na=False,
            )
        ]

        results = []
        for _, row in matches.iterrows():
            raw_features = {"price_2024": float(row["price"])}
            raw_features.update(
                {column: row[column] for column in PREDICTOR_NAMES}
            )
            raw_features.update(
                {column: row[column] for column in EXTRA_INPUT_COLUMNS}
            )
            results.append(
                Game(
                    name=row["name"],
                    base_price=float(row["price"]),
                    raw_features=raw_features,
                    appid=str(row["appid"]),
                )
            )
        return results

    def predict_price(self, game: Game) -> PricePrediction:
        """2024년 5월 게임 정보만으로 2025년 3월 가격을 예측합니다."""
        missing_columns = [
            column
            for column in REQUIRED_INPUT_COLUMNS
            if column not in game.raw_features
        ]
        if missing_columns:
            raise PriceServiceError(
                f"게임 예측 입력에 필요한 2024년 열이 없습니다: {missing_columns}"
            )
        model_input = pd.DataFrame(
            [
                {
                    column: game.raw_features[column]
                    for column in REQUIRED_INPUT_COLUMNS
                }
            ],
            columns=REQUIRED_INPUT_COLUMNS,
        )
        try:
            predicted_price = float(self._model.predict(model_input)[0])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise PriceServiceError(
                "가격 예측에 실패했습니다. 저장된 모델과 입력 변수 구성을 확인해 주세요."
            ) from error

        return PricePrediction(
            game_name=game.name,
            base_price=game.base_price,
            predicted_price=predicted_price,
            cv_r2=self._cv_r2,
            holdout_r2=self._holdout_r2,
            model_name=MODEL_NAME,
            target_unit=TARGET_UNIT,
            target_period=TARGET_PERIOD,
        )
