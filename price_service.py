"""PlayWorth 가격 모델과 게임 데이터 검색을 담당합니다."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

# 저장된 Pipeline의 사용자 정의 변환기를 먼저 등록합니다.
from price_features import PREDICTOR_NAMES, RAW_INPUT_COLUMNS


PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "models" / "price_model.joblib"
METADATA_PATH = PROJECT_FOLDER / "models" / "price_model_metadata.json"
DATA_PATH = PROJECT_FOLDER / "dataset" / "games_may2024_cleaned.csv"

DATA_COLUMNS = ["appid", "name", "price", *PREDICTOR_NAMES]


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
    test_r2: float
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
        metadata_path: Path = METADATA_PATH,
        data_path: Path = DATA_PATH,
    ) -> None:
        self._data_path = Path(data_path)
        for path, description in (
            (Path(model_path), "가격 예측 모델"),
            (Path(metadata_path), "모델 메타데이터"),
            (self._data_path, "2024년 5월 게임 데이터"),
        ):
            if not path.is_file():
                raise PriceServiceError(
                    f"{description} 파일을 찾을 수 없습니다: "
                    f"{path.relative_to(PROJECT_FOLDER) if path.is_relative_to(PROJECT_FOLDER) else path}"
                )

        self._metadata = self._load_metadata(Path(metadata_path))
        self._validate_input_contract()
        self._model = self._load_model(Path(model_path))
        self._games: pd.DataFrame | None = None

    @staticmethod
    def _load_metadata(path: Path) -> dict[str, Any]:
        try:
            with path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        except json.JSONDecodeError as error:
            raise PriceServiceError(
                f"모델 메타데이터 형식이 올바르지 않습니다: {path}"
            ) from error
        except OSError as error:
            raise PriceServiceError(
                f"모델 메타데이터를 읽을 수 없습니다: {path} ({error})"
            ) from error

        if not isinstance(metadata, dict):
            raise PriceServiceError("모델 메타데이터의 최상위 형식이 올바르지 않습니다.")
        return metadata

    @staticmethod
    def _load_model(path: Path) -> Any:
        try:
            return joblib.load(path)
        except (OSError, EOFError, ValueError, ImportError, AttributeError) as error:
            raise PriceServiceError(
                f"가격 예측 모델을 불러오지 못했습니다: {path} ({error})"
            ) from error

    def _validate_input_contract(self) -> None:
        expected_columns = self._metadata.get("raw_input_features")
        if expected_columns != RAW_INPUT_COLUMNS:
            raise PriceServiceError(
                "모델 메타데이터의 입력 변수 구성이 현재 전처리 코드와 다릅니다. "
                "모델과 price_features.py의 버전을 확인해 주세요."
            )

        performance = self._metadata.get("final_test_performance")
        if not isinstance(performance, dict) or "r2" not in performance:
            raise PriceServiceError(
                "모델 메타데이터에 최종 시험 R² 값이 없습니다."
            )
        try:
            float(performance["r2"])
        except (TypeError, ValueError) as error:
            raise PriceServiceError(
                "모델 메타데이터의 최종 시험 R² 값이 올바르지 않습니다."
            ) from error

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
                    for column in PREDICTOR_NAMES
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
        model_input = pd.DataFrame(
            [{column: game.raw_features[column] for column in RAW_INPUT_COLUMNS}],
            columns=RAW_INPUT_COLUMNS,
        )
        try:
            predicted_price = float(self._model.predict(model_input)[0])
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise PriceServiceError(
                "가격 예측에 실패했습니다. 저장된 모델과 입력 변수 구성을 확인해 주세요."
            ) from error

        performance = self._metadata["final_test_performance"]
        return PricePrediction(
            game_name=game.name,
            base_price=game.base_price,
            predicted_price=predicted_price,
            test_r2=float(performance["r2"]),
            target_unit=self._metadata.get(
                "target_unit", "원본 데이터의 가격 단위 (통화 미확인)"
            ),
            target_period=self._metadata.get(
                "prediction_target_period", "2025년 3월 데이터 스냅샷"
            ),
        )
