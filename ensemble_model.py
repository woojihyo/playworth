"""RandomForest와 가격 변화량 ExtraTrees를 결합한 재사용 모델입니다."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.utils.validation import check_is_fitted

from expanded_price_features import (
    EXTRA_INPUT_COLUMNS,
    FoldAwareCategoryEncoder,
    FoldMedianImputer,
    build_expanded_feature_frame,
)
from price_features import (
    DEFAULT_REFERENCE_DATE,
    RAW_INPUT_COLUMNS,
    make_price_pipeline,
)


REQUIRED_INPUT_COLUMNS = [*RAW_INPUT_COLUMNS, *EXTRA_INPUT_COLUMNS]
FORBIDDEN_INPUT_COLUMNS = {
    "appid",
    "name",
    "price_2025",
    "price_change",
    "target_delta",
}
RANDOM_FOREST_WEIGHT = 0.5


class EnsemblePriceModel(BaseEstimator):
    """두 모델의 2025년 가격 예측을 고정 비중으로 결합합니다."""

    required_input_columns = tuple(REQUIRED_INPUT_COLUMNS)

    def __init__(
        self,
        random_forest_params,
        delta_extra_trees_params,
    ):
        if not isinstance(random_forest_params, dict):
            raise TypeError("RandomForest 설정은 dict여야 합니다.")
        if not isinstance(delta_extra_trees_params, dict):
            raise TypeError("ExtraTrees 설정은 dict여야 합니다.")
        self.random_forest_params = random_forest_params
        self.delta_extra_trees_params = delta_extra_trees_params

    @staticmethod
    def _clip_predictions(predictions, model_name):
        """가격 예측에서 무한대·NaN은 거부하고 음수는 0으로 제한합니다."""
        predictions = np.asarray(predictions, dtype=float)
        if not np.isfinite(predictions).all():
            raise ValueError(
                f"{model_name}에서 유한하지 않은 가격 예측값이 발생했습니다."
            )
        return np.maximum(predictions, 0.0)

    @staticmethod
    def _validate_input(X):
        """필수 과거 입력만 허용하고 식별자·미래 열을 거부합니다."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("모델 입력은 pandas DataFrame이어야 합니다.")
        if X.columns.duplicated().any():
            raise ValueError("모델 입력에 중복된 열 이름이 있습니다.")

        forbidden = FORBIDDEN_INPUT_COLUMNS.intersection(X.columns)
        if forbidden:
            raise ValueError(
                f"식별자 또는 미래 정보는 입력할 수 없습니다: {sorted(forbidden)}"
            )
        missing = [
            column for column in REQUIRED_INPUT_COLUMNS if column not in X.columns
        ]
        if missing:
            raise KeyError(f"앙상블 입력에 필요한 열이 없습니다: {missing}")
        unexpected = set(X.columns) - set(REQUIRED_INPUT_COLUMNS)
        if unexpected:
            raise ValueError(
                f"허용되지 않은 입력 열이 포함되어 있습니다: {sorted(unexpected)}"
            )

        clean = X.loc[:, REQUIRED_INPUT_COLUMNS].copy()
        prices = pd.to_numeric(clean["price_2024"], errors="coerce").to_numpy(
            dtype=float
        )
        if not np.isfinite(prices).all() or (prices < 0).any():
            raise ValueError("price_2024는 0 이상의 유한한 숫자여야 합니다.")
        return clean

    def fit(self, X, y):
        """전체 전달 학습 자료로 두 모델과 fold형 전처리를 학습합니다."""
        clean = self._validate_input(X)
        target = np.asarray(y, dtype=float)
        if target.ndim != 1 or len(target) != len(clean):
            raise ValueError("정답 y는 입력 행과 길이가 같은 1차원 배열이어야 합니다.")
        if not np.isfinite(target).all() or (target < 0).any():
            raise ValueError("학습 가격은 0 이상의 유한한 숫자여야 합니다.")

        previous_prices = clean["price_2024"].to_numpy(dtype=float)
        price_change = target - previous_prices

        # 기존 가격 모델과 같은 전처리 Pipeline을 사용합니다.
        random_forest = make_price_pipeline(
            RandomForestRegressor(**self.random_forest_params),
            reference_date=DEFAULT_REFERENCE_DATE,
        )
        random_forest.fit(clean[RAW_INPUT_COLUMNS], target)

        # 확장 전처리기는 이 fit에 전달된 학습 자료에서만 범주·결측값을 학습합니다.
        expanded_features = build_expanded_feature_frame(clean)
        category_encoder = FoldAwareCategoryEncoder()
        encoded_features = category_encoder.fit_transform(expanded_features)
        imputer = FoldMedianImputer().fit(encoded_features)
        feature_matrix = imputer.transform(encoded_features)
        if not np.isfinite(feature_matrix).all():
            raise ValueError("확장 학습 특성에 유한하지 않은 값이 남아 있습니다.")

        delta_model = ExtraTreesRegressor(**self.delta_extra_trees_params)
        delta_model.fit(feature_matrix, price_change)

        self.random_forest_model_ = random_forest
        self.category_encoder_ = category_encoder
        self.imputer_ = imputer
        self.delta_model_ = delta_model
        self.n_features_in_ = len(REQUIRED_INPUT_COLUMNS)
        self.feature_names_in_ = np.asarray(REQUIRED_INPUT_COLUMNS, dtype=object)
        return self

    def predict_components(self, X):
        """두 구성 모델의 예측을 각각 실제 가격 단위로 반환합니다."""
        check_is_fitted(
            self,
            attributes=[
                "random_forest_model_",
                "category_encoder_",
                "imputer_",
                "delta_model_",
            ],
        )
        clean = self._validate_input(X)

        random_forest_prices = self._clip_predictions(
            self.random_forest_model_.predict(clean[RAW_INPUT_COLUMNS]),
            "RandomForest",
        )

        expanded_features = build_expanded_feature_frame(clean)
        encoded_features = self.category_encoder_.transform(expanded_features)
        feature_matrix = self.imputer_.transform(encoded_features)
        predicted_change = self.delta_model_.predict(feature_matrix)
        delta_model_prices = (
            clean["price_2024"].to_numpy(dtype=float) + predicted_change
        )
        delta_model_prices = self._clip_predictions(
            delta_model_prices,
            "가격 변화량 ExtraTrees",
        )
        return random_forest_prices, delta_model_prices

    def predict_with_components(self, X):
        """결합 가격과 각 구성 모델 가격을 함께 반환합니다."""
        random_forest_prices, delta_model_prices = self.predict_components(X)
        ensemble_prices = (
            RANDOM_FOREST_WEIGHT * random_forest_prices
            + (1.0 - RANDOM_FOREST_WEIGHT) * delta_model_prices
        )
        ensemble_prices = self._clip_predictions(
            ensemble_prices,
            "앙상블",
        )
        return ensemble_prices, random_forest_prices, delta_model_prices

    def predict(self, X):
        """두 구성 모델의 가격을 설정된 비중으로 결합해 반환합니다."""
        ensemble_prices, _, _ = self.predict_with_components(X)
        return ensemble_prices
