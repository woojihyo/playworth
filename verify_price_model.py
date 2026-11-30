import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "models" / "price_model.joblib"
METADATA_PATH = PROJECT_FOLDER / "models" / "price_model_metadata.json"


def main():
    """저장된 모델을 다시 학습하지 않고 불러와 예측을 확인합니다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    # 사용자 정의 변환기와 인코더는 price_features 모듈에서 불러옵니다.
    import price_features

    model = joblib.load(MODEL_PATH)
    example_data = pd.DataFrame([metadata["serialization_check"]["input"]])
    expected_prediction = metadata["serialization_check"]["prediction_before_save"]
    actual_prediction = float(model.predict(example_data)[0])
    tolerance = metadata["serialization_check"]["absolute_tolerance"]

    if not np.isclose(
        actual_prediction,
        expected_prediction,
        rtol=0.0,
        atol=tolerance,
    ):
        raise AssertionError(
            "저장 전후 예측값이 다릅니다. "
            f"저장 전 {expected_prediction:.15f}, 저장 후 {actual_prediction:.15f}"
        )

    # 저장된 Pipeline 안의 사용자 정의 인코더도 import 가능한 모듈 소속인지 확인합니다.
    preprocessor = model.named_steps["preprocessor"]
    genre_encoder = preprocessor.named_transformers_["genres"]
    category_encoder = preprocessor.named_transformers_["categories"]
    expected_module = price_features.MultiLabelOneHotEncoder.__module__
    if (
        genre_encoder.__class__.__module__ != expected_module
        or category_encoder.__class__.__module__ != expected_module
    ):
        raise AssertionError("저장된 인코더의 모듈 경로가 예상과 다릅니다.")

    print("저장된 모델 불러오기 및 단일 행 예측: 성공")
    print(f"예측값: {actual_prediction:.12f}")
    print(f"저장 전후 예측 일치 (절대 허용 오차 {tolerance:g}): 성공")
    print(f"사용자 정의 인코더 모듈: {expected_module}")
    print("모델 재학습 없이 검증을 완료했습니다.")


if __name__ == "__main__":
    main()
