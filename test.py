# 데이터 처리와 분석에 사용할 라이브러리를 불러옵니다.
import pandas as pd
import numpy as np

# 머신러닝 도구와 그래프 작성 도구를 불러옵니다.
import sklearn
import matplotlib
import seaborn as sns
import joblib

# 각 라이브러리의 설치된 버전을 출력합니다.
print(f"pandas 버전: {pd.__version__}")
print(f"numpy 버전: {np.__version__}")
print(f"scikit-learn 버전: {sklearn.__version__}")
print(f"matplotlib 버전: {matplotlib.__version__}")
print(f"seaborn 버전: {sns.__version__}")
print(f"joblib 버전: {joblib.__version__}")

# 모든 라이브러리가 정상적으로 불러와졌음을 알립니다.
print("PlayWorth 개발 환경 준비 완료!")
