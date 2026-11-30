# PlayWorth

### 머신러닝 기반 스팀 게임 가격 예측 및 합리적 구매 지원 서비스

PlayWorth는 데이터과학과인공지능 수업을 위해 개발한 개인 프로젝트입니다. Python 터미널에서 게임의 과거 데이터 기반 가격 예측, 사용자가 입력한 예상 플레이타임 기반 가성비 비교, 예산별 위시리스트 구매 계획을 제공합니다.

- GitHub: [woojihyo/playworth](https://github.com/woojihyo/playworth)
- 개발 환경: VS Code, GitHub Copilot, Git, GitHub
- 확인한 실행 환경: Python 3.14.10

## 주요 기능

### 1. AI 게임 미래 가격 예측

- 게임 이름 일부로 데이터베이스를 검색합니다.
- 2024년 5월 기준 가격과 AI 예측 가격을 표시합니다.
- 예상 가격 변화 금액, 변화율, 상승·하락 여부를 제공합니다.

### 2. 게임 가성비 분석 및 비교

- 예상 플레이타임은 사용자가 시간 단위로 입력합니다. AI가 플레이타임을 예측하지 않습니다.
- 기준 가격과 예측 가격을 예상 플레이타임으로 나누어 각각의 시간당 비용을 계산합니다.
- 여러 게임을 등록해 예측 가격 기준 시간당 비용이 낮은 순서로 비교합니다.

### 3. 위시리스트 기반 구매 계획

- 구매 희망 게임을 추가하고 삭제합니다.
- 등록 게임의 기준 가격·AI 예측 가격 합계와 예상 절약 금액을 계산합니다.
- 사용자가 입력한 예산 안에서 기준 가격과 AI 예측 가격을 각각 적용한 구매 조합을 추천합니다.
- 모든 게임의 우선순위가 같다고 가정하고, 가격이 낮은 게임부터 선택하여 구매 게임 수를 최대화합니다. 구매 수가 같다면 총비용이 낮은 조합을 우선합니다.

가성비는 입력한 예상 플레이타임을 바탕으로 한 경제적 지표이며, 게임의 재미나 만족도를 뜻하지 않습니다. 구매 조합도 개인의 취향이나 우선순위를 반영하지 않습니다.

## 데이터 출처 및 구성

데이터 출처는 [Kaggle Steam Games Dataset 2025](https://www.kaggle.com/dsv/11017460)입니다. 프로젝트는 다음 두 CSV를 사용합니다.

| 파일 | 데이터 |
|---|---|
| `games_may2024_cleaned.csv` | 2024년 5월 게임 정보와 모델 입력 변수 |
| `games_march2025_cleaned.csv` | 2025년 3월 목표 가격 |

분석 코드와 저장된 결과에서 확인한 데이터 규모는 다음과 같습니다.

| 처리 단계 | 게임 수 |
|---|---:|
| 2024년 5월 원본 데이터 | 83,646 |
| 2025년 3월 원본 데이터 | 89,618 |
| AppID 기준 일대일 inner join | 74,736 |
| 학습 후보 (2024년 가격 > 0, 2025년 가격 >= 0) | 63,415 |
| 학습 데이터 (80%) | 50,732 |
| 기존 holdout 데이터 (20%) | 12,683 |

AppID 중복이 없는 것을 확인했으며, 학습/holdout 분할은 `random_state=42`로 재현하고 AppID 기준 체크섬도 일치하는지 검증했습니다.

원본 CSV는 GitHub 저장소에 포함되어 있지 않습니다. 사용자가 Kaggle에서 파일을 내려받아 프로젝트 루트의 `dataset` 폴더에 직접 배치해야 합니다. CLI 실행과 관련 테스트에는 2024년 CSV가 필요하고, 분석 및 학습 스크립트에는 두 CSV가 모두 필요합니다.

## 모델 개발 과정

1. 초기 플레이타임 예측 실험에서 데이터의 플레이타임 값에 0이 매우 많고 그 의미를 확정하기 어렵다는 한계를 확인했습니다. 프로젝트 주제를 가격 예측으로 변경했습니다.
2. 데이터 전처리와 탐색적 분석을 수행하고 여러 회귀 알고리즘의 성능을 비교했습니다.
3. RandomForest와 ExtraTrees를 포함한 모델의 하이퍼파라미터를 조정했습니다.
4. 태그, 개발사, 배급사, 소유자 추정 범위, 리뷰, 동시 접속자, 플레이타임 등 2024년 데이터의 특성을 분석하고 확장 입력 변수를 실험했습니다.
5. 2025년 가격 수준을 직접 예측하는 방식과 2024년 가격 대비 변화량을 예측하는 방식을 비교했습니다.
6. 기존 입력 RandomForest와 확장 입력 가격 변화량 ExtraTrees의 가격 예측을 50:50으로 결합했습니다.

### 미래 정보 누출 방지

- 모델 입력은 2024년 5월 데이터에 한정합니다. 2025년 데이터에서는 AppID로 행을 결합하고 목표인 가격만 가져오며, 다른 2025년 열은 입력 변수로 사용하지 않습니다.
- `appid`, `name`, 2025년 가격 및 가격 변화량은 모델 입력에서 제외합니다.
- 5-fold 교차검증에서는 범주 인코더와 결측값 대체기 등 학습형 전처리기를 각 fold의 학습 데이터에만 적합(fit)합니다.
- 최종 모델은 기존 학습 데이터 50,732개로 학습했고, 저장된 모델을 CLI에서 다시 학습하지 않습니다.

## 최종 모델 성능

성능 값은 [`final_ensemble_metrics.json`](final_ensemble_metrics.json)과 [`final_ensemble_result.txt`](final_ensemble_result.txt)에 기록된 값입니다. 아래 holdout 비교는 모두 실제 가격 단위로 계산했습니다. 다만 원본의 가격 단위, 통화, 연도별 가격 정의가 동일한지는 확인되지 않았습니다.

| 모델 | 기존 holdout R² | MAE | RMSE |
|---|---:|---:|---:|
| Persistence Baseline (2024년 가격을 그대로 예측) | 0.571139 | 1.411032 | 8.171405 |
| 기존 입력 RandomForest | 0.723513 | 1.709650 | 6.561089 |
| RandomForest + 가격 변화량 ExtraTrees (50:50) | 0.751233 | 1.651856 | 6.223501 |

최종 앙상블의 **5-fold 교차검증 평균 R²는 0.812280**으로 0.80 이상이지만, **기존 holdout R²는 0.751233**으로 0.80 미만입니다. R²는 설명력 지표이며 예측 정확도 백분율이 아닙니다. 예를 들어 R² 0.81을 “정확도 81%”로 해석할 수 없습니다.

교차검증 결과에서 앙상블 비중을 선택하고 같은 결과로 성능을 보고했으므로 CV 점수에는 모델 선택에 따른 낙관적 편향이 있을 수 있습니다. 기존 holdout도 앞선 실험에서 이미 평가된 자료이며 새로운 독립 시험 데이터가 아닙니다. 따라서 이 결과를 새로운 독립 데이터에 대한 성능으로 해석해서는 안 됩니다.

## 설치 및 실행 (Windows PowerShell)

### 1. 저장소 복제 및 가상환경 생성

```powershell
git clone https://github.com/woojihyo/playworth.git
cd playworth
py -3.14 -m venv .venv
```

### 2. 의존성 설치

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

프로젝트에서 직접 사용하는 외부 라이브러리와 이 환경에서 확인한 버전은 [`requirements.txt`](requirements.txt)에 고정되어 있습니다.

| 라이브러리 | 확인한 버전 | 용도 |
|---|---:|---|
| NumPy | 2.5.5 | 수치 연산 및 특성 처리 |
| pandas | 3.1.1 | CSV 데이터 처리 |
| scikit-learn | 1.9.1 | 전처리 및 회귀 모델 |
| joblib | 1.6.0 | 저장된 모델 로드·저장 |
| Matplotlib | 3.11.2 | 개발 환경 점검 스크립트 |
| seaborn | 0.13.2 | 개발 환경 점검 스크립트 |

### 3. 데이터 파일 배치

Kaggle에서 위의 두 CSV를 내려받고 프로젝트 루트 아래 `dataset` 폴더에 다음 이름으로 둡니다.

```powershell
New-Item -ItemType Directory -Force dataset
```

```text
playworth\
└── dataset\
    ├── games_may2024_cleaned.csv
    └── games_march2025_cleaned.csv
```

`dataset`은 Git에서 제외되므로 clone만으로 원본 CSV가 생기지 않습니다. 서비스 실행에는 2024년 CSV가 필요하며, 2025년 CSV는 분석·학습 재현용입니다.

### 4. CLI 실행

```powershell
.\.venv\Scripts\python.exe app.py
```

저장된 `models/price_ensemble_model.joblib`을 불러오므로 일반 프로그램 실행 시 모델을 다시 학습할 필요는 없습니다.

### 5. 자동 테스트 실행

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

테스트에는 저장 모델을 사용한 게임 검색·예측 확인이 포함되어 있으므로 2024년 CSV도 먼저 배치해야 합니다.

## 프로젝트 구조

```text
playworth/
├── app.py                         # 한국어 CLI 메뉴와 사용자 입력·출력
├── price_service.py               # 모델 로드, 게임 검색, 가격 예측
├── value_service.py               # 시간당 비용 계산 및 가성비 비교
├── wishlist_service.py            # 위시리스트, 예산 검증, 구매 조합 추천
├── price_features.py              # 기존 가격 모델의 입력 전처리
├── expanded_price_features.py     # 확장 특성 및 fold별 인코더·결측값 처리
├── ensemble_model.py              # RandomForest와 변화량 ExtraTrees 앙상블
├── train_price.py                 # 초기 가격 모델 비교 실험
├── tune_price.py                  # 가격 모델 하이퍼파라미터 튜닝
├── refine_price.py                # 모델 정제 및 추가 실험
├── expanded_analysis.py           # 확장 변수·품질·상관 분석
├── expanded_best_params.json      # 확장 모델 비교 설정 및 결과 요약
├── expanded_training_result.txt   # 확장 모델 교차검증 결과
├── expanded_model_comparison.csv  # 확장 모델·fold별 비교 지표
├── train_expanded_price.py        # 확장 입력 모델 교차검증
├── ensemble_price.py              # 구성 모델 예측 결합 실험
├── ensemble_best_params.json      # 선택한 앙상블 비중과 하이퍼파라미터
├── ensemble_comparison.csv        # 앙상블 비중별 교차검증 비교
├── ensemble_result.txt            # 앙상블 비중 교차검증 결과
├── train_final_ensemble.py        # 고정 설정 최종 학습·평가·저장
├── verify_price_model.py          # 기존 가격 모델 검증 도구
├── final_ensemble_metrics.json    # 앙상블 성능, 데이터 분할 및 입력 열 기록
├── expanded_analysis_result.txt   # 확장 데이터 분석 보고서
├── expanded_feature_summary.csv  # 변수별 데이터 품질 요약
├── expanded_feature_correlations.csv # 가격 목표와 변수의 상관 분석
├── final_ensemble_result.txt      # 최종 모델 평가·저장 검증 결과
├── models/
│   ├── price_ensemble_model.joblib # 서비스 기본 앙상블 모델
│   ├── price_model.joblib          # 기존 RandomForest 모델
│   └── price_model_metadata.json   # 기존 모델 메타데이터
├── tests/
│   ├── test_playworth.py           # CLI 및 통합 동작 테스트
│   ├── test_value_service.py       # 가성비 계산 테스트
│   └── test_wishlist_service.py    # 위시리스트·구매 조합 테스트
├── test.py                         # 개발 라이브러리 설치·버전 확인
└── requirements.txt                # Python 외부 라이브러리 버전
```

Git 커밋 기록의 주요 단계는 `ce94502` 최초 데이터 분석, `45292c2` 기능 1, `a15368d` 기능 2, `7a07968` 기능 3, `c9edf57` 검색·자동 테스트 보완, `2b30896` 앙상블 모델 통합 순서입니다.

## 한계 및 주의사항

- 이 프로그램은 2024년 5월 정보를 바탕으로 2025년 3월 데이터 스냅샷의 가격을 예측하는 연구용 프로젝트입니다. 실시간 Steam 가격이나 실제 할인 일정을 예측하지 않습니다.
- CSV의 가격 단위와 통화, 그리고 연도별 가격 정의가 동일한지는 확인되지 않았습니다. 임의로 달러나 원화로 해석하지 마세요.
- 가성비 계산은 사용자가 입력한 예상 플레이타임에 의존하며, 재미·완성도·만족도를 예측하지 않습니다.
- 구매 조합 추천은 모든 게임의 우선순위가 동일하다고 가정하며 개인의 선호도를 반영하지 않습니다.
- 성능은 기존 데이터 분할과 실험 절차에 한정됩니다. 기존 holdout은 독립적인 신규 시험 세트가 아닙니다.
