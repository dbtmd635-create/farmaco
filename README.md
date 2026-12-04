# FarmPAGO (팜파고)
**AI 기반 경기도 스마트팜 재배 환경 예측 및 이상 징후 조기 탐지 시스템**

경기도 스마트팜 농가(오이·토마토 53곳, 그중 외부 기상 센서가 있는 36곳으로 온도 모델 학습)의 실측 센서 데이터로 학습한 머신러닝 모델을, OpenAI 에이전트가 Function Calling으로 호출합니다.

## 폴더 구조
```
farmaco/
├── data/smartfarm.csv        # 원본: 경기도_스마트팜 농가 수집 데이터 (공공데이터포털)
├── data/sample_series.csv    # 홈 화면 그래프용 실제 농가 7일 기록 (train_models.py가 생성)
├── data/diag_extra.csv       # 딸기·파프리카 이상 환경 진단 모델 학습 데이터 (train_diag_anomaly.py)
├── data/region_2025_winter.csv # 타 지역 2025년 1~3월 기록 (impute_missing.py 실험 D에서만 사용)
├── docs/                     # file_search용 농촌진흥청 농업기술길잡이 PDF 4종 (토마토·오이·딸기·파프리카, 작물 태그가 있으면 질문 작물로 필터링)
├── model/                    # 학습된 모델(.pkl) + 리포트용 통계(meta.json) + 비교 결과
├── train_models.py           # 전처리 + 모델 2개 학습 + 저장
├── train_diag_anomaly.py     # 딸기·파프리카 이상 탐지 모델 추가 (온실 안 센서만 있어 진단에만 사용)
├── compare_models.py         # 온도 예측 모델 비교 (선형회귀·KNN·MLP 딥러닝·랜덤포레스트·단조 제약, MAE/RMSE/R²)
├── feature_experiment.py     # 입력 특성 추가 실험 (강우감지·시군·시간 특성)
├── mlp_model.py              # MLP 추가 실험 (은닉층 크기 후보·한파 방향성), 비교표는 compare_models.py 기준
├── impute_missing.py         # 결측치 대체 실험 (짧은 공백 보간·풍속 중앙값·타 지역 데이터 추가)
├── preprocess_report.py      # 전처리 전·후 행·결측률 비교표 생성
├── make_impute_report.py     # 결측치 대체 실험 1쪽 PDF 보고서 생성
├── notebook/01_데이터정리.ipynb        # 컬럼 의미·시간 간격·결측 확인 → 전처리 근거
├── notebook/02_ML모델비교.ipynb        # ML 모델 비교 + 그래프
├── notebook/03_전처리전후_모델비교.ipynb # 3종 CSV 전처리 전·후 공정 비교 및 그래프 생성
├── tools.py                  # ML 커스텀 툴 + JSON Schema
├── agent.py                  # Responses API Function Calling 루프 (web_search, file_search)
├── build_vector_store.py     # 재배 매뉴얼 → 벡터스토어 생성
├── test_api.py               # OpenAI Responses API 단독 연결 테스트
├── tests/test_agent_tools.py # 에이전트·커스텀 툴·file_search·PDF·모델 비교 14종 자동 검증 테스트
├── report/                   # 기술 정리 PDF + 전처리 전·후 비교 그래프(figures/)
├── pdf_report.py             # 예보 리포트 A4 PDF 생성 (reportlab + matplotlib)
├── app.py                    # Streamlit 진입 파일 (상단 메뉴 · 공통 스타일 · 푸터)
├── ui_common.py              # 화면 공통 함수 (리포트 차트, 모델 비교 로드, 헬퍼)
├── app_pages/                # 페이지: home(홈) · forecast(온실 예보) · chat(AI 상담)
└── assets/logo.svg           # 로고 (누르면 홈으로 이동)
```

## 실행 순서
```bash
pip install -r requirements.txt
python train_models.py          # (선택) 모델 다시 학습. pkl은 scikit-learn 1.9.1로 저장됨
python train_diag_anomaly.py    # (선택) 위 실행 뒤 딸기·파프리카 진단 모델 추가
cp .env.example .env            # OPENAI_API_KEY 입력
# (선택) docs/ 에 PDF 넣고 → python build_vector_store.py → 출력된 VECTOR_STORE_ID 를 .env 에 입력
streamlit run app.py
```
API 키가 없어도 **직접 입력 예보와 리포트**는 동작합니다.

## 요구사항 대응
| 요구사항 | 구현 위치 |
|---|---|
| OpenAI API | `agent.py` `client.responses.create()` |
| web_search | `agent.py` `get_tools()` → 내일 날씨 예보 검색 |
| file_search | `agent.py` `get_tools()` + `build_vector_store.py` + `app_pages/forecast.py` → `docs/` 농촌진흥청 농업기술길잡이 4종(토마토·오이·딸기·파프리카) · 작물 태그(`build_vector_store.py --tag-only`)가 있으면 질문 작물로 검색 필터링 · 위험 상황별 매뉴얼 대응 연결 |
| ML 모델 커스텀 툴 | `tools.py` `predict_inside_temp`(RandomForest 회귀), `detect_anomaly`(IsolationForest) |
| Streamlit UI | `app.py` 상단 메뉴 + `app_pages/` 홈 · 온실 예보 · AI 상담 |

## 모델 성능
`python compare_models.py` → `model/compare_results.json` (온도 예측용 175,237행 · 농가 36곳, 평가 농가 9곳)

| 모델 | 무작위 분할 R² | 농가 단위 R² | 농가 단위 MAE | 농가 단위 RMSE | 농가 5겹 교차검증 R² |
|---|---|---|---|---|---|
| 선형회귀 (기준선) | 0.756 | 0.719 | 2.28℃ | 3.08℃ | 0.732 ± 0.051 |
| KNN (k=10, 스케일링) | 0.839 | 0.763 | 1.96℃ | 2.82℃ | 0.776 ± 0.041 |
| MLP (딥러닝, 64-32, 스케일링) | 0.840 | 0.775 | 1.88℃ | 2.75℃ | 0.789 ± 0.060 |
| 랜덤포레스트 | 0.860 | 0.766 | 1.90℃ | 2.81℃ | 0.790 ± 0.041 |
| **랜덤포레스트 + 단조 제약 (서비스 사용)** | 0.830 | 0.758 | 1.95℃ | 2.86℃ | **0.793 ± 0.031** |

- 최종 선정 근거: 딥러닝(MLP) 포함 5종 비교 결과, **랜덤포레스트 + 단조 제약**이 농가 5겹 교차검증 평균 R² 최고(`0.793`)·편차 최소(`±0.031`)이며 한파 역전 방지(`monotonic_cst`) 및 워터폴 기여도 분해(설명 가능성)를 함께 충족
- 단조 제약: 외부온도가 오르면 예측 내부온도가 내려가지 않도록 강제 (`monotonic_cst`, 외부온도에만 적용)
- 이상 탐지: 작물별 IsolationForest (contamination 5%)

## 시연 시나리오
1. 직접 입력: 오이 / 기온 -5~6℃ / 맑음 → 새벽 '주의' 리포트 + 온실 페르소나
2. AI 자동 예보: 지역 "평택", 방울토마토 → 웹 검색 → 툴 2회 호출 → 리포트 + 도구 호출 로그
3. AI 상담: "지금 습도 95%, CO2 900인데 괜찮아?" → detect_anomaly 호출

## 수행일지용 문제해결 기록
| 문제 | 원인 | 해결 |
|---|---|---|
| CSV 한글 깨짐 / UnicodeDecodeError | 공공데이터는 cp949 인코딩 | `read_csv(encoding='cp949')` |
| `정제_값`, `측정_값` 의미 불명확 | 컬럼명이 측정 항목이 아님 | 상관분석(내부온도와 0.77)·값 범위(0~359)로 외부온도/풍향 판단 후 이름 변경 |
| 날짜 컬럼 없음 | 원본에 시간 정보 미포함 | 일사량 자기상관(24행 주기)으로 1시간 간격 확인, 외부조건→내부온도 관계만 학습 |
| 결측치 과다 | 농가별 센서 구성 차이 | 결측 56~90% 컬럼 삭제, 나머지는 결측 행 제외 |
| 농가_ID 중복 | 지역마다 ID 재사용 | `시군+품목+농가_ID` 로 농가 키 생성 |
| 정제_여부 4 이상값 | 외부온도 결측 69%, 평균 0.9℃ | 해당 그룹 제외 |
| 성능이 부풀려짐 (R² 0.86) | 시계열을 무작위 분할 → 인접 시간 누수 | 농가 단위 분할(0.77) + 농가 5겹 교차검증 |
| 한파일수록 예측이 높아지는 역전 (-15℃ 12.8℃ > -5℃ 9.0℃) | 영하 10℃ 이하 밤 기록이 436행뿐이라 모델이 잘못 학습 | 외부온도 단조 제약 → 5겹 R² 0.790 → 0.793, 영하 10℃ 이하는 "실제로 더 낮을 수 있음" 경고 |
| 새벽 등급이 거의 항상 '위험' | 낮·밤을 합친 분포와 비교 | 새벽 예측은 실제 농가 **밤 기록** 분포로 등급 판정 |
| 모니터링 샘플에 두 농가가 섞임 | 샘플 자를 때 농가가 아니라 작물 전체 범위로 자름 | 같은 농가·원본에서 이어진 168행만 선택 |
| 예측 근거 설명 부족 | RandomForest는 블랙박스 | 트리 경로 기여도 분해로 워터폴 차트 구현 |

## 한계
- 난방기·보온 설정 정보가 없어 **평균적인 경기도 스마트팜 운영 기준** 예측입니다.
- 영하 10℃ 이하는 학습 기록이 적어 예측이 실제보다 덜 떨어질 수 있습니다.
- 이상값(센서 튐) 제거는 아직 하지 않았습니다.
- 경기도 데이터만 사용했습니다.

## 데이터 출처
- 경기도_스마트팜 농가 수집 데이터 (공공데이터포털 data.go.kr/data/15154538, 이용허락범위 제한 없음)
- 작물 사진 5장: Wikimedia Commons (CC BY 3.0 · CC BY-SA 3.0/4.0 · CC0 · 퍼블릭 도메인). 저작자와 원본 링크는 [assets/crops/CREDITS.md](assets/crops/CREDITS.md)
