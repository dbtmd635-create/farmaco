<div align="center">

<img src="assets/readme/01_cover.jpg" alt="FarmPAGO 팜파고 표지" width="100%">

# FarmPAGO (팜파고)

**농진청 매뉴얼을 대신 읽고, 우리 온실 날씨에 맞춰 오늘 할 일과 키우는 방법을 알려 주는 AI**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-Function%20Calling-412991?logo=openai&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-MLP-D00000?logo=keras&logoColor=white)

SK쉴더스 루키즈 AI 모듈프로젝트(1) · 5조 발전하조 · 2026.11.27 ~ 12.03

</div>

---

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| **문⁠제** | 한파 예보가 나와도 온실 안이 몇 도까지 떨어질지, 오늘 무엇을 해야 하는지는 농부가 직접 판단해야 한다. 매뉴얼은 작물마다 수백 쪽이다. |
| **해⁠결** | 바깥 날씨로 온실 안 온도를 예측하고, 농진청 매뉴얼의 적정 온도와 비교해 오늘 할 일을 근거와 함께 알려 준다. |
| **결⁠과** | 처음 보는 농가 기준 **R² 0.79 · 평균 오차 약 2℃**, 7개 모델 15번 비교, AI 도구 5개 |

<img src="assets/readme/02_service.png" alt="팜파고 서비스 4단계" width="100%">

## 주요 기능

| 기능 | 설명 |
|---|---|
| **온⁠실 예⁠보** | 작물과 내일 날씨(직접 입력 또는 AI 자동 검색)로 새벽·한낮 온실 온도, 위험 등급, 시간대별 할 일을 리포트로 보여 주고 PDF로 저장한다. |
| **A⁠I 상⁠담** | 자유롭게 물으면 AI가 필요한 도구만 골라 부르고, 농진청 매뉴얼 출처와 함께 답한다. |
| **이⁠상 탐⁠지** | 온실 습도·CO2가 평소 농가 패턴에서 벗어났는지 진단한다. 오이·방울토마토·완숙토마토·딸기·파프리카 5개 작물 지원. |

## 실제 화면

<img src="assets/readme/08_app_home.png" alt="홈 화면: 작물 선택" width="100%">

<table>
<tr>
<td width="50%"><b>온실 예보 리포트</b><br>방울토마토 · 내일 -3~8℃ · 맑음<br><img src="assets/readme/09_app_report.png" alt="온실 예보 리포트: 결론, 온도계, 시간대별 할 일"></td>
<td width="50%"><b>예측 근거</b><br>평소 평균에서 바깥 온도·햇빛·바람이 몇 도씩 바꿨는지<br><img src="assets/readme/11_app_explain.png" alt="위험도 계기판과 예측 근거 워터폴 차트"></td>
</tr>
</table>

<img src="assets/readme/10_app_chat.png" alt="AI 상담: 예보 리포트를 연결해 답하고, 사용한 도구와 매뉴얼 출처 표시" width="100%">

AI 상담: 예보 리포트를 연결해 답하고, 사용한 도구와 매뉴얼 출처(`농업기술길잡이107_오이.pdf`)를 함께 보여 준다.

## 시스템 구조

### ① 미리 준비

<img src="assets/readme/03_prepare.png" alt="미리 준비: 온도 예측 모델과 매뉴얼 벡터 저장" width="100%">

### ② 질문할 때: AI가 도구를 골라 부르고, 숫자는 도구가 낸다

<img src="assets/readme/04_agent.png" alt="Function Calling 도구 5개" width="100%">

```mermaid
flowchart LR
    U["농부<br/>작물 · 질문"] --> S["Streamlit 화면"]
    S --> A["OpenAI 에이전트<br/>Function Calling"]
    A --> W["웹 검색<br/>내일 날씨"]
    A --> T["온도 예측<br/>단조 제약 랜덤포레스트"]
    A --> F["파일 검색<br/>농진청 매뉴얼 PDF 4권"]
    A --> C["비교 함수<br/>예측 vs 적정 온도"]
    A --> D["이상 탐지<br/>IsolationForest"]
    W & T & F & C & D --> R["오늘 할 일 + 근거<br/>리포트 · PDF · 상담 답변"]
```

| 도구 | 하는 일 | 구현 |
|---|---|---|
| `web_search` | 내일 날씨 예보 찾기 | OpenAI 내장 도구 |
| `predict_inside_temp` | 바깥 날씨 → 온실 안 온도 예측 | `tools.py` · 랜덤포레스트 + 단조 제약 |
| `file_search` | 고른 작물의 매뉴얼에서 적정 기준 찾기 | `build_vector_store.py` · 작물 이름표로 같은 작물만 검색 |
| `compare_to_optimal` | 예측 온도와 적정 온도 차이 계산 | `tools.py` · 숫자 비교는 AI가 아니라 코드가 함 |
| `detect_anomaly` | 습도·CO2가 평소와 다른지 진단 | `tools.py` · 작물별 IsolationForest |

**AI 규칙**: 온실 온도는 반드시 모델로 예측(건너뛰면 코드가 다시 요청), 기준은 고른 작물 매뉴얼에서만, 날씨가 확인 안 되면 지어내지 않고 직접 입력 요청.

<img src="assets/readme/07_rag.png" alt="매뉴얼 검색(RAG)으로 근거를 찾아 답변" width="100%">

## 모델

7개 모델을 **학습에 쓰지 않은 농가**로 15번(농가 5겹 × 3회) 시험했다. `python repeat_cv.py` → `model/repeat_cv_results.json`

| 모델 | R² 평균 | MAE | 서비스 모델보다 나은 횟수 |
|---|---|---|---|
| MLP (Keras · 단조 제약) | 0.802 | 2.06℃ | 14/15 |
| MLP (Keras) | 0.798 | 2.08℃ | 12/15 |
| 랜덤포레스트 | 0.792 | 2.11℃ | 9/15 |
| **랜덤포레스트 + 단조 제약 (서비스)** | **0.790** | **2.11℃** | 기준 |
| KNN | 0.776 | 2.20℃ | 2/15 |
| MLP (scikit-learn) | 0.757 | 2.16℃ | 9/15 |
| 선형회귀 | 0.735 | 2.51℃ | 0/15 |

<img src="assets/readme/06_choice.png" alt="서비스 모델 선택 이유" width="100%">

**랜덤포레스트 + 단조 제약을 고른 이유**
- **차이가 작다**: Keras 단조 MLP가 꾸준히 조금 더 좋았지만, 차이는 R² 0.013 · 평균 오차 0.05℃ 수준이다.
- **추울 때 거꾸로 예측하지 않는다**: 규칙 없는 모델은 바깥이 더 추운데 온실을 더 따뜻하게 예측하는 역전이 있었다. `monotonic_cst`로 바깥 기온에만 "추워지면 예측도 내려간다"는 규칙을 걸었다.
- **이유를 보여 줄 수 있다**: 트리 경로 기여도 분해로 "바깥 기온 때문에 -3℃"처럼 예측 근거를 그래프로 보여 준다.
- **가볍게 돌아간다**: TensorFlow 없이 scikit-learn만으로 실행된다.

## 데이터

| 데이터 | 규모 | 쓴 곳 |
|---|---|---|
| 스마트팜 농가 수집 데이터 (공공데이터포털) | 41만 건 → 전처리 후 17.5만 건, 농가 36곳 | 온도 예측 모델 학습 |
| 딸기·파프리카 온실 센서 기록 | 15.5만 건 (딸기 21곳, 파프리카 5곳) | 이상 탐지 학습 |
| 지역·작물 센서 데이터 (전국 11개 시도) | 3.2만 건 | 다른 지역 데이터 추가 실험 |
| 농촌진흥청 농업기술길잡이 PDF | 오이·토마토·딸기·파프리카 4권 | 매뉴얼 검색(RAG) |

## 팀

데이터·화면, 딥러닝, AI 연결 세 팀으로 나눠 GitHub PR로 작업하고 합쳤다. (커밋 수는 `main` 기준, 병합 커밋 포함)

| 이름 | 한 일 |
|---|---|
| **임⁠경⁠호** ⁠·⁠ ⁠조⁠장<br><sub>데⁠이⁠터⁠·⁠화⁠면⁠ ⁠·⁠ ⁠커⁠밋⁠ ⁠3</sub> | OpenAI API 연결 테스트, AI 상담 화면 정리, 날씨 검색 정확도와 지역·날짜 검증, 일정 관리 |
| **이⁠유⁠승**<br><sub>데⁠이⁠터⁠·⁠화⁠면⁠ ⁠·⁠ ⁠커⁠밋⁠ ⁠4⁠6</sub> | 서비스 첫 구축, 한파 역전 수정, 화면 페이지 분리, 예보 리포트 PDF, 온도 계기판·시간대별 할 일, 작물 사진, 상담 사용 설명서, AI 예측 누락 방지 규칙, 딸기·파프리카 이상 탐지, PR 리뷰·병합 |
| **김⁠민⁠호**<br><sub>데⁠이⁠터⁠·⁠화⁠면</sub> | 기술 스택·데이터·전처리 정리 및 발표 |
| **엄⁠세⁠진**<br><sub>딥⁠러⁠닝⁠ ⁠·⁠ ⁠커⁠밋⁠ ⁠7</sub> | MLP 딥러닝 모델, 결측치 대체 실험, 매뉴얼 비교 흐름, 커스텀 툴 입력 검사, 결과 화면 "자세히 보기", PDF 미리보기 |
| **임⁠승⁠연**<br><sub>딥⁠러⁠닝</sub> | 예측 신뢰성 검증(밤 구분·농가 단위 검증) 정리 및 발표 |
| **이⁠채⁠원**<br><sub>A⁠I⁠ ⁠연⁠결</sub> | 계획 변경 사항과 한계·다음 단계 정리 및 발표 |
| **조⁠운⁠철**<br><sub>A⁠I⁠ ⁠연⁠결⁠ ⁠·⁠ ⁠커⁠밋⁠ ⁠1⁠2</sub> | 매뉴얼 검색(file_search) 강화, 농진청 PDF 4종 추가, 보안 방어와 자동 테스트, 전처리 전후 비교 노트북, 날씨 검색 강화 |

### 개발 과정 (커밋 기록 기준)

| 날짜 | 한 일 |
|---|---|
| 11/27 | 주제 선정, 데이터 확보, 기획 |
| 11/28 | 첫 커밋: 온실 온도 예측 서비스, 한파 역전 수정, 화면 분리, 리포트 PDF |
| 11/29 | 농진청 매뉴얼 PDF와 매뉴얼 검색, 보안 방어, 자동 테스트 |
| 11/30 | OpenAI API 연결, MLP 딥러닝·결측치 실험, 딸기·파프리카 매뉴얼 추가 |
| 12/01 | PR 15건 병합: 결과 화면 정리, 상담 사용 설명서, 작물 사진, 계기판·할 일 |
| 12/02 | AI 예측 누락 방지, 날씨 검색 정확도 개선 |
| 12/03 | 최종 발표 |
| 12/04 | 딸기·파프리카 이상 탐지 커밋, README 정리 |

## 한계와 다음 단계

| 한계 | 다음 단계 |
|---|---|
| 한 번 내려받은 정적 CSV만 사용, 날짜·시간 정보 없음 | 기상청 단기예보 API, 실시간 온실 센서 연결, 주기적 재학습 |
| 온도 예측은 3작물만 (딸기·파프리카는 바깥 날씨 기록 없음) | 바깥 날씨가 함께 기록된 데이터 확보, 지원 작물 확대 |
| 학습 농가가 난방하는 농가 쪽으로 치우쳤을 수 있음 | 농가별 온실 구조·난방 환경을 반영한 맞춤 보정 |
| 학습에 없던 극한 기온은 예측이 어려움 | 겨울(12~2월) 구간 따로 검증, 한파 기록 추가 |
| 실제 농가에서 써 보지 못함 | 실제 농가 시범 사용 |

## 실행 방법

```bash
pip install -r requirements.txt
cp .env.example .env            # OPENAI_API_KEY 입력
streamlit run app.py
```
API 키가 없어도 **직접 입력 예보와 리포트**는 동작한다.

<details>
<summary><b>모델 다시 학습 · 매뉴얼 벡터 저장소 만들기</b></summary>

```bash
python train_models.py          # 온도 예측 + 이상 탐지(오이·토마토) 학습. pkl은 scikit-learn 1.9.1로 저장됨
python train_diag_anomaly.py    # 위 실행 뒤 딸기·파프리카 이상 탐지 추가
python build_vector_store.py    # docs/ PDF → 벡터 저장소, 출력된 VECTOR_STORE_ID를 .env에 입력
python repeat_cv.py             # 7개 모델 15번 비교 (Keras는 requirements-keras.txt 필요)
python tests/test_agent_tools.py   # 에이전트·도구 자동 검증
python tests/test_custom_tools.py  # 커스텀 툴 검증
```
</details>

<details>
<summary><b>폴더 구조</b></summary>

```
farmaco/
├── app.py                    # Streamlit 진입 파일 (상단 메뉴 · 공통 스타일)
├── app_pages/                # home(홈) · forecast(온실 예보) · chat(AI 상담)
├── ui_common.py              # 화면 공통 함수 (리포트 차트, 헬퍼)
├── tools.py                  # ML 커스텀 툴 + JSON Schema
├── agent.py                  # Responses API Function Calling 루프 (web_search, file_search)
├── advice.py                 # 시간대별 할 일 생성
├── pdf_report.py             # 예보 리포트 A4 PDF 생성
├── build_vector_store.py     # 재배 매뉴얼 → 벡터 저장소 (작물 이름표)
├── train_models.py           # 전처리 + 온도 예측·이상 탐지 학습
├── train_diag_anomaly.py     # 딸기·파프리카 이상 탐지 추가
├── compare_models.py         # 5개 모델 비교 (MAE/RMSE/R²)
├── keras_model.py            # Keras MLP
├── keras_mono_model.py       # 단조 제약 Keras MLP
├── repeat_cv.py              # 7개 모델 15번 반복 비교
├── mlp_model.py · impute_missing.py · feature_experiment.py · wind_flag_experiment.py  # 추가 실험
├── prepare_diag_data.py · prepare_region_data.py   # 추가 데이터 정리
├── data/                     # smartfarm.csv · diag_extra.csv · region_2025_winter.csv · sample_series.csv
├── docs/                     # 농촌진흥청 농업기술길잡이 PDF 4종
├── model/                    # 학습된 모델(.pkl/.keras) + meta.json + 비교 결과
├── notebook/                 # 01 데이터 정리 · 02 ML 모델 비교 · 03 전처리 전후 비교
├── report/                   # 기술 정리 PDF + 그래프
├── tests/                    # 자동 검증 테스트
└── assets/                   # 로고 · 작물 사진 · README 그림
```
</details>

<details>
<summary><b>문제 해결 기록</b></summary>

| 문제 | 원인 | 해결 |
|---|---|---|
| CSV 한글 깨짐 | 공공데이터는 cp949 인코딩 | `read_csv(encoding='cp949')` |
| `정제_값`, `측정_값` 의미 불명확 | 컬럼명이 측정 항목이 아님 | 상관분석·값 범위로 외부온도/풍향 판단 |
| 날짜 컬럼 없음 | 원본에 시간 정보 미포함 | 일사량 자기상관으로 1시간 간격 확인, 햇빛 0을 밤으로 구분 |
| 결측치 과다 | 농가별 센서 구성 차이 | 결측 56~90% 컬럼 삭제, 나머지는 결측 행 제외 |
| 농가_ID 중복 | 지역마다 ID 재사용 | `시군+품목+농가_ID`로 농가 키 생성 |
| 성능이 부풀려짐 (R² 0.86) | 시계열 무작위 분할 → 인접 시간 누수 | 농가 단위 분할 + 농가 5겹 교차검증 |
| 한파일수록 예측이 높아지는 역전 | 영하 10℃ 이하 밤 기록이 적음 | 외부온도 단조 제약, 영하 10℃ 이하는 경고 표시 |
| 새벽 등급이 거의 항상 '위험' | 낮·밤을 합친 분포와 비교 | 새벽 예측은 실제 농가 밤 기록 분포로 판정 |
| 예측 근거 설명 부족 | 랜덤포레스트는 블랙박스 | 트리 경로 기여도 분해로 워터폴 차트 |
| AI가 숫자를 지어냄 | 모델·매뉴얼을 건너뛰고 답함 | 예측 누락 시 재요청, 매뉴얼 근거만 사용, 비교는 코드가 계산 |
| 다른 작물 매뉴얼 숫자가 섞임 | 매뉴얼 전체에서 검색 | 작물 이름표로 같은 작물만 검색 |
</details>

## 출처
- 스마트팜 농가 수집 데이터: 경기도_스마트팜 농가 수집 데이터 (공공데이터포털 data.go.kr/data/15154538, 이용허락범위 제한 없음)
- 재배 매뉴얼: 농촌진흥청 농업기술길잡이 (오이 107 · 토마토 106 · 딸기 040 · 파프리카 124)
- 작물 사진 5장: Wikimedia Commons (CC BY 3.0 · CC BY-SA 3.0/4.0 · CC0 · 퍼블릭 도메인). 저작자와 원본 링크는 [assets/crops/CREDITS.md](assets/crops/CREDITS.md)
