"""
FarmPAGO(팜파고) - 딸기·파프리카 이상 환경 탐지 모델 추가 학습
실행: python train_diag_anomaly.py   (train_models.py 실행 후)
입력: data/diag_extra.csv  (prepare_diag_data.py 결과: 딸기·파프리카 스마트팜 26곳의 온실 안 센서 기록)
결과: model/anomaly_models.pkl 에 딸기·파프리카 모델 추가, model/meta.json 에 diag_crops · diag_stats 추가

- 바깥 기상 기록이 없어 온도 예측에는 쓸 수 없고, 온실 안 온도·습도·CO2만으로 하는 '지금 환경 진단'에만 쓴다.
- 오이·토마토 모델과 온도 예측 모델은 건드리지 않는다 (같은 파일에 작물 키만 추가).
- 학습 방법은 train_models.py 의 오이·토마토 이상 탐지와 같음 (IsolationForest, contamination 0.05).
"""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest

DATA_PATH = 'data/diag_extra.csv'
DIAG_CROPS = ['딸기', '파프리카']
ENV_COLS = ['온도_내부', '상대습도_내부', '잔존CO2']

df = pd.read_csv(DATA_PATH)
print('딸기·파프리카 진단 데이터:', df.shape)

anomaly_models = joblib.load('model/anomaly_models.pkl')
with open('model/meta.json', encoding='utf-8') as f:
    meta = json.load(f)

meta['diag_crops'] = DIAG_CROPS
meta.setdefault('diag_stats', {})
for crop in DIAG_CROPS:
    env = df[df['품목'] == crop][ENV_COLS].dropna()
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso.fit(env)
    anomaly_models[crop] = iso
    # 평소 범위(하위 5% ~ 상위 95%): detect_anomaly 가 '낮음/높음' 설명에 사용
    stats = {}
    for col in ENV_COLS:
        s = env[col]
        stats[col] = {f'p{p}': round(float(np.percentile(s, p)), 1) for p in (5, 25, 50, 75, 95)}
        stats[col]['mean'] = round(float(s.mean()), 1)
    stats['farms'] = int(df.loc[df['품목'] == crop, '농가'].nunique())
    stats['rows'] = int(len(env))
    meta['diag_stats'][crop] = stats
    # 학습 범위(양 끝 0.1% 제외): 범위 밖 입력은 경고
    meta['train_range']['anomaly'][crop] = {c: [round(float(env[c].quantile(0.001)), 1), round(float(env[c].quantile(0.999)), 1)]
                                           for c in ENV_COLS}
    print(f'[이상탐지 모델] {crop}: 학습 {len(env):,}행 · 농가 {stats["farms"]}곳')

joblib.dump(anomaly_models, 'model/anomaly_models.pkl', compress=3)
with open('model/meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print('저장 완료: model/anomaly_models.pkl (작물', list(anomaly_models), '), model/meta.json')
