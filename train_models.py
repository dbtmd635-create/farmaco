"""
FarmPAGO(팜파고) - 데이터 전처리 + 모델 학습 스크립트
실행: python train_models.py
결과: model/temp_model.pkl, model/anomaly_models.pkl, model/meta.json, data/sample_series.csv
"""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.metrics import r2_score, mean_absolute_error

DATA_PATH = 'data/smartfarm.csv'
CROPS = ['오이', '방울토마토', '완숙토마토']
FEATURES = ['외부온도', '일사량_외부', '풍속_외부']
ENV_COLS = ['온도_내부', '상대습도_내부', '잔존CO2']

# ─────────────────────────────────────────
# 1. 데이터 불러오기 (공공데이터 CSV는 cp949 인코딩)
# ─────────────────────────────────────────
df = pd.read_csv(DATA_PATH, encoding='cp949')
print('원본 크기:', df.shape)

# ─────────────────────────────────────────
# 2. 전처리 (수행일지 '문제해결' 항목과 1:1 대응)
# ─────────────────────────────────────────
# 2-1. 컬럼 의미 정리: 정제_값 = 외부온도(내부온도와 상관 0.77), 측정_값 = 풍향(0~359)
df = df.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})

# 2-2. 결측이 너무 많은 컬럼 삭제 (누적일사량 90%, 토양온도 57%, 풍향 56%)
df = df.drop(columns=['누적일사량_외부', '토양온도', '풍향'])

# 2-3. 정제_여부 4 제외 (외부온도 결측 69%, 평균값 비정상)
df = df[df['정제_여부'] != 4]

# 2-4. 식용 작물만 사용 (국화 제외)
df = df[df['품목'].isin(CROPS)]

# 2-5. 농가_ID가 지역마다 중복 → 시군+품목+ID로 농가 키 생성
df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)
df = df.reset_index(drop=True)
print('전처리 후 크기:', df.shape, '/ 농가 수:', df['농가'].nunique())

# ─────────────────────────────────────────
# 3. 모델 ① 온실 내부 온도 예측 (회귀)
# ─────────────────────────────────────────
temp_df = df[['농가', '품목'] + FEATURES + ['온도_내부']].dropna()
X_all = pd.get_dummies(temp_df[['품목'] + FEATURES], columns=['품목'], dtype=int)
for c in CROPS:  # 작물 컬럼 순서 고정
    if f'품목_{c}' not in X_all:
        X_all[f'품목_{c}'] = 0
X_COLUMNS = FEATURES + [f'품목_{c}' for c in CROPS]
X_all = X_all[X_COLUMNS]
y_all = temp_df['온도_내부']

# 3-1. 농가 단위 분리: 학습에 안 쓴 농가로 평가 (시간 데이터 누수 방지)
farms = temp_df['농가'].unique()
rng = np.random.RandomState(42)
test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
is_test = temp_df['농가'].isin(test_farms)

# 단조 제약(monotonic_cst): "외부온도가 오르면 내부온도는 내려가지 않는다"는 상식을 모델에 강제 (수업 외 기법)
#   제약 없이 학습하면 기록이 적은 영하 10℃ 이하 밤 구간에서 -15℃가 -5℃보다 따뜻하게 예측되는 역전이 생겼음.
#   실제 기록은 추울수록 내부온도도 내려감. 일사량은 낮 환기 때문에 단조 관계가 아닐 수 있어 외부온도에만 건다.
#   순서: X_COLUMNS = [외부온도, 일사량, 풍속, 품목 3개] → 1=증가, 0=제약 없음
MONOTONIC = [1, 0, 0, 0, 0, 0]
model = RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42, monotonic_cst=MONOTONIC)
model.fit(X_all[~is_test], y_all[~is_test])
y_pred = model.predict(X_all[is_test])
r2 = r2_score(y_all[is_test], y_pred)
mae = mean_absolute_error(y_all[is_test], y_pred)
print(f'[내부온도 모델] 처음 보는 농가 {len(test_farms)}곳 기준  R2={r2:.3f}  MAE={mae:.2f}℃')

# 3-2. 평가 후 전체 데이터로 다시 학습해서 저장
model.fit(X_all, y_all)
joblib.dump(model, 'model/temp_model.pkl', compress=3)

# ─────────────────────────────────────────
# 4. 모델 ② 이상 환경 탐지 (비지도, IsolationForest) - 작물별
# ─────────────────────────────────────────
anomaly_models = {}
for crop in CROPS:
    env = df[df['품목'] == crop][ENV_COLS].dropna()
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
    iso.fit(env)
    anomaly_models[crop] = iso
    print(f'[이상탐지 모델] {crop}: 학습 {len(env):,}행')
joblib.dump(anomaly_models, 'model/anomaly_models.pkl', compress=3)

# ─────────────────────────────────────────
# 5. 리포트용 통계 저장 (실제 농가 분포 = 비교 기준)
# ─────────────────────────────────────────
meta = {
    'crops': CROPS,
    'features': FEATURES,
    'x_columns': X_COLUMNS,
    'metrics': {'r2': round(r2, 3), 'mae': round(mae, 2),
                'test_farms': len(test_farms), 'total_farms': int(len(farms)),
                'train_rows': int(len(temp_df))},
    # 영하 10℃ 이하 밤 기록 수 (데이터가 적은 구간 경고 문구에 사용)
    'low_temp_night_rows': int(((temp_df['외부온도'] <= -10) & (temp_df['일사량_외부'] == 0)).sum()),
    'feature_importance': dict(zip(X_COLUMNS, model.feature_importances_.round(4).tolist())),
    # 학습 데이터 범위 (양 끝 0.1% 극단값 제외): 이 범위를 벗어난 입력은 모델이 본 적 없는 값 → tools.py가 경고
    'train_range': {
        'temp_model': {c: [round(float(temp_df[c].quantile(0.001)), 1), round(float(temp_df[c].quantile(0.999)), 1)]
                       for c in FEATURES},
        'anomaly': {crop: {c: [round(float(s.quantile(0.001)), 1), round(float(s.quantile(0.999)), 1)]
                           for c in ENV_COLS for s in [df.loc[df['품목'] == crop, ENV_COLS].dropna()[c]]}
                    for crop in CROPS},
    },
    'crop_stats': {},
}
for crop in CROPS:
    sub = df[df['품목'] == crop]
    stats = {}
    for col in ENV_COLS + FEATURES:
        s = sub[col].dropna()
        stats[col] = {f'p{p}': round(float(np.percentile(s, p)), 1) for p in (5, 25, 50, 75, 95)}
        stats[col]['mean'] = round(float(s.mean()), 1)
    # 새벽 예측은 밤(일사량 0) 기록과 비교해야 공정함 → 밤 내부온도 분포를 따로 저장
    night_in = sub.loc[sub['일사량_외부'] == 0, '온도_내부'].dropna()
    stats['온도_내부_밤'] = {f'p{p}': round(float(np.percentile(night_in, p)), 1) for p in (5, 25, 50, 75, 95)}
    stats['온도_내부_밤']['mean'] = round(float(night_in.mean()), 1)
    counts, edges = np.histogram(sub['온도_내부'].dropna(), bins=40)
    stats['inside_hist'] = {'counts': counts.tolist(), 'edges': edges.round(2).tolist()}
    stats['farms'] = int(sub['농가'].nunique())
    meta['crop_stats'][crop] = stats

with open('model/meta.json', 'w', encoding='utf-8') as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)

# ─────────────────────────────────────────
# 6. 대시보드 재생용 샘플: 작물별 실제 농가 1곳의 7일(168시간) 연속 기록
# ─────────────────────────────────────────
samples = []
for crop in CROPS:
    sub = df[df['품목'] == crop]
    best = None
    for farm, g in sub.groupby('농가'):
        # 결측이 없고, 원본 파일에서도 바로 이어진 행(행 번호 차이 1)이어야 '한 농가의 연속 기록'으로 인정
        ok = g[ENV_COLS + FEATURES].notna().all(axis=1) & (pd.Series(g.index, index=g.index).diff() == 1)
        window = ok.astype(int).rolling(168).sum()  # 168행 연속으로 조건을 만족하는 구간 찾기
        if window.max() == 168:
            pos = int(np.argmax(window.fillna(0).to_numpy()))  # 농가 안에서의 위치 (앞쪽 NaN 제외)
            best = g.iloc[pos - 167:pos + 1].copy()  # (버그 수정) 작물 전체가 아니라 같은 농가 안에서 자름
            break
    if best is not None:
        best['시간'] = range(len(best))
        best['이상'] = anomaly_models[crop].predict(best[ENV_COLS]) == -1
        samples.append(best[['품목', '농가', '시간'] + FEATURES + ENV_COLS + ['이상']])
pd.concat(samples).to_csv('data/sample_series.csv', index=False, encoding='utf-8-sig')
print('저장 완료: model/temp_model.pkl, model/anomaly_models.pkl, model/meta.json, data/sample_series.csv')
