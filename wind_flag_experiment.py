# Farm'ACO(팜파고) - 전처리 재점검: "풍속을 중앙값으로 채운 행" 표시(0/1)를 입력에 추가하면 R² 하락이 사라지는가?
#
# 배경 (수행일지 11/30)
#   풍속 중앙값 대체(C)로 학습 행은 +14,444행 늘었지만, 단조 제약 RF의 처음 보는 농가 R²는 0.758 → 0.748로 내려갔다.
#   원인: 대체된 1만 3천여 행은 바람이 불든 안 불든 풍속이 같은 값 → 풍속과 내부온도의 관계가 흐려짐(잡음)
#
# 이번 실험 (E)
#   '풍속대체' 컬럼(채운 값이면 1, 실제 측정이면 0)을 입력에 추가한다.
#   → 모델이 "이 행의 풍속은 믿지 마"를 스스로 배울 수 있음. 실제 서비스(실측 풍속)에서는 항상 0.
#
# 비교 : A 대체 전(결측 행 삭제) / C 보간 + 풍속 중앙값 / E = C + 풍속대체 표시
# 평가 : impute_missing.py와 똑같이 — 대체한 행은 학습에만, 평가는 원래 결측이 없던 실제 행만
#        (같은 평가 농가 9곳, 같은 5겹 묶음)
# 모델 : 랜덤포레스트(단조 제약, 현재 서비스) · MLP(Keras·단조 제약)
# 실행 : python wind_flag_experiment.py   (CPU 약 20~30분)
# 결과 : model/wind_flag_results.json

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

from compare_models import CROPS, FEATURES, TARGET
from impute_missing import load_raw, impute, SEED
from keras_mono_model import make_keras_mono, MODEL_NAME as KERAS_MONO

FLAG = '풍속대체'
BASE_COLS = FEATURES + [f'품목_{c}' for c in CROPS]
VARIANTS = {
    'A': ('대체 전 (결측 행 삭제)', BASE_COLS),
    'C': ('보간 + 풍속 중앙값 대체', BASE_COLS),
    'E': ('C + 풍속대체 표시 컬럼', BASE_COLS + [FLAG]),
}
RF_MONO = '랜덤포레스트(단조 제약)'


def make_xy(df, cols):
    X = pd.get_dummies(df[['품목'] + FEATURES], columns=['품목'], dtype=int)
    X[FLAG] = df[FLAG].astype(int)
    return X.reindex(columns=cols, fill_value=0), df[TARGET]


def model_makers(cols):
    mono = [1 if c == '외부온도' else 0 for c in cols]  # 외부온도만 단조 증가 (train_models.py와 같은 규칙)
    return {
        RF_MONO: lambda: RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42,
                                               monotonic_cst=mono),
        KERAS_MONO: lambda: make_keras_mono(cols),
    }


def fit_predict(model, train, test, cols):
    Xtr, ytr = make_xy(train, cols)
    Xte, yte = make_xy(test, cols)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return round(r2_score(yte, pred), 3), round(mean_absolute_error(yte, pred), 2)


def evaluate(make_model, data, cols, test_farms, fold_of):
    tr, te = train_test_split(np.arange(len(data)), test_size=0.2, random_state=SEED)
    test = data.iloc[te]
    rnd = fit_predict(make_model(), data.iloc[tr], test[test['orig']], cols)
    is_test = data['농가'].isin(test_farms)
    farm = fit_predict(make_model(), data[~is_test], data[is_test & data['orig']], cols)
    fold = data['농가'].map(fold_of)
    cv = [fit_predict(make_model(), data[fold != k], data[(fold == k) & data['orig']], cols)[0] for k in range(5)]
    return {'random_r2': rnd[0], 'farm_r2': farm[0], 'farm_mae': farm[1],
            'cv5_mean': round(float(np.mean(cv)), 3), 'cv5_std': round(float(np.std(cv)), 3), 'cv5_folds': cv}


if __name__ == '__main__':
    raw = load_raw()
    filled, _ = impute(raw)
    orig_ok = raw[FEATURES + [TARGET]].notna().all(axis=1)
    keep = ['농가', '품목'] + FEATURES + [TARGET, 'orig', FLAG]

    sets = {}
    for key, src in [('A', raw.assign(**{FLAG: False})), ('C', filled)]:
        d = src.assign(orig=orig_ok)
        sets[key] = d[d[FEATURES + [TARGET]].notna().all(axis=1)][keep].reset_index(drop=True)
    sets['E'] = sets['C']  # 같은 데이터, 입력 컬럼만 다름
    print(f"학습 가능 행: A {len(sets['A']):,} / C·E {len(sets['C']):,} (풍속대체 {int(sets['C'][FLAG].sum()):,}행)")

    # 평가 농가 9곳 · 5겹 묶음: impute_missing.py와 동일 (A 기준)
    base = sets['A']
    rng = np.random.RandomState(SEED)
    farms = base['농가'].unique()
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    Xa, ya = make_xy(base, BASE_COLS)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(Xa, ya, groups=base['농가'])):
        for f in base['농가'].iloc[te].unique():
            fold_of[f] = k

    results = {}
    for key, (label, cols) in VARIANTS.items():
        results[key] = {}
        for name, maker in model_makers(cols).items():
            t0 = time.time()
            r = evaluate(maker, sets[key], cols, test_farms, fold_of)
            results[key][name] = r
            print(f"[{key}] {name:20s} 무작위 {r['random_r2']:.3f} | 농가 {r['farm_r2']:.3f} ({r['farm_mae']}℃) | "
                  f"5겹 {r['cv5_mean']:.3f} ± {r['cv5_std']:.3f}  ({time.time() - t0:.0f}초)")

    print('\n=== 풍속대체 표시 효과 (처음 보는 농가 R² / 농가 5겹 R²) ===')
    for name in results['A']:
        print(f'  {name:20s} ' + ' | '.join(
            f"{k} {results[k][name]['farm_r2']:.3f}/{results[k][name]['cv5_mean']:.3f}" for k in VARIANTS))

    with open('model/wind_flag_results.json', 'w', encoding='utf-8') as f:
        json.dump({'variants': {k: v[0] for k, v in VARIANTS.items()},
                   'eval_note': '대체한 행은 학습에만, 평가는 원래 결측이 없던 실제 행만 (평가 농가 9곳·5겹 묶음은 impute_missing.py와 동일)',
                   'results': results}, f, ensure_ascii=False, indent=2)
    print('\n저장 완료: model/wind_flag_results.json')
