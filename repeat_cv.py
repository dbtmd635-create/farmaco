# Farm'ACO(팜파고) - 반복 농가 5겹 교차검증: 모델 간 R² 차이가 "진짜 차이"인지 "우연"인지 확인
#
# 왜 필요한가
#   농가 5겹 교차검증을 한 번만 하면, 농가를 어떻게 5묶음으로 나눴느냐에 따라 점수가 흔들린다.
#   → 농가 나누는 순서를 3가지로 바꿔 5겹 × 3번 = 15번 시험하고,
#     "모든 모델이 똑같은 15개 시험지"로 비교한다 (짝지은 비교).
#   기준 모델(서비스 중인 단조 제약 랜덤포레스트)보다 15번 중 몇 번 이겼는지도 센다.
#
# 지표 : R², MAE(평균 절대 오차 ℃), RMSE(큰 오차에 더 민감한 오차 ℃)
# 실행 : python repeat_cv.py              (모든 모델, CPU 약 40~60분)
#        python repeat_cv.py --fast       (신경망 제외, 약 3분)
# 모델 : compare_models.make_models() 5종 + MLP(Keras) + MLP(Keras·단조 제약)
# 결과 : model/repeat_cv_results.json

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate

from compare_models import load_data, make_xy, make_models, DATA_PATH

SEEDS = [0, 1, 2]
BASELINE = '랜덤포레스트(단조 제약)'


def all_models(columns, fast=False):
    models = make_models()  # 선형회귀·KNN·MLP(딥러닝)·랜덤포레스트·랜덤포레스트(단조 제약) - 공식 비교표와 같은 설정
    if fast:
        models = {n: m for n, m in models.items() if 'MLP' not in n}
    else:
        from keras_model import make_keras
        from keras_mono_model import make_keras_mono, MODEL_NAME
        models['MLP(Keras)'] = make_keras()
        models[MODEL_NAME] = make_keras_mono(columns)
    return models


if __name__ == '__main__':
    fast = '--fast' in sys.argv
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    groups = df['농가']

    folds = {}  # 모델 → 15개 시험 점수
    for name, model in all_models(list(X.columns), fast).items():
        t0 = time.time()
        r2, mae, rmse = [], [], []
        for seed in SEEDS:
            cv = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
            s = cross_validate(model, X, y, cv=cv, groups=groups,
                               scoring=('r2', 'neg_mean_absolute_error', 'neg_root_mean_squared_error'))
            r2 += s['test_r2'].tolist()
            mae += (-s['test_neg_mean_absolute_error']).tolist()
            rmse += (-s['test_neg_root_mean_squared_error']).tolist()
        folds[name] = {'r2': r2, 'mae': mae, 'rmse': rmse}
        print(f'{name:22s} R² {np.mean(r2):.3f} ± {np.std(r2):.3f} | MAE {np.mean(mae):.2f}℃ | '
              f'RMSE {np.mean(rmse):.2f}℃  ({time.time() - t0:.0f}초)')

    # 기준 모델과 짝지은 비교 (같은 15개 시험지)
    base = np.array(folds[BASELINE]['r2'])
    rows = []
    for name, f in folds.items():
        r2 = np.array(f['r2'])
        diff = r2 - base
        rows.append({
            '모델': name,
            'R² 평균': round(r2.mean(), 3),
            'R² 표준편차': round(r2.std(), 3),
            'MAE(℃)': round(float(np.mean(f['mae'])), 2),
            'RMSE(℃)': round(float(np.mean(f['rmse'])), 2),
            '기준 대비 R² 차이': round(diff.mean(), 3),
            # 차이의 95% 구간(대략): 평균 ± 2 × 표준오차. 0을 포함하면 "우연일 수 있음"
            '차이 95% 구간': [round(diff.mean() - 2 * diff.std(ddof=1) / np.sqrt(len(diff)), 3),
                          round(diff.mean() + 2 * diff.std(ddof=1) / np.sqrt(len(diff)), 3)]
                          if name != BASELINE else None,
            '기준보다 나은 횟수': f'{int((diff > 0).sum())}/{len(diff)}' if name != BASELINE else '-',
        })
    table = pd.DataFrame(rows).sort_values('R² 평균', ascending=False)
    print(f'\n=== 반복 농가 5겹 교차검증 (5겹 × {len(SEEDS)}회 = {len(base)}번, 기준: {BASELINE}) ===')
    print(table.to_string(index=False))

    out = 'model/repeat_cv_results.json'
    with open(out, 'w', encoding='utf-8') as fp:
        json.dump({'seeds': SEEDS, 'n_folds': 5, 'baseline': BASELINE,
                   'summary': table.to_dict(orient='records'), 'folds': folds},
                  fp, ensure_ascii=False, indent=2)
    print(f'\n저장 완료: {out}')
