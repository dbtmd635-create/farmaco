# Farm'ACO(팜파고) - 검증: ① 처음 보는 농가로 평가  ② 농가 단위 5겹 교차검증
#
# 왜 이렇게 검증하나
#   기록이 1시간 간격으로 이어져 있어 무작위로 나누면 바로 옆 시간이 학습·평가에 함께 들어가 점수가 부풀려진다.
#   → 학습에 한 번도 쓰지 않은 "농가"로만 평가한다.
#
# ① 처음 보는 농가 : 36농가 중 9곳(25%)을 떼어 두고 27곳으로 학습 → 9곳 각각의 R²·평균 오차까지 확인
# ② 농가 5겹 교차검증 : 36농가를 5묶음으로 나눠 5번 번갈아 평가 → 겹마다 점수 확인
#   (분할 방법은 compare_models.py · train_models.py와 동일 → 같은 평가 농가, 같은 5묶음)
#
# 모델 : 머신러닝 3종(선형회귀·KNN·랜덤포레스트) + 서비스 모델 랜덤포레스트(단조 제약)
#        --all 을 붙이면 딥러닝 MLP(딥러닝)·MLP(Keras·단조 제약)(비교용)도 포함 (약 15분 추가)
# 실행 : python validate.py          (약 1분)
# 결과 : model/validation_results.json

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

from compare_models import load_data, make_xy, make_models, DATA_PATH

SEED = 42
SERVICE = '랜덤포레스트(단조 제약)'


def scores(y, pred):
    return {'r2': round(float(r2_score(y, pred)), 3), 'mae': round(float(mean_absolute_error(y, pred)), 2)}


def get_models(with_dl):
    names = [n for n in make_models() if with_dl or 'MLP' not in n]  # 기본: 신경망 제외 (빠르게)
    models = {name: (lambda n=name: make_models()[n]) for name in names}
    if with_dl:
        from keras_mono_model import make_keras_mono, MODEL_NAME
        models[MODEL_NAME] = lambda: make_keras_mono(COLUMNS)
    return models


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    COLUMNS = list(X.columns)
    farm = df['농가'].reset_index(drop=True)
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)

    # ① 처음 보는 농가 9곳 (compare_models.py와 같은 코드 → 같은 농가)
    farms = df['농가'].unique()
    rng = np.random.RandomState(SEED)
    test_farms = sorted(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    is_test = farm.isin(test_farms)

    # ② 5겹 묶음 (GroupKFold 기본 분할 → compare_models.py와 같은 묶음)
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=farm))

    results = {}
    for name, make in get_models('--all' in sys.argv).items():
        m = make().fit(X[~is_test], y[~is_test])
        pred = pd.Series(m.predict(X[is_test]), index=X[is_test].index)
        per_farm = {f: {**scores(y[farm == f], pred[farm[is_test] == f]), 'rows': int((farm == f).sum())}
                    for f in test_farms}
        cv, raw_r2, raw_mae = [], [], []
        for k, (tr, te) in enumerate(folds):
            p = make().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
            raw_r2.append(r2_score(y.iloc[te], p))  # 평균은 반올림 전 값으로 (compare_models.py와 같은 값)
            raw_mae.append(mean_absolute_error(y.iloc[te], p))
            cv.append({**scores(y.iloc[te], p), 'farms': int(farm.iloc[te].nunique()), 'rows': int(len(te))})
        results[name] = {
            'unseen_farms': {**scores(y[is_test], pred), 'per_farm': per_farm},
            'cv5': {'r2_mean': round(float(np.mean(raw_r2)), 3), 'r2_std': round(float(np.std(raw_r2)), 3),
                    'mae_mean': round(float(np.mean(raw_mae)), 2), 'folds': cv},
        }
        u, c = results[name]['unseen_farms'], results[name]['cv5']
        print(f"{name:22s} 처음 보는 농가 R² {u['r2']:.3f} (MAE {u['mae']:.2f}℃) | "
              f"5겹 R² {c['r2_mean']:.3f} ± {c['r2_std']:.3f} (MAE {c['mae_mean']:.2f}℃)")

    # ── 요약표
    print(f'\n=== ① 처음 보는 농가 {len(test_farms)}곳 / ② 농가 5겹 교차검증 ===')
    print(pd.DataFrame({n: {'처음 보는 농가 R²': r['unseen_farms']['r2'], '처음 보는 농가 MAE(℃)': r['unseen_farms']['mae'],
                            '5겹 R² 평균': r['cv5']['r2_mean'], '5겹 R² 표준편차': r['cv5']['r2_std'],
                            '5겹 MAE(℃)': r['cv5']['mae_mean']} for n, r in results.items()}).T.to_string())

    # ── 서비스 모델 상세
    s = results[SERVICE]
    print(f'\n=== 서비스 모델({SERVICE}) ① 평가 농가별 ===')
    pf = pd.DataFrame(s['unseen_farms']['per_farm']).T.sort_values('r2')
    pf['rows'] = pf['rows'].astype(int)
    print(pf.rename(columns={'r2': 'R²', 'mae': 'MAE(℃)', 'rows': '행'}).to_string())
    print(f'\n=== 서비스 모델({SERVICE}) ② 5겹별 ===')
    print(pd.DataFrame(s['cv5']['folds'], index=[f'{k + 1}겹' for k in range(5)])
          .rename(columns={'r2': 'R²', 'mae': 'MAE(℃)', 'farms': '평가 농가', 'rows': '행'}).to_string())

    with open('model/validation_results.json', 'w', encoding='utf-8') as fp:
        json.dump({'test_farms': test_farms, 'n_farms': int(len(farms)), 'rows': int(len(X)),
                   'service_model': SERVICE, 'results': results}, fp, ensure_ascii=False, indent=2)
    print('\n저장 완료: model/validation_results.json')
