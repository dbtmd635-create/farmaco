# Farm'ACO(팜파고) - 단조 제약 딥러닝(Keras MLP): "바깥이 추워지면 온실 안 예측도 내려간다"를 구조로 보장
#
# 배경
#   랜덤포레스트는 monotonic_cst 옵션으로 한파 역전 문제를 막았지만,
#   scikit-learn MLP에는 이런 옵션이 없어 서비스 모델 후보에서 빠졌다.
#   Keras로는 신경망 구조 자체에 규칙을 넣을 수 있다.
#
# 방법 (부분 단조 신경망)
#   1) 외부온도에서 나가는 첫 층 가중치는 항상 0 이상 (|w| 사용)
#   2) 둘째 층부터 출력까지 모든 가중치도 0 이상
#   3) 활성함수는 모두 증가함수 (ReLU, 오목 ReLU, tanh 를 1/3씩 섞음 → 볼록 함수로만 굳는 것 방지)
#   → 외부온도가 오르면 예측은 절대 내려가지 않음 (수학적으로 보장)
#   일사량·풍속·작물은 첫 층에서 부호 제한 없이 들어가므로 표현력은 유지
#
# 실행 : python keras_mono_model.py   (CPU 약 10~20분)
# 결과 : (공식 비교표 compare_results.json 은 바꾸지 않고 나란히 출력만 함)
#        model/keras_mono_model.keras + model/keras_mono_scaler.pkl
#        model/keras_mono_results.json (한파 곡선 + 단조성 전수 검사 결과)

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import keras
from keras import layers, ops

from compare_models import load_data, make_xy, evaluate, DATA_PATH
from mlp_model import cold_curve, COLD_CROP, COLD_SOLAR, COLD_WIND
from keras_model import KerasMLP, HIDDEN, SEED

RESULTS_PATH = 'model/compare_results.json'
MODEL_NAME = 'MLP(Keras·단조 제약)'
MONO_FEATURE = '외부온도'


# 1. 가중치 부호를 제한하는 Dense 층
@keras.saving.register_keras_serializable(package='farmaco')
class MonoDense(layers.Layer):
    """mono_inputs에 있는 입력 칸의 가중치는 |w|(0 이상)로 사용. mono_inputs=None이면 모든 입력이 0 이상."""

    def __init__(self, units, mono_inputs=None, l2=0.0, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.mono_inputs = mono_inputs
        self.l2 = l2

    def build(self, input_shape):
        n = int(input_shape[-1])
        self.kernel = self.add_weight(name='kernel', shape=(n, self.units), initializer='glorot_uniform',
                                      regularizer=keras.regularizers.l2(self.l2) if self.l2 else None)
        self.bias = self.add_weight(name='bias', shape=(self.units,), initializer='zeros')
        mask = np.ones((n, 1), dtype='float32') if self.mono_inputs is None else np.zeros((n, 1), dtype='float32')
        if self.mono_inputs is not None:
            mask[list(self.mono_inputs)] = 1.0
        self.mask = mask

    def call(self, x):
        m = ops.convert_to_tensor(self.mask)
        w = m * ops.abs(self.kernel) + (1.0 - m) * self.kernel
        return ops.matmul(x, w) + self.bias

    def get_config(self):
        return {**super().get_config(), 'units': self.units, 'mono_inputs': self.mono_inputs, 'l2': self.l2}


# 2. 증가함수만 섞은 활성함수 (볼록 ReLU · 오목 ReLU · tanh)
@keras.saving.register_keras_serializable(package='farmaco')
class MixedActivation(layers.Layer):
    def call(self, x):
        k = x.shape[-1] // 3
        return ops.concatenate([ops.relu(x[:, :k]),            # 볼록·증가
                                -ops.relu(-x[:, k:2 * k]),      # 오목·증가
                                ops.tanh(x[:, 2 * k:])], axis=-1)  # 포화·증가


# 3. 단조 제약 Keras MLP (학습·조기 종료·예측은 keras_model.KerasMLP 그대로 사용)
class MonoKerasMLP(KerasMLP):
    def __init__(self, mono_idx=0, hidden=HIDDEN, dropout=0.1, l2=1e-4, lr=1e-3,
                 batch_size=256, epochs=100, patience=5, random_state=SEED):
        super().__init__(hidden=hidden, dropout=dropout, l2=l2, lr=lr, batch_size=batch_size,
                         epochs=epochs, patience=patience, random_state=random_state)
        self.mono_idx = mono_idx  # 단조 제약을 걸 입력 칸 번호 (외부온도)

    def _build(self, n_features):
        keras.utils.set_random_seed(self.random_state)
        x = inp = keras.Input(shape=(n_features,))
        for i, units in enumerate(self.hidden):
            # 첫 층: 외부온도 칸만 0 이상 / 둘째 층부터: 전부 0 이상
            x = MonoDense(units, mono_inputs=[self.mono_idx] if i == 0 else None, l2=self.l2)(x)
            x = MixedActivation()(x)
            if self.dropout:
                x = layers.Dropout(self.dropout)(x)  # 0 이상 배율만 곱하므로 단조성 유지
        out = MonoDense(1, mono_inputs=None)(x)
        model = keras.Model(inp, out)
        model.compile(optimizer=keras.optimizers.Adam(self.lr), loss='mse')
        return model


def make_keras_mono(columns, **kw):
    return make_pipeline(StandardScaler(), MonoKerasMLP(mono_idx=list(columns).index(MONO_FEATURE), **kw))


# 4. 단조성 전수 검사: 실제 데이터 행에서 외부온도만 -20~40℃로 바꿔 가며 예측이 한 번이라도 내려가는지
def monotonic_violations(model, X, n_rows=2000):
    sample = X.sample(min(n_rows, len(X)), random_state=SEED)
    grid = np.arange(-20, 40.5, 0.5)
    preds = []
    for t in grid:
        Xt = sample.copy()
        Xt[MONO_FEATURE] = t
        preds.append(model.predict(Xt))
    diffs = np.diff(np.vstack(preds), axis=0)  # (온도 단계, 행)
    return int((diffs < -1e-4).any(axis=0).sum()), len(sample)


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    groups = df['농가']
    cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    farms = df['농가'].unique()
    rng = np.random.RandomState(SEED)
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    is_test = df['농가'].isin(test_farms)
    print(f'농가 단위 분할: 학습 농가 {len(farms) - len(test_farms)}곳 / 평가 농가 {len(test_farms)}곳')

    print(f'\n[{MODEL_NAME} {HIDDEN}] 평가 중...')
    t0 = time.time()
    random_score = evaluate(make_keras_mono(cols), X_train, X_test, y_train, y_test)
    print(f'  무작위 분할   R²={random_score["r2"]}  MAE={random_score["mae"]}℃  ({time.time() - t0:.0f}초)')
    t0 = time.time()
    farm_score = evaluate(make_keras_mono(cols), X[~is_test], X[is_test], y[~is_test], y[is_test])
    print(f'  농가 단위 분할 R²={farm_score["r2"]}  MAE={farm_score["mae"]}℃  ({time.time() - t0:.0f}초)')
    t0 = time.time()
    cv_r2 = cross_val_score(make_keras_mono(cols), X, y, cv=GroupKFold(n_splits=5), groups=groups, scoring='r2')
    print(f'  농가 5겹 교차검증 R²: {np.round(cv_r2, 3).tolist()} → 평균 {cv_r2.mean():.3f} (±{cv_r2.std():.3f})'
          f'  ({time.time() - t0:.0f}초)')
    result = {
        'random_split': random_score,
        'farm_split': farm_score,
        'farm_cv5_r2_mean': round(cv_r2.mean(), 3),
        'farm_cv5_r2_std': round(cv_r2.std(), 3),
    }

    # 공식 비교표(compare_models.py 결과)와 나란히 출력만 함 (파일은 바꾸지 않음)
    with open(RESULTS_PATH, encoding='utf-8') as f:
        compare = json.load(f)
    compare['results'][MODEL_NAME] = result

    table = pd.DataFrame({
        name: {'무작위 R²': r['random_split']['r2'], '농가단위 R²': r['farm_split']['r2'],
               '농가단위 MAE(℃)': r['farm_split']['mae'],
               '농가 5겹 R²': f"{r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}"}
        for name, r in compare['results'].items()
    }).T
    print('\n=== 모델 비교표 ===')
    print(table.to_string())

    print('\n[최종 학습] 전체 데이터로 학습 중...')
    final = make_keras_mono(cols).fit(X, y)
    scaler, net = final.steps[0][1], final.steps[1][1]
    net.model_.save('model/keras_mono_model.keras')
    joblib.dump(scaler, 'model/keras_mono_scaler.pkl')

    temps = list(range(-20, 6))
    curve = [round(float(v), 1) for v in cold_curve(final, cols, temps)]
    i15, i3 = temps.index(-15), temps.index(-3)
    print(f'\n=== 한파 방향성 ({COLD_CROP} · 일사량 {COLD_SOLAR} · 풍속 {COLD_WIND}) ===')
    print(f'  외부 -15℃ → {curve[i15]}℃ / -3℃ → {curve[i3]}℃  '
          f'({"역전" if curve[i15] > curve[i3] else "정상"})')
    print('  ' + ' '.join(f'{t}℃:{v}' for t, v in zip(temps, curve)))

    bad, n = monotonic_violations(final, X)
    print(f'\n=== 단조성 전수 검사 === 실제 데이터 {n}행 × 외부온도 -20~40℃: 예측이 내려간 행 {bad}개')

    with open('model/keras_mono_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in net.get_params().items()},
            'final_epochs': net.n_epochs_,
            'metrics': result,
            'cv5_folds': np.round(cv_r2, 3).tolist(),
            'cold_check': {'crop': COLD_CROP, 'solar': COLD_SOLAR, 'wind': COLD_WIND,
                           'outside_temps': temps, 'prediction': curve},
            'monotonic_check': {'rows': n, 'temp_grid': '-20~40℃ (0.5℃ 간격)', 'violations': bad},
        }, f, ensure_ascii=False, indent=2)
    print(f'\n저장 완료: model/keras_mono_model.keras, '
          'model/keras_mono_scaler.pkl, model/keras_mono_results.json')
