# Farm'ACO(팜파고) - TensorFlow/Keras 딥러닝(MLP) 온실 내부 온도 예측 + 기존 모델과 같은 방식으로 평가
#
# 목적
#   mlp_model.py(scikit-learn MLPRegressor)와 같은 구조(은닉층 128→64→32)를 Keras로 만들어
#   "같은 입력, 같은 분할, 같은 평가 함수"로 평가한다.
#   (공식 비교표는 compare_models.py 기준 → 이 파일은 비교표를 바꾸지 않고 나란히 출력만 함)
#
# 입력 : 외부온도, 일사량, 풍속 + 작물 원-핫 (compare_models.make_xy 그대로 사용)
# 출력 : 온실 내부 온도(℃)
#
# 실행 : pip install -r requirements-keras.txt   (처음 한 번)
#        python keras_model.py                    (CPU 기준 약 10~20분)
# 결과 : model/keras_model.keras + model/keras_scaler.pkl (전체 데이터로 다시 학습한 모델)
#        model/keras_results.json (학습 설정 + 한파 방향성 확인 결과)
#
# 서비스 앱(app.py)은 TensorFlow를 쓰지 않음 → 이 파일은 비교 실험용

import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # TensorFlow 안내 로그 줄이기

import json
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import keras
from keras import layers

from compare_models import load_data, make_xy, evaluate, DATA_PATH
from mlp_model import cold_curve, COLD_CROP, COLD_SOLAR, COLD_WIND

RESULTS_PATH = 'model/compare_results.json'
SEED = 42
HIDDEN = (128, 64, 32)  # mlp_model.py에서 고른 구조와 같게 → 프레임워크 차이만 비교


# 1. Keras 모델을 scikit-learn 모델처럼 쓰게 해 주는 래퍼
#    → Pipeline, cross_val_score, compare_models.evaluate를 그대로 쓸 수 있음
class KerasMLP(RegressorMixin, BaseEstimator):
    def __init__(self, hidden=HIDDEN, dropout=0.1, l2=1e-4, lr=1e-3,
                 batch_size=256, epochs=100, patience=5, random_state=SEED):
        self.hidden = hidden
        self.dropout = dropout  # 층마다 일부 뉴런을 끄는 규제 (sklearn MLP에는 없는 기능)
        self.l2 = l2
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state

    def _build(self, n_features):
        keras.utils.set_random_seed(self.random_state)  # 같은 결과가 나오도록 시드 고정
        model = keras.Sequential([keras.Input(shape=(n_features,))])
        for units in self.hidden:
            model.add(layers.Dense(units, activation='relu',
                                   kernel_regularizer=keras.regularizers.l2(self.l2)))
            if self.dropout:
                model.add(layers.Dropout(self.dropout))
        model.add(layers.Dense(1))  # 출력: 내부 온도 1개
        model.compile(optimizer=keras.optimizers.Adam(self.lr), loss='mse')
        return model

    def fit(self, X, y):
        X = np.asarray(X, dtype='float32')
        y = np.asarray(y, dtype='float32')
        self.model_ = self._build(X.shape[1])
        stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=self.patience,
                                             restore_best_weights=True)
        # sklearn MLP의 early_stopping과 같이 학습 데이터의 10%를 "무작위로" 떼어 검증용으로 사용
        #   (Keras validation_split은 섞지 않고 맨 뒤 10%를 씀 → 데이터가 농가 순서라
        #    특정 농가만 검증에 들어가 조기 종료가 너무 일찍 걸리는 문제가 있었음)
        idx = np.random.RandomState(self.random_state).permutation(len(X))
        n_val = int(len(X) * 0.1)
        val, tr = idx[:n_val], idx[n_val:]
        hist = self.model_.fit(X[tr], y[tr], validation_data=(X[val], y[val]), epochs=self.epochs,
                               batch_size=self.batch_size, shuffle=True, callbacks=[stop], verbose=0)
        self.n_epochs_ = len(hist.history['loss'])
        return self

    def predict(self, X):
        X = np.asarray(X, dtype='float32')
        return self.model_.predict(X, batch_size=4096, verbose=0).ravel()


def make_keras(**kw):
    """StandardScaler + Keras MLP를 Pipeline으로 묶는다 (mlp_model.make_mlp와 같은 형태)."""
    return make_pipeline(StandardScaler(), KerasMLP(**kw))


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    groups = df['농가']

    # 2. 분할: compare_models.py / mlp_model.py와 같은 코드 → 같은 학습·평가 데이터
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    farms = df['농가'].unique()
    rng = np.random.RandomState(SEED)
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    is_test = df['농가'].isin(test_farms)
    print(f'농가 단위 분할: 학습 농가 {len(farms) - len(test_farms)}곳 / 평가 농가 {len(test_farms)}곳')

    # 3. 기존 모델과 같은 방식으로 평가
    print(f'\n[Keras MLP {HIDDEN}] 평가 중...')
    t0 = time.time()
    random_score = evaluate(make_keras(), X_train, X_test, y_train, y_test)
    print(f'  무작위 분할   R²={random_score["r2"]}  MAE={random_score["mae"]}℃  ({time.time() - t0:.0f}초)')
    t0 = time.time()
    farm_score = evaluate(make_keras(), X[~is_test], X[is_test], y[~is_test], y[is_test])
    print(f'  농가 단위 분할 R²={farm_score["r2"]}  MAE={farm_score["mae"]}℃  ({time.time() - t0:.0f}초)')
    t0 = time.time()
    cv_r2 = cross_val_score(make_keras(), X, y, cv=GroupKFold(n_splits=5), groups=groups, scoring='r2')
    print(f'  농가 5겹 교차검증 R² 평균={cv_r2.mean():.3f} (±{cv_r2.std():.3f})  ({time.time() - t0:.0f}초)')
    result = {
        'random_split': random_score,
        'farm_split': farm_score,
        'farm_cv5_r2_mean': round(cv_r2.mean(), 3),
        'farm_cv5_r2_std': round(cv_r2.std(), 3),
    }

    # 4. 공식 비교표(compare_models.py 결과)와 나란히 출력만 함 (파일은 바꾸지 않음)
    with open(RESULTS_PATH, encoding='utf-8') as f:
        compare = json.load(f)
    compare['results']['MLP(Keras)'] = result

    table = pd.DataFrame({
        name: {'무작위 R²': r['random_split']['r2'], '농가단위 R²': r['farm_split']['r2'],
               '농가단위 MAE(℃)': r['farm_split']['mae'],
               '농가 5겹 R²': f"{r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}"}
        for name, r in compare['results'].items()
    }).T
    print('\n=== 모델 비교표 (Keras 추가) ===')
    print(table.to_string())

    # 5. 전체 데이터로 다시 학습해서 저장 (Keras 모델은 .keras 파일, 스케일러는 .pkl)
    print('\n[Keras] 전체 데이터로 최종 학습 중...')
    final = make_keras().fit(X, y)
    scaler, net = final.steps[0][1], final.steps[1][1]
    net.model_.save('model/keras_model.keras')
    joblib.dump(scaler, 'model/keras_scaler.pkl')

    # 6. 한파 방향성 확인 (mlp_model.py와 같은 조건)
    temps = list(range(-20, 6))
    curve = [round(float(v), 1) for v in cold_curve(final, list(X.columns), temps)]  # float32 → 소수 1자리
    i15, i3 = temps.index(-15), temps.index(-3)
    flag = '역전' if curve[i15] > curve[i3] else '정상'
    print(f'\n=== 한파 방향성 ({COLD_CROP} · 일사량 {COLD_SOLAR} · 풍속 {COLD_WIND}) ===')
    print(f'  Keras MLP  외부 -15℃ → {curve[i15]}℃ / -3℃ → {curve[i3]}℃  ({flag})')

    with open('model/keras_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'framework': f'TensorFlow {__import__("tensorflow").__version__} / Keras {keras.__version__}',
            'params': {k: (list(v) if isinstance(v, tuple) else v) for k, v in net.get_params().items()},
            'final_epochs': net.n_epochs_,
            'metrics': result,
            'cold_check': {'crop': COLD_CROP, 'solar': COLD_SOLAR, 'wind': COLD_WIND,
                           'outside_temps': temps, 'prediction': curve},
        }, f, ensure_ascii=False, indent=2)
    print('\n저장 완료: model/keras_model.keras, '
          'model/keras_scaler.pkl, model/keras_results.json')
