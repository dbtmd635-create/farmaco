"""
[FarmPAGO(팜파고) - ⑤ 커스텀 툴 검증]
온도 예측·이상 진단 함수 등록(JSON Schema strict)과 입력 범위 검사를 자동으로 확인한다.

실행 : python tests/test_custom_tools.py          (API 호출 없음, 수 초)
       python tests/test_custom_tools.py --live   (+ 실제 OpenAI API로 스키마 등록·호출 확인)
"""
import os
import sys
import json
import math
import inspect
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import tools  # noqa: E402

PRED, ANOM = tools.predict_inside_temp, tools.detect_anomaly
SCHEMAS = {s['name']: s for s in tools.TOOL_SCHEMAS}
OK_PRED = dict(crop='오이', outside_temp=-5, solar_radiation=0, wind_speed=1.0)
OK_ANOM = dict(crop='오이', inside_temp=18, humidity=80, co2=450)


def check(no, title, cond):
    assert cond, f'[FAIL {no:02d}] {title}'
    print(f'[PASS {no:02d}] {title}')


def test_schema_registration():
    # 1. 세 함수가 등록되어 있고 이름이 실제 함수와 연결됨
    check(1, '도구 3종 등록 (predict_inside_temp, detect_anomaly, compare_to_optimal) 및 함수 연결',
          set(SCHEMAS) == {'predict_inside_temp', 'detect_anomaly', 'compare_to_optimal'} == set(tools.TOOL_FUNCTIONS))
    for name, s in SCHEMAS.items():
        p = s['parameters']
        props = p['properties']
        # 2. strict 모드 필수 조건: strict True, additionalProperties False, 모든 속성이 required
        check(2, f'{name}: strict=True · additionalProperties=False · 모든 속성 required',
              s['type'] == 'function' and s['strict'] is True and p['additionalProperties'] is False
              and set(p['required']) == set(props))
        # 3. 스키마 속성 = 파이썬 함수 인자 (이름 불일치로 호출 실패하는 일 방지)
        sig = list(inspect.signature(tools.TOOL_FUNCTIONS[name]).parameters)
        check(3, f'{name}: 스키마 속성과 함수 인자 일치 {sig}', list(props) == sig)
    for name in ['predict_inside_temp', 'detect_anomaly']:  # ML 모델 도구
        props = SCHEMAS[name]['parameters']['properties']
        # 4. 작물은 enum으로 제한, 숫자 입력은 number + 설명에 단위·허용 범위 명시
        want = tools.CROPS if name == 'predict_inside_temp' else tools.ANOMALY_CROPS  # 진단은 딸기·파프리카 포함
        check(4, f'{name}: crop enum={props["crop"]["enum"]}', props['crop']['enum'] == want)
        nums = [k for k in props if k != 'crop']
        check(5, f'{name}: 숫자 입력 {nums} 모두 number 타입 + 설명에 허용 범위 표기',
              all(props[k]['type'] == 'number' and '허용 범위' in props[k]['description'] for k in nums))
        # 6. minimum/maximum은 일부러 넣지 않음 (strict에서 범위 밖 값이 경곗값으로 몰래 바뀜)
        check(6, f'{name}: 스키마에 minimum/maximum 없음 (범위 밖 값은 함수가 오류로 거부)',
              all('minimum' not in props[k] and 'maximum' not in props[k] for k in nums))
    # 7. JSON 직렬화 가능 (API로 보낼 수 있는 형태)
    check(7, '스키마 JSON 직렬화 가능', bool(json.dumps(tools.TOOL_SCHEMAS, ensure_ascii=False)))


def test_valid_inputs():
    r = PRED(**OK_PRED)
    check(8, f"정상 입력 예측: 오이 · 밤 · 외부 -5℃ → {r.get('predicted_inside_temp')}℃ ({r.get('level')})",
          'error' not in r and isinstance(r['predicted_inside_temp'], float) and r['range_warning'] is None)
    a = ANOM(**OK_ANOM)
    check(9, f"정상 입력 이상 진단: is_anomaly={a.get('is_anomaly')}, score={a.get('anomaly_score')}",
          'error' not in a and isinstance(a['is_anomaly'], bool) and a['range_warning'] is None)
    # numpy 숫자도 정상 처리 (pandas에서 꺼낸 값으로 호출하는 경우)
    check(10, 'numpy 숫자(np.float64, np.int64) 입력 허용',
          'error' not in PRED('오이', np.float64(-5), np.int64(0), np.float32(1.0)))


def test_range_boundaries():
    # 허용 범위의 양 끝값은 통과, 끝값을 조금이라도 넘으면 거부
    cases = [
        ('외부 기온(℃)', PRED, OK_PRED, 'outside_temp'),
        ('일사량(W/㎡)', PRED, OK_PRED, 'solar_radiation'),
        ('풍속(m/s)', PRED, OK_PRED, 'wind_speed'),
        ('내부 온도(℃)', ANOM, OK_ANOM, 'inside_temp'),
        ('습도(%)', ANOM, OK_ANOM, 'humidity'),
        ('CO2(ppm)', ANOM, OK_ANOM, 'co2'),
    ]
    for name, func, base, arg in cases:
        low, high = tools.VALID_RANGE[name]
        edge_ok = all('error' not in func(**{**base, arg: v}) for v in (low, high))
        out = [func(**{**base, arg: v}) for v in (low - 0.1, high + 0.1)]
        check(11, f'{name}: 경계값 {low}·{high} 통과 / {low - 0.1}·{high + 0.1} 거부',
              edge_ok and all('error' in o and '허용 범위' in o['error'] for o in out))


def test_invalid_types():
    bad = [None, '10', True, False, math.nan, math.inf, -math.inf, [1], {'v': 1}]
    for func, base, arg in [(PRED, OK_PRED, 'outside_temp'), (ANOM, OK_ANOM, 'humidity')]:
        res = [func(**{**base, arg: v}) for v in bad]
        check(12, f'{func.__name__}.{arg}: 숫자가 아닌 값 {len(bad)}종(None·문자열·bool·NaN·inf·리스트·dict) 거부',
              all('error' in r for r in res))
    check(13, 'predict_inside_temp: 온도 예측 미지원 작물(딸기) 거부', 'error' in PRED(**{**OK_PRED, 'crop': '딸기'}))
    check(13, 'detect_anomaly: 지원하지 않는 작물(상추) 거부', 'error' in ANOM(**{**OK_ANOM, 'crop': '상추'}))
    # 딸기·파프리카는 온도 예측은 안 되지만 습도·CO2 진단은 됨 (train_diag_anomaly.py)
    for crop in ['딸기', '파프리카']:
        ok_, bad_ = ANOM(crop, 20.0, 70.0, 450.0), ANOM(crop, 3.0, 99.0, 3000.0)
        check(13, f'detect_anomaly: {crop} 진단 지원 (정상 {ok_.get("anomaly_score")} > 이상 {bad_.get("anomaly_score")})',
              'error' not in ok_ and 'error' not in bad_ and bad_['is_anomaly'] and ok_['anomaly_score'] > bad_['anomaly_score'])
    # 여러 항목이 동시에 틀리면 모두 알려 줌
    r = PRED('오이', 99, -1, 100)
    check(14, '여러 입력이 동시에 범위 밖이면 오류 문장에 모두 표시',
          all(k in r.get('error', '') for k in ('외부 기온', '일사량', '풍속')))


def test_train_range_warning():
    # 허용 범위 안이지만 학습 데이터에 거의 없던 값 → 예측은 하되 경고
    tr = tools.TRAIN_RANGE['temp_model']['외부온도']
    r = PRED(**{**OK_PRED, 'outside_temp': -25})
    check(15, f"외부 -25℃(학습 범위 {tr[0]}~{tr[1]} 밖): 예측 {r.get('predicted_inside_temp')}℃ + range_warning",
          'error' not in r and r['range_warning'] and '학습 데이터 범위' in r['range_warning'])
    a = ANOM(**{**OK_ANOM, 'co2': 3000})
    check(16, 'CO2 3000ppm(학습 범위 밖): 진단은 하되 range_warning', 'error' not in a and a['range_warning'])


def test_run_tool_guard():
    # GPT가 보낸 function_call 문자열을 실행하는 경로
    ok = tools.run_tool('predict_inside_temp', json.dumps(OK_PRED, ensure_ascii=False))
    check(17, 'run_tool: JSON 문자열 인자로 정상 실행', 'predicted_inside_temp' in ok)
    errs = {
        '없는 도구': tools.run_tool('delete_all', '{}'),
        '깨진 JSON': tools.run_tool('predict_inside_temp', '{crop: 오이'),
        'JSON 배열': tools.run_tool('predict_inside_temp', '[1, 2]'),
        '인자 누락': tools.run_tool('predict_inside_temp', '{"crop": "오이"}'),
        '추가 인자': tools.run_tool('detect_anomaly', json.dumps({**OK_ANOM, 'cmd': 'rm'})),
        '범위 밖 값': tools.run_tool('detect_anomaly', json.dumps({**OK_ANOM, 'humidity': 150})),
    }
    check(18, f'run_tool: 비정상 호출 {len(errs)}종({", ".join(errs)}) 모두 예외 없이 error 반환',
          all(isinstance(v, dict) and 'error' in v for v in errs.values()))


def test_compare_to_optimal():
    cmp = tools.compare_to_optimal
    src = '농업기술길잡이107_오이.pdf'
    # GPT가 실제로 틀렸던 사례: 19.5℃는 17~20℃ 안 → 적정
    r = cmp('새벽', 19.5, 17, 20, src)
    check(19, f"범위 안: {r['summary']}", r['judgment'] == '적정' and r['gap'] == 0)
    r = cmp('새벽', 10.6, 15, 18, src)
    check(20, f"범위 아래: {r['summary']} → {r['action_direction']}", r['judgment'] == '기준보다 낮음' and r['gap'] == 4.4)
    r = cmp('한낮', 31.2, 22, 28, src)
    check(21, f"범위 위: {r['summary']} → {r['action_direction']}", r['judgment'] == '기준보다 높음' and r['gap'] == 3.2)
    check(22, '경계값(=하한, =상한)은 적정',
          cmp('새벽', 17, 17, 20, src)['judgment'] == cmp('새벽', 20, 17, 20, src)['judgment'] == '적정')
    bad = [cmp('새벽', 18, 20, 17, src), cmp('새벽', 18, 17, 20, ''), cmp('새벽', 18, math.nan, 20, src),
           cmp('새벽', 99, 17, 20, src), cmp('새벽', 18, True, 20, src)]
    check(23, '하한>상한 · 출처 없음 · NaN · 범위 밖 예측값 · bool 거부', all('error' in b for b in bad))


def test_live_api():
    """실제 OpenAI API에 스키마를 등록하고 GPT가 올바른 인자로 호출하는지 확인 (--live)"""
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / '.env', override=True)
    client = OpenAI()
    model = os.getenv('OPENAI_MODEL', 'gpt-4o-mini') or 'gpt-4o-mini'
    resp = client.responses.create(
        model=model, tools=tools.TOOL_SCHEMAS, tool_choice='required',
        input='오이 온실이야. 오늘 밤 외부 기온 영하 7도, 바람 시속 18km야. 새벽 내부 온도 예측해줘.')
    calls = [o for o in resp.output if o.type == 'function_call']
    args = json.loads(calls[0].arguments) if calls else {}
    check(24, f'[live] API 스키마 등록 성공 · GPT 호출 인자 {args}',
          calls and calls[0].name == 'predict_inside_temp' and args.get('crop') == '오이'
          and args.get('outside_temp') == -7 and args.get('solar_radiation') == 0
          and abs(args.get('wind_speed', 0) - 5) < 0.2)  # 18km/h → 5m/s 변환
    resp = client.responses.create(
        model=model, tools=tools.TOOL_SCHEMAS, tool_choice='required',
        input='오이 온실 외부 기온 영하 45도일 때 내부 온도 예측해줘.')
    call = next(o for o in resp.output if o.type == 'function_call')
    result = tools.run_tool(call.name, call.arguments)
    check(25, f'[live] 범위 밖 요청(-45℃) → GPT 인자 {call.arguments} → 함수가 오류로 거부',
          json.loads(call.arguments)['outside_temp'] == -45 and 'error' in result)


if __name__ == '__main__':
    test_schema_registration()
    test_valid_inputs()
    test_range_boundaries()
    test_invalid_types()
    test_train_range_warning()
    test_run_tool_guard()
    test_compare_to_optimal()
    if '--live' in sys.argv:
        test_live_api()
    print('\n  ✅ 커스텀 툴 검증 모두 통과')
