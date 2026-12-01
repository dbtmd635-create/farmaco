"""
FarmPAGO(팜파고) - 농진청 매뉴얼 기준 '시간대별 할 일' 만들기 (화면·PDF·AI 상담이 함께 씀)
Streamlit을 쓰지 않는 순수 파이썬 모듈 → pdf_report.py 에서도 그대로 불러 쓸 수 있다.
"""

# ─────────────────────────────────────────
# 농촌진흥청 재배 매뉴얼(농업기술길잡이) 적정 온도 — docs/ 의 PDF를 직접 읽고 옮긴 값, 쪽 = 책에 인쇄된 쪽
#   오이(107): 24쪽 생육적온 낮 22~28℃·밤 15~18℃, 5℃ 이하 생육 중지, 0℃ 이하 얼어 죽음, 35℃ 이상 고온장해
#              88쪽 겨울 밤 13℃ 기준, 해 진 뒤 4~5시간은 15~16℃ / 143쪽 낮 28℃ 넘지 않게, 밤에도 따뜻하면 환기
#   토마토(106): 80쪽 오전 25~28℃·오후 23~25℃, 30℃ 넘지 않게, 밤 15~17℃, 15℃ 이하 생육 급감, 10℃ 이하 생육 정지,
#              밤 초반 양분 이동(전류) 13~15℃ / 89쪽 방울토마토 생육 적온은 일반 토마토와 거의 같음
# ─────────────────────────────────────────
MANUAL_TEMPS = {
    '오이': {'night': (15, 18), 'day': (22, 28), 'book': '농진청 오이 매뉴얼',
             'pages': '24·88·143쪽', 'evening': '15~16℃', 'evening_page': '88쪽',
             'cold': [(0, '얼어 죽을 수 있는 온도', '24쪽'), (5, '생육이 멈추는 온도', '24쪽')],
             'night_tip': '겨울 밤은 13℃를 기준으로 관리 (88쪽)', 'day_max': '28℃를 넘지 않게 (143쪽)',
             'night_hot': '밤에도 온실이 따뜻하면 충분히 환기 (143쪽)'},
    '토마토': {'night': (15, 17), 'day': (23, 28), 'book': '농진청 토마토 매뉴얼',
               'pages': '80·89쪽', 'evening': '13~15℃', 'evening_page': '80쪽',
               'cold': [(10, '생육이 멈추는 온도', '80쪽')],
               'night_tip': '15℃ 아래면 생육이 크게 떨어져요 (80쪽)', 'day_max': '30℃를 넘지 않게 (80쪽)',
               'night_hot': '밤낮 온도가 너무 높으면 생육이 나빠져요 (80쪽)'},
}
BLUE, GREEN, RED, ORANGE, GRAY = '#3b6ea5', '#1f4d2b', '#b23a2b', '#c26a1b', '#5f625c'


def manual_temps(crop):
    """방울토마토·완숙토마토는 같은 토마토 매뉴얼을 쓴다"""
    return MANUAL_TEMPS['오이' if crop == '오이' else '토마토']


def tone(v, lo, hi):
    """적정 범위 대비 색: 낮음 파랑 / 적정 초록 / 높음 주황"""
    return BLUE if v < lo else ORANGE if v > hi else GREEN


def action_plan(report):
    """시간 순서 할 일 4개 + 출처 문장. 숫자는 모델 예측값과 매뉴얼 값만 쓴다 (지어낸 시간별 온도 없음).
    반환: {'cards': [(아이콘, 시간대, 색, 할 일, 이유)], 'source': 출처 문장}"""
    crop = report['crop']
    mt = manual_temps(crop)
    nv, dv = report['night']['predicted_inside_temp'], report['day']['predicted_inside_temp']
    (n_lo, n_hi), (d_lo, d_hi) = mt['night'], mt['day']

    if nv < n_lo:
        c1 = (BLUE, '보온커튼 닫기 · 난방기 점검', f'새벽에 {nv}℃까지 내려가요. 적정 밤 온도 {n_lo}~{n_hi}℃보다 {n_lo - nv:.1f}℃ 낮아요.')
    elif nv > n_hi:
        c1 = (ORANGE, '보온은 가볍게', f'새벽 {nv}℃로 적정 밤 온도({n_lo}~{n_hi}℃)보다 {nv - n_hi:.1f}℃ 높아요.')
    else:
        c1 = (GREEN, '평소대로 커튼 운영', f'새벽 {nv}℃로 적정 밤 온도({n_lo}~{n_hi}℃) 안이에요.')
    c2 = (GRAY, f'온실 {mt["evening"]} 유지', f'낮에 만든 양분이 열매·뿌리로 옮겨 가는 시간이에요 ({mt["evening_page"]}).')
    danger = next(((t, why, pg) for t, why, pg in mt['cold'] if nv <= t), None)
    if danger:
        c3 = (RED, '난방 가동 필수', f'{nv}℃는 {danger[0]}℃ 이하, {danger[1]}예요 ({danger[2]}).')
    elif nv < n_lo:
        c3 = (BLUE, f'최저 {nv}℃ · 적정보다 낮음', mt['night_tip'] + '.')
    elif nv > n_hi:
        c3 = (ORANGE, f'최저 {nv}℃ · 적정보다 높음', mt['night_hot'] + '.')
    else:
        c3 = (GREEN, f'최저 {nv}℃ · 적정', '가장 추운 시간에도 적정 범위예요.')
    if dv > d_hi:
        c4 = (ORANGE, '환기 · 차광', f'한낮 {dv}℃로 적정 낮 온도({d_lo}~{d_hi}℃)보다 높아요. {mt["day_max"]}.')
    elif dv < d_lo:
        c4 = (BLUE, '보온 유지 · 환기는 짧게', f'한낮도 {dv}℃로 적정 낮 온도({d_lo}~{d_hi}℃)보다 낮아요.')
    else:
        c4 = (GREEN, '적정 · 환기로 유지', f'한낮 {dv}℃로 적정 범위({d_lo}~{d_hi}℃)예요. {mt["day_max"]}.')

    cards = [('wb_twilight', '오늘 해 지기 전', *c1), ('bedtime', '해 진 뒤 4~5시간', *c2),
             ('ac_unit', '내일 새벽 · 가장 추운 때', *c3), ('light_mode', '내일 한낮 · 가장 더운 때', *c4)]
    note = '방울토마토 적정 온도는 일반 토마토와 거의 같아요 (89쪽). ' if crop == '방울토마토' else ''
    source = f'{note}적정 온도 출처: {mt["book"]} (농업기술길잡이) {mt["pages"]}'
    return {'cards': cards, 'source': source}


def report_context(report):
    """AI 상담에 넘길 리포트 요약 (화면에는 안 보이고, 첫 질문 앞에 붙여 AI에게만 전달)"""
    inp, n, d = report['inputs'], report['night'], report['day']
    plan = action_plan(report)
    lines = [f"작물: {report['crop']}",
             f"내일 바깥 날씨: 최저 {inp['최저기온']}℃ / 최고 {inp['최고기온']}℃, 한낮 일사량 {inp['한낮 일사량']} W/㎡, 풍속 {inp['풍속']} m/s",
             f"모델 예측 온실 내부 온도: 새벽 {n['predicted_inside_temp']}℃ ({n['level']}), 한낮 {d['predicted_inside_temp']}℃ ({d['level']})",
             '시간대별 할 일 (농진청 매뉴얼 기준):']
    lines += [f"- {when}: {do} — {why}" for _, when, _, do, why in plan['cards']]
    lines.append(plan['source'])
    return '\n'.join(lines)
