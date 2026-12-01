"""
FarmPAGO(팜파고) - 화면 공통 모듈
여러 페이지(app_pages/)가 함께 쓰는 상수·헬퍼·리포트 그리기 함수
"""
import os
import json
from pathlib import Path
import pandas as pd
import re
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv

from tools import predict_inside_temp, detect_anomaly, META, CROPS

PROJECT_ROOT = Path(__file__).resolve().parent
PLACEHOLDER_API_PREFIXES = ('sk-your-', 'sk-여기에')


def has_valid_api_key():
    """최신 .env 기준 유효한 OpenAI API 키 설정 여부 확인 (자리표시자 제외)."""
    load_dotenv(PROJECT_ROOT / '.env', override=True)
    key = os.getenv('OPENAI_API_KEY', '').strip()
    return bool(key) and not key.startswith(PLACEHOLDER_API_PREFIXES)


def has_valid_vector_store():
    """최신 .env 기준 유효한 VECTOR_STORE_ID 설정 여부 확인."""
    load_dotenv(PROJECT_ROOT / '.env', override=True)
    vs_id = os.getenv('VECTOR_STORE_ID', '').strip()
    return bool(vs_id) and not vs_id.startswith('vs_your-')


HAS_KEY = has_valid_api_key()
M = META['metrics']

# Plotly 차트: 밝은 배경용 템플릿 + 투명 배경 + Pretendard (모든 차트에 한 번에 적용)
import plotly.io as pio
pio.templates['farmpago'] = go.layout.Template(pio.templates['plotly_white'])
pio.templates['farmpago'].layout.update(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                       polar_bgcolor='rgba(0,0,0,0)',
                                       font=dict(family="'Pretendard Variable', Pretendard, 'Malgun Gothic', sans-serif", color='#3a3c37'))
pio.templates.default = 'farmpago'

SKY_SOLAR = {'맑음': 600, '구름많음': 300, '흐림·비': 150}
COLORS = {'정상': '#1f4d2b', '주의(저온)': '#3b6ea5', '위험(저온)': '#1d4e89',
          '주의(고온)': '#c26a1b', '위험(고온)': '#b23a2b'}


# 작물 사진 (Wikimedia Commons, 저작자·라이선스는 assets/crops/CREDITS.md)
CROP_PHOTOS = {'오이': 'cucumber.jpg', '방울토마토': 'cherry_tomato.jpg', '완숙토마토': 'tomato.jpg',
               '딸기': 'strawberry.jpg', '파프리카': 'paprika.jpg'}
MANUAL_ONLY = ['딸기', '파프리카']   # 온도 예측 데이터가 없어 매뉴얼 상담만 하는 작물
PHOTO_CREDIT = ('작물 사진: Wikimedia Commons · Forest and Kim Starr(CC BY 3.0), Leon Brooks(퍼블릭 도메인), '
                'Mhmd.abdrzg(CC BY-SA 4.0), Alabama Extension(CC0), Nikodem Nijaki(CC BY-SA 3.0)')


@st.cache_data
def crop_photo(crop):
    """작물 사진을 HTML <img>에 바로 넣을 수 있는 data URI로 반환 (파일이 없으면 빈 문자열)"""
    import base64
    path = PROJECT_ROOT / 'assets' / 'crops' / CROP_PHOTOS.get(crop, '')
    if not path.is_file():
        return ''
    return 'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode()


def step_bar(step):
    names = ['1. 온실 정보 입력', '2. AI 정밀 분석', '3. 맞춤형 리포트 확인']
    html = '<div class="step-wrap">'
    for i, n in enumerate(names, start=1):
        on = 'on' if step >= i else ''
        html += f'<span class="step {on}">{n}</span>'
        if i < 3:
            html += f'<span class="bar {"on" if step > i else ""}"></span>'
    st.markdown(html + '</div>', unsafe_allow_html=True)


def desc(text):
    st.markdown(f'<div class="desc">{text}</div>', unsafe_allow_html=True)


@st.cache_data
def load_samples():
    return pd.read_csv(PROJECT_ROOT / 'data' / 'sample_series.csv', encoding='utf-8-sig')


# ─────────────────────────────────────────
# 리포트 계산: 새벽(최저기온, 일사 0) / 한낮(최고기온, 하늘상태 일사)
# ─────────────────────────────────────────
def build_report(crop, t_min, t_max, solar_day, wind, humidity=None, co2=None,
                 solar_night=0, wind_night=None, night_result=None, day_result=None):
    w_night = wind if wind_night is None else wind_night
    night = night_result if isinstance(night_result, dict) else predict_inside_temp(crop, t_min, solar_night, w_night)
    day = day_result if isinstance(day_result, dict) else predict_inside_temp(crop, t_max, solar_day, wind)
    if 'error' in night or 'error' in day:  # AI가 찾은 예보 숫자가 허용 범위 밖이면 차트를 만들지 않음
        return None
    anomaly = None
    if humidity is not None and co2 is not None:
        anomaly = detect_anomaly(crop, night['predicted_inside_temp'], humidity, co2)
    inputs = {'최저기온': t_min, '최고기온': t_max, '한낮 일사량': solar_day, '풍속': wind}
    if wind_night is not None and wind_night != wind:
        inputs['새벽 풍속'] = wind_night
    return {'crop': crop, 'night': night, 'day': day, 'anomaly': anomaly, 'inputs': inputs}


def make_persona(report):
    n, d = report['night']['level'], report['day']['level']
    if '저온' in n and '고온' in d:
        return '일교차 롤러코스터형', '#6b3fa0', '새벽엔 너무 춥고 한낮엔 너무 더워요. 보온과 환기를 시간대별로 나눠 관리해야 해요.'
    if n == '위험(저온)':
        return '한파 경계형', '#1d4e89', '새벽 내부 온도가 실제 농가 밤 기록 하위 5%보다 낮아질 수 있어요. 보온 커튼과 난방기를 미리 점검하세요.'
    if n == '주의(저온)':
        return '야간 보온 관리형', '#3b6ea5', '새벽에 평소보다 쌀쌀해져요. 해 지기 전 보온 커튼을 닫아 두는 게 좋아요.'
    if '고온' in d:
        return '한낮 과열 주의형', '#b23a2b', '한낮 내부 온도가 평소보다 높아져요. 오전 중 천창·측창 환기와 차광을 준비하세요.'
    return '안정 운영형', '#1f4d2b', '내일은 실제 스마트팜 농가들의 평소 범위 안에서 운영될 것으로 보여요.'


def headline(report):
    """결과 첫 줄: 농가가 바로 알아듣는 한 문장"""
    n, d = report['night'], report['day']
    nv, dv = n['predicted_inside_temp'], d['predicted_inside_temp']
    if '저온' in n['level']:
        return f'새벽 온실이 {nv}℃까지 내려가요'
    if '고온' in d['level']:
        return f'한낮 온실이 {dv}℃까지 올라가요'
    return f'내일은 평소 범위예요 (새벽 {nv}℃ · 한낮 {dv}℃)'


# ─────────────────────────────────────────
# 농촌진흥청 재배 매뉴얼(농업기술길잡이) 적정 온도 — docs/ 의 PDF를 직접 읽고 옮긴 값, 쪽 = 책에 인쇄된 쪽
#   오이(107): 24쪽 생육적온 낮 22~28℃·밤 15~18℃, 5℃ 이하 생육 중지, 0℃ 이하 얼어 죽음, 35℃ 이상 고온장해
#              88쪽 겨울 밤 13℃ 기준, 해 진 뒤 4~5시간은 15~16℃ / 143쪽 낮 28℃ 넘지 않게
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


def manual_temps(crop):
    return MANUAL_TEMPS['오이' if crop == '오이' else '토마토']


def _tone(v, lo, hi):
    """적정 범위 대비 색: 낮음 파랑 / 적정 초록 / 높음 빨강"""
    return '#3b6ea5' if v < lo else '#c26a1b' if v > hi else '#1f4d2b'


def thermo_panel(report):
    """바깥 온도계 2개 + 온실 안 온도계 2개(매뉴얼 적정 범위 띠)를 그린 계기판 (SVG)"""
    mt = manual_temps(report['crop'])
    out_n, out_d = report['inputs']['최저기온'], report['inputs']['최고기온']
    in_n, in_d = report['night']['predicted_inside_temp'], report['day']['predicted_inside_temp']
    y = lambda v: 340 - (max(-10, min(40, v)) + 10) * 5.2          # -10℃ → 340, 40℃ → 80

    def meter(x, v, label, color, band=None):
        s = ''
        if band:
            lo, hi = band
            s += (f'<rect x="{x - 40}" y="{y(hi)}" width="80" height="{y(lo) - y(hi)}" rx="4" fill="#2f8a4a" opacity=".22"/>'
                  f'<line x1="{x - 40}" x2="{x + 40}" y1="{y(hi)}" y2="{y(hi)}" stroke="#2f8a4a" stroke-dasharray="4 3"/>'
                  f'<line x1="{x - 40}" x2="{x + 40}" y1="{y(lo)}" y2="{y(lo)}" stroke="#2f8a4a" stroke-dasharray="4 3"/>'
                  f'<text x="{x + 48}" y="{(y(hi) + y(lo)) / 2 + 5}" font-size="14" fill="#1f4d2b" font-weight="700">'
                  f'적정 {lo}~{hi}℃</text>')
        s = (f'<rect x="{x - 12}" y="70" width="24" height="290" rx="12" fill="#fff" stroke="#cfd5c8" stroke-width="1.5"/>'
             + s +
             f'<rect x="{x - 6}" y="{y(v)}" width="12" height="{364 - y(v)}" rx="6" fill="{color}"/>'
             f'<circle cx="{x}" cy="372" r="21" fill="{color}" stroke="#fff" stroke-width="3"/>'
             f'<text x="{x}" y="60" text-anchor="middle" font-size="28" font-weight="700" fill="{color}">{v}℃</text>'
             f'<text x="{x}" y="420" text-anchor="middle" font-size="15" fill="#3a3c37" font-weight="600">{label}</text>')
        return s

    ticks = ''.join(f'<line x1="50" x2="58" y1="{y(t)}" y2="{y(t)}" stroke="#b9bcb3"/>'
                    f'<text x="46" y="{y(t) + 4}" text-anchor="end" font-size="12" fill="#8b8e86">{t}℃</text>'
                    for t in (-10, 0, 10, 20, 30, 40))
    gray = '#8b8e86'
    svg = (
        '<svg viewBox="0 0 1000 440" width="100%" role="img" aria-label="바깥과 온실 안 예측 온도 계기판" '
        'style="font-family:\'Pretendard Variable\',Pretendard,sans-serif">'
        '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#e8eef5"/>'
        '<stop offset="1" stop-color="#f6f7f3"/></linearGradient>'
        '<linearGradient id="gh" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#eef5ec"/>'
        '<stop offset="1" stop-color="#e3eedf"/></linearGradient>'
        '<filter id="sh" x="-5%" y="-5%" width="110%" height="120%"><feDropShadow dx="0" dy="6" stdDeviation="8" '
        'flood-color="#1f4d2b" flood-opacity=".12"/></filter></defs>'
        '<rect x="0" y="0" width="1000" height="440" rx="14" fill="url(#sky)"/>'
        f'{ticks}'
        '<text x="205" y="24" text-anchor="middle" font-size="14" fill="#5f625c" font-weight="700">바깥 (내일 예보)</text>'
        # 온실: 둥근 지붕 + 기둥 (입체감용 그림자)
        '<path d="M430 400 L430 150 Q430 76 680 76 Q930 76 930 150 L930 400 Z" fill="url(#gh)" stroke="#9fb89a" '
        'stroke-width="2" filter="url(#sh)"/>'
        '<path d="M430 150 Q680 126 930 150" fill="none" stroke="#c9d8c4" stroke-width="1.5"/>'
        '<text x="680" y="24" text-anchor="middle" font-size="14" fill="#1f4d2b" font-weight="700">'
        f'온실 안 (모델 예측 · 초록 띠 = {mt["book"]} 적정 온도)</text>'
        '<path d="M345 230 L400 230" stroke="#9fb89a" stroke-width="2.5" stroke-dasharray="5 5"/>'
        '<path d="M398 222 L412 230 L398 238 Z" fill="#9fb89a"/>'
        + meter(140, out_n, '바깥 새벽', gray) + meter(270, out_d, '바깥 한낮', gray)
        + meter(545, in_n, '온실 새벽', _tone(in_n, *mt['night']), mt['night'])
        + meter(770, in_d, '온실 한낮', _tone(in_d, *mt['day']), mt['day'])
        + '</svg>')
    st.markdown(f'<div class="thermo">{svg}</div>', unsafe_allow_html=True)


def action_timeline(report):
    """시간 순서 할 일 카드 4장: 해 지기 전 → 해 진 뒤 → 새벽 → 한낮 (숫자는 예측값과 매뉴얼 값만 사용)"""
    crop = report['crop']
    mt = manual_temps(crop)
    nv, dv = report['night']['predicted_inside_temp'], report['day']['predicted_inside_temp']
    (n_lo, n_hi), (d_lo, d_hi) = mt['night'], mt['day']
    blue, green, red, orange = '#3b6ea5', '#1f4d2b', '#b23a2b', '#c26a1b'

    if nv < n_lo:
        c1 = (blue, '보온커튼 닫기 · 난방기 점검', f'새벽에 {nv}℃까지 내려가요. 적정 밤 온도 {n_lo}~{n_hi}℃보다 {n_lo - nv:.1f}℃ 낮아요.')
    elif nv > n_hi:
        c1 = (orange, '보온은 가볍게', f'새벽 {nv}℃로 적정 밤 온도({n_lo}~{n_hi}℃)보다 {nv - n_hi:.1f}℃ 높아요.')
    else:
        c1 = (green, '평소대로 커튼 운영', f'새벽 {nv}℃로 적정 밤 온도({n_lo}~{n_hi}℃) 안이에요.')
    c2 = ('#5f625c', f'온실 {mt["evening"]} 유지',
          f'낮에 만든 양분이 열매·뿌리로 옮겨 가는 시간이에요 ({mt["evening_page"]}).')
    danger = next(((t, why, pg) for t, why, pg in mt['cold'] if nv <= t), None)
    if danger:
        c3 = (red, '난방 가동 필수', f'{nv}℃는 {danger[0]}℃ 이하, {danger[1]}예요 ({danger[2]}).')
    elif nv < n_lo:
        c3 = (blue, f'최저 {nv}℃ · 적정보다 낮음', mt['night_tip'] + '.')
    elif nv > n_hi:
        c3 = (orange, f'최저 {nv}℃ · 적정보다 높음', mt['night_hot'] + '.')
    else:
        c3 = (green, f'최저 {nv}℃ · 적정', '가장 추운 시간에도 적정 범위예요.')
    if dv > d_hi:
        c4 = (orange, '환기 · 차광', f'한낮 {dv}℃로 적정 낮 온도({d_lo}~{d_hi}℃)보다 높아요. {mt["day_max"]}.')
    elif dv < d_lo:
        c4 = (blue, '보온 유지 · 환기는 짧게', f'한낮도 {dv}℃로 적정 낮 온도({d_lo}~{d_hi}℃)보다 낮아요.')
    else:
        c4 = (green, '적정 · 환기로 유지', f'한낮 {dv}℃로 적정 범위({d_lo}~{d_hi}℃)예요. {mt["day_max"]}.')

    cards = [('wb_twilight', '오늘 해 지기 전', c1), ('bedtime', '해 진 뒤 4~5시간', c2),
             ('ac_unit', '내일 새벽 · 가장 추운 때', c3), ('light_mode', '내일 한낮 · 가장 더운 때', c4)]
    body = ''.join(
        f'<div class="act" style="--c:{color}"><div class="act-top"><span class="material-symbols-rounded act-ic">{icon}</span>'
        f'<span class="act-when">{when}</span></div><div class="act-do">{do}</div><div class="act-why">{why}</div></div>'
        for icon, when, (color, do, why) in cards)
    note = '방울토마토 적정 온도는 일반 토마토와 거의 같아요 (89쪽). ' if crop == '방울토마토' else ''
    html('<div class="act-head">시간대별 할 일</div><div class="acts">', body, '</div>',
         f'<div class="act-src">{note}적정 온도 출처: {mt["book"]} (농업기술길잡이) {mt["pages"]} · '
         '예측 온도는 평균적인 경기도 스마트팜 기준이라 난방·보온 설정에 따라 달라질 수 있어요.</div>')


@st.fragment
def what_if(report):
    """결과를 본 뒤 기온·바람만 바꿔 새벽 예측을 바로 다시 계산 (이 칸만 다시 실행되어 빠름)"""
    crop = report['crop']
    t0 = int(round(report['inputs']['최저기온']))
    w0 = float(report['inputs'].get('새벽 풍속', report['inputs']['풍속']))
    with st.container(border=True):
        st.markdown('##### 날씨가 바뀌면? :violet-badge[바로 다시 계산]')
        desc('예보가 빗나갈 때를 대비해 새벽 기온과 바람을 바꿔 보세요. 모델이 즉시 다시 예측합니다.')
        c1, c2 = st.columns(2)
        t = c1.slider('새벽 최저기온(℃)', -30, 20, max(-30, min(20, t0)), key=f'wi_t_{crop}_{t0}')
        w = c2.slider('새벽 풍속(m/s)', 0.0, 10.0, max(0.0, min(10.0, w0)), 0.5, key=f'wi_w_{crop}_{t0}_{w0}')
        r = predict_inside_temp(crop, t, 0, w)
        if 'error' in r:
            st.warning(r['error'])
            return
        # 비교 기준: 슬라이더 처음 위치(정수로 반올림한 예보값)의 예측 → 손대기 전에는 변화 0
        ref = predict_inside_temp(crop, max(-30, min(20, t0)), 0, max(0.0, min(10.0, w0)))
        v = r['predicted_inside_temp']
        m1, m2 = st.columns(2)
        m1.metric('새벽 예측 내부 온도', f'{v}℃', f"{v - ref['predicted_inside_temp']:+.1f}℃ (처음 날씨 대비)")
        m2.metric('위험 등급', r['level'],
                  '처음과 같음' if r['level'] == ref['level'] else f"처음: {ref['level']}", delta_color='off')
        if r.get('caution'):
            st.caption(r['caution'])
        if t < 0:
            st.caption('영하에서는 실제 농가 대부분이 난방·보온으로 온도를 지킨 기록이라, 바깥이 더 추워져도 예측 변화가 작아요. '
                       '난방이 없거나 약한 온실은 이보다 더 떨어질 수 있어요.')


@st.cache_data
def load_records():
    """실측 근거용 원본 기록 (온도 예측 학습에 쓴 것과 같은 전처리)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'smartfarm.csv', encoding='cp949',
                     usecols=['시군', '품목', '정제_여부', '농가_ID', '정제_값', '일사량_외부', '온도_내부'])
    df = df.rename(columns={'정제_값': '외부온도'})
    df = df[(df['정제_여부'] != 4) & df['품목'].isin(CROPS)]
    df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)
    return df.dropna(subset=['외부온도', '일사량_외부', '온도_내부'])


def similar_cases(crop, outside_temp, solar):
    """같은 작물·외부온도 ±1℃·비슷한 일사량(밤은 0, 낮은 ±150)인 실제 기록의 내부 온도 요약"""
    df = load_records()
    m = (df['품목'] == crop) & (df['외부온도'].sub(outside_temp).abs() <= 1)
    m &= (df['일사량_외부'] == 0) if solar == 0 else (df['일사량_외부'].sub(solar).abs() <= 150)
    sub = df[m]
    if sub.empty:
        return {'n': 0}
    q = sub['온도_내부'].quantile([0.25, 0.5, 0.75]).round(1)
    return {'n': int(len(sub)), 'farms': int(sub['농가'].nunique()),
            'median': float(q[0.5]), 'p25': float(q[0.25]), 'p75': float(q[0.75])}


def _detail_section(badge, title, summary, key):
    """테두리 상자 + 제목 + 한 줄 요약(항상 보임) + '자세히 보기' 토글. (상자, 토글 켜짐 여부)를 돌려준다."""
    box = st.container(border=True)
    with box:
        st.markdown(f'{badge} **{title}**'.strip())
        summary = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', summary)  # HTML 상자 안에서는 마크다운 굵게가 안 먹음
        st.markdown(f'<div style="font-size:15px; line-height:1.6; margin:2px 0 4px;">{summary}</div>',
                    unsafe_allow_html=True)
        on = st.toggle('자세히 보기', value=True, key=key)
    return box, on


def _share_below(hist, value):
    """히스토그램(counts, edges)에서 value보다 낮은 기록의 비율(%)"""
    counts, edges = hist['counts'], hist['edges']
    below = 0.0
    for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
        if value >= hi:
            below += c
        elif value > lo:
            below += c * (value - lo) / (hi - lo)
    return below / sum(counts) * 100


def render_report(report, after_summary=None):
    """결과 화면. after_summary: 결론·계기판·할 일 바로 다음에 그릴 내용(예: AI 코멘트)을 그리는 함수"""
    crop, night, day = report['crop'], report['night'], report['day']
    stats = META['crop_stats'][crop]
    inside = stats['온도_내부']                          # 낮 비교 기준: 실제 농가 전체 기록
    inside_n = stats.get('온도_내부_밤', inside)          # 새벽 비교 기준: 실제 농가 밤(일사량 0) 기록

    mae = META['metrics']['mae']
    cases = {'night': similar_cases(crop, report['inputs']['최저기온'], 0),
             'day': similar_cases(crop, report['inputs']['최고기온'], report['inputs']['한낮 일사량'])}

    # ── 한 줄 결론 + 할 일 (결과 화면에서 가장 먼저 보이는 곳)
    title, color, text = make_persona(report)
    photo = crop_photo(crop)
    img = f'<img class="persona-img" src="{photo}" alt="{crop}">' if photo else ''
    st.markdown(f'<div class="persona persona-row" style="border-color:{color}; background:{color}12;">{img}<div>'
                f'<div style="font-size:13px; color:{color}; font-weight:600;">{crop} · {title}</div>'
                f'<div style="font-size:24px; font-weight:700; margin:4px 0 6px;">{headline(report)}</div>'
                f'{text}</div></div>', unsafe_allow_html=True)
    if night.get('caution'):
        st.warning(night['caution'])

    # ── 온도 계기판 + 시간대별 할 일 (결론 바로 아래)
    thermo_panel(report)
    action_timeline(report)
    if after_summary:
        after_summary()

    # ── 예측값 (평균 절대 오차 ±MAE를 참고 구간으로 병기)
    st.markdown(':green-badge[모델 예측] 랜덤포레스트가 예측한 값입니다. 표시된 ±평균 오차(MAE)는 오차 크기를 참고하기 위한 보조 구간이며, 실제 온실은 난방·보온 설정에 따라 더 달라질 수 있어요.')
    c1, c2, c3 = st.columns(3)
    for col, label, r, ref in [(c1, '새벽 예측 내부 온도', night, inside_n), (c2, '한낮 예측 내부 온도', day, inside)]:
        v = r['predicted_inside_temp']
        col.metric(label, f"{v}℃", f"{v - ref['p50']:+.1f}℃ (농가 평소 대비) · 범위 {v - mae:.1f}~{v + mae:.1f}℃")
    c3.metric('모델 평균 오차', f"±{mae}℃", f"처음 보는 농가 기준 R² {META['metrics']['r2']}", delta_color='off')

    # ── 날씨가 바뀌면? (결과 화면에서 바로 다시 계산)
    what_if(report)

    # ── 아래 4개 부분: 한 줄 요약은 항상 보이고, '자세히 보기' 토글을 켜면 그래프·읽는 법이 펼쳐짐
    key = f'rep_{crop}'
    preds = {'night': night['predicted_inside_temp'], 'day': day['predicted_inside_temp']}

    # ① 실측 근거: 비슷한 날씨였던 실제 농가 기록 (예측이 아니라 실제 값)
    parts = []
    for k, label in [('night', '새벽'), ('day', '한낮')]:
        cs = cases[k]
        if cs['n'] >= 10:
            gap = cs['median'] - preds[k]
            parts.append(f"{label} **{cs['median']}℃** (예측 {preds[k]}℃보다 {abs(gap):.1f}℃ {'높음' if gap >= 0 else '낮음'})")
    summary = (f"비슷한 날씨였던 실제 {crop} 농가는 " + ', '.join(parts) + '이었어요.') if parts else \
        '비슷한 날씨의 실제 기록이 적어 비교하지 않았어요.'
    box, on = _detail_section(':blue-badge[실측 기록]', '비슷한 날씨였던 실제 농가는 몇 도였나', summary, f'{key}_cases')
    if on:
        with box:
            for k, label, t in [('night', '새벽', report['inputs']['최저기온']), ('day', '한낮', report['inputs']['최고기온'])]:
                cs = cases[k]
                if cs['n'] >= 10:
                    st.markdown(f"- **{label}** (외부 {t}℃ ±1℃): 실제 {crop} 농가 내부 온도 중앙값 **{cs['median']}℃** "
                                f"(보통 {cs['p25']}~{cs['p75']}℃ · 기록 {cs['n']:,}건 · 농가 {cs['farms']}곳)")
                else:
                    st.markdown(f"- **{label}** (외부 {t}℃): 비슷한 실제 기록이 {cs['n']}건뿐이라 비교하지 않습니다.")
            st.caption('**읽는 법** · 중앙값 = 기록을 줄 세웠을 때 한가운데 값, "보통" = 가운데 절반(25~75%)이 들어가는 범위. '
                       '경기도 스마트팜 농가 수집 데이터(공공데이터포털)에서 같은 작물·비슷한 외부 조건의 실제 기록을 찾은 결과입니다.')

    col1, col2 = st.columns(2)
    # ② 새벽 위험도 게이지
    with col1:
        v, p50 = night['predicted_inside_temp'], inside_n['p50']
        gap = v - p50
        summary = (f"새벽 **{v}℃**는 {crop} 농가 밤 평소(가운데 값 {p50}℃)보다 **{abs(gap):.1f}℃ "
                   f"{'낮아요' if gap < 0 else '높아요'}** → <span style='color:{COLORS[night['level']]};"
                   f"font-weight:700'>{night['level']}</span>")
        box, on = _detail_section('', '새벽 내부 온도 위험도', summary, f'{key}_gauge')
        if on:
            with box:
                fig = go.Figure(go.Indicator(
                    mode='gauge+number+delta', value=v,
                    number={'suffix': '℃', 'font': {'family': 'Malgun Gothic, Apple SD Gothic Neo, sans-serif'}},
                    delta={'reference': p50, 'suffix': '℃',
                           'decreasing': {'color': '#3b6ea5'}, 'increasing': {'color': '#b23a2b'},
                           'font': {'family': 'Malgun Gothic, Apple SD Gothic Neo, sans-serif'}},
                    gauge={'axis': {'range': [0, 40]},
                           'bar': {'color': COLORS[night['level']]},
                           'steps': [{'range': [0, inside_n['p5']], 'color': 'rgba(59,110,165,0.30)'},
                                     {'range': [inside_n['p5'], inside_n['p25']], 'color': 'rgba(59,110,165,0.15)'},
                                     {'range': [inside_n['p25'], inside_n['p75']], 'color': 'rgba(31,77,43,0.18)'},
                                     {'range': [inside_n['p75'], inside_n['p95']], 'color': 'rgba(194,106,27,0.18)'},
                                     {'range': [inside_n['p95'], 40], 'color': 'rgba(178,58,43,0.20)'}]}))
                fig.update_layout(height=260, margin=dict(t=20, b=10, l=30, r=30))
                st.plotly_chart(fig, width='stretch', key=f'{key}_gauge_fig')
                st.markdown(
                    f"| 색 구간 | 새벽 내부 온도 | 뜻 |\n|---|---|---|\n"
                    f"| 진한 파랑 | {inside_n['p5']}℃ 미만 | 매우 추움 (농가 밤 기록 하위 5%) |\n"
                    f"| 연한 파랑 | {inside_n['p5']}~{inside_n['p25']}℃ | 평소보다 추운 편 |\n"
                    f"| 초록 | {inside_n['p25']}~{inside_n['p75']}℃ | 평소 범위 |\n"
                    f"| 주황 | {inside_n['p75']}~{inside_n['p95']}℃ | 평소보다 따뜻한 편 |\n"
                    f"| 빨강 | {inside_n['p95']}℃ 초과 | 매우 따뜻함 (상위 5%) |")
                st.caption(f'**읽는 법** · 큰 숫자 = 새벽 예측 온도, 아래 ▼▲ 숫자 = 평소 가운데 값({p50}℃)과의 차이. '
                           f'{crop} 실제 스마트팜 {stats["farms"]}곳의 밤 기록과 비교했어요.')

    # ③ 새벽 예측 근거 (요인별 기여)
    with col2:
        contrib = night['contributions']
        top, top_v = max(contrib.items(), key=lambda kv: abs(kv[1]))
        summary = (f"평소 평균 {night['baseline']}℃에서 시작해 <b>{top}</b>의 영향이 가장 커요 "
                   f"(<b>{top_v:+.1f}℃</b> {'내림' if top_v < 0 else '올림'}) → 새벽 {night['predicted_inside_temp']}℃")
        box, on = _detail_section('', '새벽 예측은 어떻게 나왔나', summary, f'{key}_contrib')
        if on:
            with box:
                fig = go.Figure(go.Waterfall(
                    measure=['absolute'] + ['relative'] * len(contrib) + ['total'],
                    x=['평소 평균'] + list(contrib.keys()) + ['예측'],
                    y=[night['baseline']] + list(contrib.values()) + [0],
                    text=[f"{night['baseline']}℃"] + [f'{c:+.1f}' for c in contrib.values()]
                         + [f"{night['predicted_inside_temp']}℃"],
                    textposition='outside',
                    increasing={'marker': {'color': '#c26a1b'}}, decreasing={'marker': {'color': '#3b6ea5'}},
                    totals={'marker': {'color': '#1f4d2b'}}))
                fig.update_layout(height=260, yaxis_title='℃', margin=dict(t=10, b=10))
                st.plotly_chart(fig, width='stretch', key=f'{key}_contrib_fig')
                st.markdown('\n'.join(f"- **{name}** {c:+.1f}℃ ({'온도를 내림' if c < 0 else '온도를 올림'})"
                                      for name, c in sorted(contrib.items(), key=lambda kv: -abs(kv[1]))))
                st.caption('**읽는 법** · 맨 왼쪽 초록 막대 = 실제 농가 평균, 파랑 = 온도를 내린 요인, 주황 = 올린 요인, '
                           '맨 오른쪽 = 최종 예측. 막대 길이가 길수록 영향이 커요.')

    # ④ 분포 속 위치
    h = stats['inside_hist']
    share = {k: _share_below(h, preds[k]) for k in preds}
    summary = (f"실제 {crop} 농가 기록 {sum(h['counts']):,}건과 비교하면 새벽 예측은 **아래에서 {share['night']:.0f}%**, "
               f"한낮 예측은 **아래에서 {share['day']:.0f}%** 위치예요.")
    box, on = _detail_section('', f'{crop} 농가 내부 온도 분포 속 내일 예측 위치', summary, f'{key}_hist')
    if on:
        with box:
            centers = [(x + y) / 2 for x, y in zip(h['edges'][:-1], h['edges'][1:])]
            fig = go.Figure(go.Bar(x=centers, y=h['counts'], marker_color='#c9cec2', name='실제 농가 기록'))
            fig.add_vline(x=preds['night'], line_color='#1d4e89', line_width=3, annotation_text='새벽 예측')
            fig.add_vline(x=preds['day'], line_color='#b23a2b', line_width=3, annotation_text='한낮 예측')
            fig.update_layout(height=260, xaxis_title='내부 온도(℃)', yaxis_title='기록 수', margin=dict(t=20, b=10))
            st.plotly_chart(fig, width='stretch', key=f'{key}_hist_fig')
            st.caption('**읽는 법** · 회색 막대 = 그 온도였던 실제 기록 수 (높을수록 흔한 온도), 세로선 = 내일 예측. '
                       '"아래에서 10%"면 실제 기록 100번 중 10번만 그보다 추웠다는 뜻이에요.')

    # 이상 탐지 결과
    if report.get('anomaly'):
        an = report['anomaly']
        st.markdown('##### 현재 습도·CO2 이상 환경 진단 :green-badge[모델 판정]')
        if an['is_anomaly'] or an['out_of_range']:
            st.warning(' / '.join(an['out_of_range']) if an['out_of_range'] else '평소 패턴과 다른 조합이에요.')
        else:
            st.info('평소 실제 농가 패턴 범위 안이에요.')

    st.caption(f"{night['model_note']}. 난방기·보온 설정에 따라 실제 값은 달라질 수 있어요. "
               '데이터 출처: 경기도 스마트팜 농가 수집 데이터(공공데이터포털)')
    return cases



def html(*lines):
    """HTML 조각 출력. 줄 앞 공백이 4칸 이상이면 마크다운 코드블록이 되므로 공백 없이 이어 붙인다."""
    st.markdown(''.join(lines), unsafe_allow_html=True)


def page_header(kicker, title, text):
    """내부 페이지 공통 머리말: 작은 분류 문구 + 제목 + 한 줄 설명"""
    html(f'<div class="page-head"><div class="kicker">{kicker}</div><h1>{title}</h1><p>{text}</p></div>')


@st.cache_data
def _read_json(path, mtime):
    """mtime(파일 수정 시각)을 캐시 키에 넣어, 스크립트를 다시 실행해 파일이 바뀌면 새로 읽는다."""
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _load_result(path):
    # 파일이 없을 때는 캐시하지 않음 → 나중에 결과 파일이 생기면 바로 표시됨
    return _read_json(path, os.path.getmtime(path)) if os.path.exists(path) else None


def load_compare():
    """compare_models.py · mlp_model.py 실행 결과 (처음 보는 농가 기준 모델 비교표)"""
    return _load_result(PROJECT_ROOT / 'model' / 'compare_results.json')

