"""홈 페이지: 서비스 소개 + 실측 데이터 + 작동 방식 + 성능 검증"""
import streamlit as st
import plotly.graph_objects as go

from tools import CROPS
from ui_common import M, html, load_samples

# ── 히어로: 왼쪽 제목 / 오른쪽 설명 + 시작 버튼
left, right = st.columns([1.15, 1], gap='large', vertical_alignment='bottom')
with left:
    html('<div class="hero">',
         '<div class="kicker">스마트팜 실측 데이터 기반 AI</div>',
         '<h1 class="hero-title">내일 날씨로<br>온실 안을 미리 봅니다</h1></div>')
with right:
    html('<p class="hero-text">한파 예보가 나와도 온실 안이 몇 도까지 떨어질지는 알기 어렵습니다. ',
         f'FarmPAGO는 실제 스마트팜 {M["total_farms"]}곳의 실측 센서 기록으로 학습한 모델로 ',
         '내일 새벽과 한낮의 온실 내부 온도를 예측하고, 평소와 다른 환경을 찾아 보온·난방을 미리 준비하도록 돕습니다.</p>')
    with st.container(horizontal=True):
        if st.button('온실 예보 시작', type='primary', icon=':material/arrow_forward:', key='hero_start'):
            st.switch_page('app_pages/forecast.py')
        if st.button('AI 상담', icon=':material/forum:', key='hero_chat'):
            st.switch_page('app_pages/chat.py')

# ── 실제 농가 7일 실측 그래프 (스톡 사진 대신 우리 데이터)
hero = load_samples()
hero = hero[hero['품목'] == '오이'].reset_index(drop=True)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hero['시간'], y=hero['외부온도'], name='외부 온도', line=dict(color='#a7aba0', width=1.5),
                         fill='tozeroy', fillcolor='rgba(167,171,160,0.12)'))
fig.add_trace(go.Scatter(x=hero['시간'], y=hero['온도_내부'], name='온실 내부 온도', line=dict(color='#1f4d2b', width=2.2)))
fig.update_layout(height=300, margin=dict(t=10, b=30, l=40, r=10), showlegend=True,
                  legend=dict(orientation='h', x=0, y=1.1, font=dict(size=12)),
                  xaxis=dict(title=None, showgrid=False, ticksuffix='h', linecolor='#c9cec2'),
                  yaxis=dict(title=None, ticksuffix='℃', gridcolor='#e4e6de', zeroline=False))
st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
html(f'<div class="hero-caption">실측 데이터 · {hero["농가"].iloc[0]} 농가 · {len(hero)}시간 · 1시간 간격 기록</div>')

# ── 숫자 줄
html('<div class="stats">',
     f'<div class="stat"><div class="stat-num">{M["total_farms"]}<small>곳</small></div><div class="stat-label">학습한 실제 스마트팜 농가</div></div>',
     f'<div class="stat"><div class="stat-num">{M["train_rows"] / 10000:.1f}<small>만 건</small></div><div class="stat-label">시간별 센서 기록</div></div>',
     f'<div class="stat"><div class="stat-num">±{M["mae"]}<small>℃</small></div><div class="stat-label">처음 보는 농가 기준 평균 오차</div></div>',
     f'<div class="stat"><div class="stat-num">{len(CROPS)}<small>종</small></div><div class="stat-label">{" · ".join(CROPS)}</div></div>',
     '</div>')

# ── 서비스 2가지 (각 카드에서 해당 페이지로 이동)
html('<div class="section"><div class="kicker">Service</div>',
     '<h2 class="sec-title">농가가 매일 확인할 두 가지 화면</h2></div>')
SERVICES = [
    ('app_pages/forecast.py', '온실 예보', ':material/thermostat:',
     '최저·최고기온과 하늘 상태를 넣으면 새벽과 한낮의 내부 온도, 위험 등급, 해야 할 일을 알려 드립니다.'),
    ('app_pages/chat.py', 'AI 상담', ':material/forum:',
     '질문하면 AI가 온도 예측 모델, 이상 환경 진단, 날씨 검색 중 필요한 것을 골라 근거와 함께 답합니다.'),
]
for col, (path, title, icon, text) in zip(st.columns(2), SERVICES):
    with col.container(border=True, height='stretch'):
        st.markdown(f'##### {icon} {title}')
        st.caption(text)
        st.page_link(path, label=f'{title} 바로가기', icon=':material/arrow_forward:')

# ── 작동 방식 (연한 배경 띠)
html('<div class="band"><div class="kicker">How it works</div>',
     '<h2 class="sec-title">공공 실측 데이터에서 내일의 리포트까지</h2><div class="flow4">',
     '<div class="flow"><div class="num">01</div><h4>실측 데이터</h4>',
     '<p>경기도 스마트팜 농가 수집 데이터(공공데이터포털)를 정제해 외부 날씨와 온실 내부 온도의 관계를 학습합니다.</p></div>',
     '<div class="flow"><div class="num">02</div><h4>예측 모델</h4>',
     '<p>머신러닝 3종(선형회귀·KNN·랜덤포레스트)과 딥러닝(MLP)을 같은 조건으로 비교해 모델을 고르고, IsolationForest로 이상 환경을 찾습니다.</p></div>',
     '<div class="flow"><div class="num">03</div><h4>AI 에이전트</h4>',
     '<p>OpenAI Function Calling으로 예측 모델을 도구처럼 호출하고, 웹 검색과 농진청 재배 매뉴얼 검색을 함께 활용합니다.</p></div>',
     '<div class="flow"><div class="num">04</div><h4>맞춤 리포트</h4>',
     '<p>예측 온도, 위험 등급, 온실 유형, 대응 방법을 한 장의 리포트로 정리합니다.</p></div>',
     '</div></div>')
