"""
FarmPAGO(팜파고) - Streamlit 웹 앱 (진입 파일)
실행: streamlit run app.py

구성: 상단 메뉴(st.navigation)로 3개 페이지를 오감. 로고를 누르면 홈으로 돌아감.
  app_pages/home.py      홈 (서비스 소개 · 실측 데이터 · 성능 검증)
  app_pages/forecast.py  온실 예보 (직접 입력 / AI 자동 예보 → 리포트)
  app_pages/chat.py      AI 상담 (Function Calling 챗봇)
공통 함수·상수는 ui_common.py
"""
import streamlit as st

st.set_page_config(page_title="FarmPAGO | AI 온실 예보", page_icon=':material/eco:', layout='wide')
st.logo('assets/logo.svg', size='large')

# ─────────────────────────────────────────
# 공통 스타일 (색·모서리는 .streamlit/config.toml 테마, 여기는 소개 페이지 레이아웃과 한글 폰트만)
#   실제 스마트팜 기업 사이트 패턴: 밝은 배경 · 검정 글자 · 포인트 색 1개 · 얇은 구분선 · 이모지 없음
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css');
:root {--ink:#161616; --sub:#5f625c; --mute:#8b8e86; --line:#dcdfd6; --paper:#ffffff; --green:#1f4d2b; --tint:#eef1e9;}
html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {
  font-family:'Pretendard Variable', Pretendard, -apple-system, sans-serif !important;}
/* 아이콘 폰트는 덮어쓰지 않음 (아이콘이 글자로 보이는 문제 방지) */
[data-testid="stIconMaterial"], [class*="material-symbols"] {font-family:'Material Symbols Rounded' !important;}
.block-container {max-width:1160px; word-break:keep-all;}
a {text-decoration:none !important;}
[data-testid="stHeaderActionElements"] {display:none !important;}

/* 작은 분류 문구 */
.kicker {font-size:13px; font-weight:600; color:var(--green); margin-bottom:10px;}

/* 홈: 히어로 */
.hero {padding:36px 0 4px;}
.hero-title {font-size:42px !important; line-height:1.22 !important; font-weight:700 !important; color:var(--ink);
             letter-spacing:-1.2px; margin:0 !important; padding:0 !important;}
.hero-text {font-size:15.5px; line-height:1.8; color:var(--sub); margin:0 0 14px;}
.hero-caption {font-size:12.5px; color:var(--mute); margin-top:-6px;}

/* 홈: 숫자 줄 */
.stats {display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--line); border-bottom:1px solid var(--line); margin:32px 0 0;}
.stat {padding:22px 24px; border-left:1px solid var(--line);}
.stat:first-child {border-left:none; padding-left:0;}
.stat-num {font-size:30px; font-weight:700; letter-spacing:-0.8px; color:var(--ink); line-height:1;}
.stat-num small {font-size:15px; font-weight:500; margin-left:3px; color:var(--sub);}
.stat-label {font-size:13px; color:var(--sub); margin-top:10px;}

/* 홈: 섹션 공통 */
.section {padding:64px 0 6px;}
.sec-head {display:grid; grid-template-columns:1.15fr 1fr; gap:48px; align-items:end; margin-bottom:22px;}
.sec-title {font-size:28px !important; line-height:1.3 !important; font-weight:700 !important; color:var(--ink);
            letter-spacing:-0.6px; margin:0 0 8px !important; padding:0 !important;}
.sec-text {color:var(--sub); font-size:14.5px; line-height:1.8; margin:0;}
.sec-text b {color:var(--ink); font-weight:600;}

/* 홈: 작동 방식 (연한 배경 띠) */
.band {background:var(--tint); border-radius:12px; padding:40px 40px 34px; margin-top:64px;}
.flow4 {display:grid; grid-template-columns:repeat(4,1fr); margin-top:20px; border-top:1px solid #cfd5c8;}
.flow {padding:20px 22px 0 0;}
.flow + .flow {padding-left:22px; border-left:1px solid #cfd5c8;}
.flow .num {font-size:12.5px; font-weight:600; color:var(--green); margin-bottom:14px;}
.flow h4 {font-size:16.5px !important; font-weight:700 !important; color:var(--ink); margin:0 0 8px !important; padding:0 !important;}
.flow p {font-size:13.5px; line-height:1.7; color:var(--sub); margin:0;}

/* 홈: 성능 표 */
table.perf {width:100%; border-collapse:collapse; border:none !important; border-top:1px solid var(--ink) !important;}
.perf th, .perf td {border-left:none !important; border-right:none !important; border-top:none;}
.perf th {text-align:left; font-size:12.5px; color:var(--sub); font-weight:500; padding:12px 0; border-bottom:1px solid var(--line);}
.perf td {padding:16px 0; font-size:15px; color:var(--ink); border-bottom:1px solid var(--line);}
.perf tr.best td {font-weight:700;}
.perf td.model {font-weight:600;}
.tag {font-size:11.5px; font-weight:600; color:var(--green); background:var(--tint); padding:3px 8px; border-radius:6px;
      margin-left:10px; vertical-align:middle;}
.note {font-size:12.5px; color:var(--mute); margin-top:12px;}
/* 온실 예보: 지원 작물 안내 카드 (초록 칩 = 온도 예측 가능, 흰 칩 = 매뉴얼 상담만) */
.scope {background:var(--tint); border-radius:10px; padding:14px 16px 12px; margin-top:16px;}
.scope-head {font-size:12px; font-weight:600; color:var(--green); margin-bottom:8px;}
.scope-row {display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:7px 0;}
.scope-label {font-size:12.5px; color:var(--sub); width:88px; flex-shrink:0;}
.chip {font-size:12.5px; line-height:1.4; padding:3px 11px; border-radius:999px; border:1px solid var(--line);
       color:var(--sub); background:var(--paper);}
.chip.on {background:var(--green); border-color:var(--green); color:#fff; font-weight:600;}
.scope-note {font-size:12.5px; color:var(--sub); line-height:1.65; margin-top:10px; padding-top:10px;
             border-top:1px solid var(--line);}
.scope-note b {color:var(--ink); font-weight:600;}

/* 작물 사진: 홈 작물 카드 · 예보 선택 작물 · 결과 한 줄 · 상담 안내 */
.crop-card {border:1px solid var(--line); border-radius:12px; overflow:hidden; background:var(--paper);
            transition:transform .18s ease, box-shadow .18s ease;}
.crop-card:hover {transform:translateY(-3px); box-shadow:0 10px 24px rgba(31,77,43,.12);}
.crop-card img {width:100%; aspect-ratio:4/3; object-fit:cover; display:block;}
.crop-card .cc-body {padding:12px 14px 12px;}
.crop-card .cc-name {font-size:16px; font-weight:700; color:var(--ink);}
.crop-card .cc-tag {display:inline-block; margin-top:6px; font-size:11.5px; font-weight:600; padding:2px 8px; border-radius:999px;}
.cc-tag.on {background:var(--green); color:#fff;}
.cc-tag.off {background:var(--tint); color:var(--green);}
.crop-hero {position:relative; border-radius:12px; overflow:hidden; margin-bottom:18px;}
.crop-hero img {width:100%; aspect-ratio:16/9; object-fit:cover; display:block;}
.crop-hero .ch-cap {position:absolute; left:0; right:0; bottom:0; padding:28px 16px 12px; color:#fff;
                    background:linear-gradient(transparent, rgba(0,0,0,.62));}
.crop-hero .ch-name {font-size:22px; font-weight:700; letter-spacing:-0.4px;}
.crop-hero .ch-sub {font-size:12.5px; opacity:.9; margin-top:2px;}
.persona-row {display:flex; align-items:center; gap:20px;}
.persona-img {width:112px; height:112px; border-radius:10px; object-fit:cover; flex-shrink:0;}
.thumbs {display:flex; flex-wrap:wrap; gap:8px; margin-top:8px;}
.thumb {display:flex; align-items:center; gap:6px; font-size:12px; color:var(--sub);}
.thumb img {width:30px; height:30px; border-radius:50%; object-fit:cover; border:1px solid var(--line);}
/* 결과: 온도 계기판 + 시간대별 할 일 카드 */
.thermo {margin:6px 0 18px; border-radius:14px; box-shadow:0 10px 28px rgba(31,77,43,.08);}
.thermo svg {display:block;}
.act-head {font-size:17px; font-weight:700; margin:4px 0 10px; letter-spacing:-0.3px;}
.act-badge {font-size:11.5px; font-weight:600; color:var(--green); background:var(--tint); padding:3px 8px; border-radius:6px;
             margin-left:8px; vertical-align:middle; letter-spacing:0;}
.report-link {background:var(--tint); border-radius:10px; padding:10px 14px; font-size:13.5px; margin-bottom:10px;}
.report-link b {color:var(--green);}
.acts {display:grid; grid-template-columns:repeat(4,1fr); gap:12px;}
.act {position:relative; background:var(--paper); border:1px solid var(--line); border-top:4px solid var(--c);
      border-radius:12px; padding:14px 16px 16px; box-shadow:0 6px 18px rgba(0,0,0,.05);
      transition:transform .18s ease, box-shadow .18s ease;}
.act:hover {transform:translateY(-3px); box-shadow:0 12px 26px rgba(0,0,0,.09);}
.act-top {display:flex; align-items:center; gap:6px; color:var(--c);}
.act-ic {font-size:20px !important;}
.act-when {font-size:12.5px; font-weight:600;}
.act-do {font-size:16.5px; font-weight:700; color:var(--ink); margin:8px 0 6px; line-height:1.35;}
.act-why {font-size:13px; color:var(--sub); line-height:1.6;}
.act-src {font-size:11.5px; color:var(--mute); margin:10px 0 18px; line-height:1.6;}
.photo-credit {font-size:11px; color:var(--mute); margin-top:10px; line-height:1.6;}

/* 내부 페이지 머리말 */
.page-head {padding:22px 0 16px; border-bottom:1px solid var(--line); margin-bottom:20px;}
.page-head h1 {font-size:26px !important; font-weight:700 !important; letter-spacing:-0.6px; margin:0 !important; padding:0 !important;}
.page-head p {color:var(--sub); font-size:14.5px; margin:6px 0 0;}

/* 공통 위젯 */
div[data-testid="stMetric"] {background:var(--paper); border:1px solid var(--line); border-radius:10px; padding:14px 18px;}
div[data-testid="stMetricLabel"] p {color:var(--sub); font-size:13px;}
div[data-testid="stMetricValue"] {font-weight:700; letter-spacing:-0.6px;}
.step-wrap {display:flex; align-items:center; gap:12px; margin:4px 0 20px;}
.step {font-size:13px; color:var(--mute); white-space:nowrap;}
.step.on {color:var(--ink); font-weight:600;}
.bar {height:1px; flex:1; max-width:110px; background:var(--line);}
.bar.on {background:var(--green);}
.persona {border-left:3px solid; border-radius:8px; padding:16px 20px; margin:6px 0 18px; background:var(--paper);}
.desc {color:var(--sub); font-size:13.5px; margin-top:-6px;}

/* AI 상담: 오른쪽 안내 패널 · 도구 표시 · 추천 질문 */
.side-label {font-size:12px; font-weight:600; color:var(--mute); margin-bottom:8px;}
.side-name {font-size:18px; font-weight:700; letter-spacing:-0.3px;}
.side-status {font-size:13px; color:var(--sub); margin-top:4px; display:flex; align-items:center; gap:7px;}
.dot {width:7px; height:7px; border-radius:50%; background:#b9bcb3; display:inline-block;}
.dot.on {background:#2f8a4a;}
.cap {display:flex; justify-content:space-between; gap:10px; padding:9px 0; border-bottom:1px solid var(--line); font-size:13.5px;}
.cap b {font-weight:600;} .cap span {color:var(--mute); font-size:12.5px;}
.cap.off b, .cap.off span {color:#b0b3aa;}
.guide {padding:10px 0; border-bottom:1px solid var(--line); font-size:13.5px; line-height:1.55;}
.guide b {font-weight:600;} .guide .n {color:var(--green); font-weight:700; margin-right:6px;}
.guide .ex {color:var(--sub); font-size:12.5px; margin-top:3px;}
.guide.note {border-bottom:none; color:var(--mute); font-size:12.5px;}
.tool-line {font-size:12.5px; color:var(--green); margin:6px 0 2px; font-weight:600;}
div[data-testid="stChatMessage"] {background:transparent; padding:10px 4px;}

/* 푸터 (모든 페이지 공통, 한 줄) */
.footer {margin-top:88px; border-top:1px solid var(--line); padding:22px 0 6px; display:flex; justify-content:space-between;
         gap:24px; flex-wrap:wrap; color:var(--mute); font-size:12.5px;}
.footer b {color:var(--ink);}

@media (max-width:900px) {
  .sec-head, .flow4, .stats {grid-template-columns:1fr;}
  .flow + .flow, .stat {border-left:none; padding-left:0;}
  .hero-title {font-size:32px !important;}
  .band {padding:28px 22px;}
  .persona-row {flex-direction:column; align-items:flex-start;}
  .acts {grid-template-columns:1fr 1fr;}
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# 상단 메뉴 (어느 페이지에서든 홈·예보·상담으로 이동)
# ─────────────────────────────────────────
page = st.navigation(
    [
        st.Page('app_pages/home.py', title='홈', icon=':material/home:', default=True,
                help='서비스 소개, 실측 데이터, 작동 방식, 모델 성능 검증 결과를 봅니다.'),
        st.Page('app_pages/forecast.py', title='온실 예보', icon=':material/thermostat:',
                help='내일 날씨로 새벽·한낮의 온실 내부 온도와 위험 등급을 예측합니다.'),
        st.Page('app_pages/chat.py', title='AI 상담', icon=':material/forum:',
                help='AI가 예측·진단 도구를 스스로 골라 호출하는 상담 챗봇입니다.'),
    ],
    position='top',
)
page.run()

# ── 푸터 (모든 페이지 공통)
st.markdown(
    '<div class="footer"><span><b>FarmPAGO</b> · AI 기반 스마트팜 재배 환경 예측 및 이상 징후 조기 탐지 시스템</span>'
    '<span>데이터: 경기도 스마트팜 농가 수집 데이터(공공데이터포털) · © 2026 발전하조</span></div>',
    unsafe_allow_html=True)
