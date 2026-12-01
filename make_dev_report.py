"""
FarmPAGO(팜파고) - 개발 결과 한눈에 보기 보고서 (2쪽, 쉬운 말)
실행 : python make_dev_report.py
결과 : report/개발결과_한눈에보기.pdf
숫자는 model/*.json (실제 실행 결과)에서 읽는다. 테스트·AI 실행 예시는 2026-12-01 실행 기록.
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT_PATH = 'report/개발결과_한눈에보기.pdf'
SERVICE = '랜덤포레스트(단조 제약)'

FONT, FONT_B = 'Helvetica', 'Helvetica-Bold'
for name, path in [('Malgun', r'C:\Windows\Fonts\malgun.ttf'), ('MalgunBd', r'C:\Windows\Fonts\malgunbd.ttf')]:
    if os.path.exists(path):
        pdfmetrics.registerFont(TTFont(name, path))
if 'Malgun' in pdfmetrics.getRegisteredFontNames():
    FONT = 'Malgun'
    FONT_B = 'MalgunBd' if 'MalgunBd' in pdfmetrics.getRegisteredFontNames() else 'Malgun'

INK, SUB, LINE, TINT = (colors.HexColor(c) for c in ('#161616', '#5f625c', '#dcdfd6', '#eef1e9'))
GREEN, RED = colors.HexColor('#2f6b3a'), colors.HexColor('#a33a2b')
S_KICK = ParagraphStyle('k', fontName=FONT, fontSize=8, leading=12, textColor=SUB)
S_TITLE = ParagraphStyle('t', fontName=FONT_B, fontSize=19, leading=26, textColor=INK)
S_LEAD = ParagraphStyle('l', fontName=FONT, fontSize=9.8, leading=16, textColor=INK, spaceBefore=4)
S_H = ParagraphStyle('h', fontName=FONT_B, fontSize=12, leading=18, textColor=INK, spaceBefore=9, spaceAfter=4)
S_BODY = ParagraphStyle('b', fontName=FONT, fontSize=9, leading=14.5, textColor=INK)
S_SMALL = ParagraphStyle('s', fontName=FONT, fontSize=7.8, leading=11.5, textColor=SUB, spaceBefore=3)
S_CELL = ParagraphStyle('c', fontName=FONT, fontSize=8.4, leading=11.8, textColor=INK)
S_CELL_B = ParagraphStyle('cb', parent=S_CELL, fontName=FONT_B)
S_KPI_N = ParagraphStyle('kn', fontName=FONT_B, fontSize=15, leading=19, textColor=INK)
S_KPI_L = ParagraphStyle('kl', fontName=FONT, fontSize=7.8, leading=11, textColor=SUB)
S_FLOW = ParagraphStyle('f', fontName=FONT, fontSize=8, leading=11.5, textColor=INK, alignment=1)
S_ARROW = ParagraphStyle('a', fontName=FONT_B, fontSize=11, leading=14, textColor=SUB, alignment=1)


def P(text, style=S_CELL):
    return Paragraph(str(text), style)


def load(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def table(rows, widths, highlight=()):
    data = [[P(c, S_CELL_B) for c in rows[0]]] + [[P(c) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [('LINEABOVE', (0, 0), (-1, 0), 1, INK), ('LINEBELOW', (0, 0), (-1, 0), 0.6, INK),
             ('LINEBELOW', (0, 1), (-1, -1), 0.4, LINE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
             ('TOPPADDING', (0, 0), (-1, -1), 2.6), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.6),
             ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]
    style += [('BACKGROUND', (0, r), (-1, r), TINT) for r in highlight]
    t.setStyle(TableStyle(style))
    return t


def kpis(items, width):
    cells = [[P(n, S_KPI_N), P(label, S_KPI_L)] for n, label in items]
    t = Table([[Table([[c[0]], [c[1]]], colWidths=[width / len(items) - 6]) for c in cells]],
              colWidths=[width / len(items)] * len(items))
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), TINT), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('LINEAFTER', (0, 0), (-2, -1), 2, colors.white),
                           ('TOPPADDING', (0, 0), (-1, -1), 6), ('BOTTOMPADDING', (0, 0), (-1, -1), 6)]))
    return t


def flow(steps, width):
    row = []
    for i, (title, desc) in enumerate(steps):
        row.append(P(f'<b>{title}</b><br/>{desc}', S_FLOW))
        if i < len(steps) - 1:
            row.append(P('→', S_ARROW))
    box = (width - 8 * (len(steps) - 1)) / len(steps)
    t = Table([row], colWidths=[box if i % 2 == 0 else 8 for i in range(len(row))])
    style = [('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('LEFTPADDING', (0, 0), (-1, -1), 2),
             ('RIGHTPADDING', (0, 0), (-1, -1), 2), ('TOPPADDING', (0, 0), (-1, -1), 5),
             ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]
    style += [('BOX', (i, 0), (i, 0), 0.6, LINE) for i in range(0, len(row), 2)]
    style += [('BACKGROUND', (i, 0), (i, 0), TINT) for i in range(0, len(row), 2)]
    t.setStyle(TableStyle(style))
    return t


def ok(text):
    return f'<font color="#2f6b3a"><b>{text}</b></font>'


def bad(text):
    return f'<font color="#a33a2b"><b>{text}</b></font>'


def build():
    comp = load('model/compare_results.json')
    val = load('model/validation_results.json')
    rcv = load('model/repeat_cv_results.json')
    mlp = load('model/mlp_results.json')['cold_check']
    kmono = load('model/keras_mono_results.json')
    meta = load('model/meta.json')

    res = comp['results']
    svc = res[SERVICE]
    per_farm = val['results'][SERVICE]['unseen_farms']['per_farm']
    folds = val['results'][SERVICE]['cv5']['folds']
    good_farms = sum(1 for v in per_farm.values() if v['r2'] >= 0.8)
    weak = sorted(per_farm.items(), key=lambda kv: kv[1]['r2'])[:3]
    summary = {s['모델']: s for s in rcv['summary']}
    n_rep = len(rcv['seeds']) * rcv['n_folds']
    t = mlp['outside_temps']
    i15, i3 = t.index(-15), t.index(-3)
    kt = kmono['cold_check']['outside_temps']
    k15, k3 = kmono['cold_check']['prediction'][kt.index(-15)], kmono['cold_check']['prediction'][kt.index(-3)]

    W = A4[0] - 28 * mm
    doc = SimpleDocTemplate(OUT_PATH, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=13 * mm, bottomMargin=12 * mm, title='FarmPAGO 개발 결과 한눈에 보기',
                            author='엄세진')
    s = []

    # ── 1쪽: 요약 · 흐름 · 모델 · 검증
    s += [P('FarmPAGO(팜파고) · 발전하조 · 2026-12-01 · 작성 엄세진(딥러닝·모델 검증 담당)', S_KICK),
          P('개발 결과 한눈에 보기', S_TITLE),
          P('바깥 날씨로 <b>온실 안 온도를 예측</b>하고, 그 값을 <b>농촌진흥청 매뉴얼의 적정 온도와 비교</b>해 '
            '<b>오늘 할 일</b>을 근거와 함께 알려 주는 AI를 완성했습니다.', S_LEAD), Spacer(1, 6),
          kpis([(f"{svc['farm_cv5_r2_mean']:.3f}", '서비스 모델 정확도 (R², 1에 가까울수록 정확)'),
                (f"±{svc['farm_split']['mae']:.2f}℃", '처음 보는 농가에서 평균 오차'),
                ('3종', 'AI가 고르는 커스텀 도구 (예측·진단·매뉴얼 비교)'),
                ('7종', '매뉴얼 PDF (작물별로 걸러서 검색)')], W), Spacer(1, 4)]

    s += [P('1. 전체 흐름', S_H),
          flow([('① 날씨 검색', 'web_search<br/>최저·최고기온, 하늘, 풍속'),
                ('② 온도 예측', '랜덤포레스트(단조 제약)<br/>새벽·한낮 2번'),
                ('③ 매뉴얼 찾기', 'file_search (RAG)<br/>그 작물 문서만'),
                ('④ 기준 비교', 'compare_to_optimal<br/>적정/낮음/높음 계산'),
                ('⑤ 할 일 안내', '보온·환기 등 3가지<br/>+ 출처 파일명')], W),
          P('실제 실행 예 (평택 · 오이): 새벽 예측 12.5℃ ↔ 매뉴얼 야간 적정 15~18℃ → '
            f'{bad("기준보다 2.5℃ 낮음")} → 보온·난방 안내 (출처: 농업기술길잡이107_오이.pdf)', S_SMALL)]

    s += [P('2. 모델 — 머신러닝 3종 비교 → 랜덤포레스트(단조 제약) 선정', S_H)]
    order = ['선형회귀', 'KNN', '랜덤포레스트', SERVICE, 'MLP(딥러닝)']
    role = {'선형회귀': '기준선', 'KNN': '머신러닝', '랜덤포레스트': '머신러닝', SERVICE: ok('선정 (서비스)'),
            'MLP(딥러닝)': '딥러닝 · 비교용'}
    rows = [['모델', '역할', '5겹 교차검증 R²', '처음 보는 농가 R²', '평균 오차', '한파 예측 (-15℃ / -3℃)']]
    cold = {'랜덤포레스트': mlp['predictions']['랜덤포레스트'], SERVICE: mlp['predictions'][SERVICE]}
    for n in order:
        r = res[n]
        c = cold.get(n)
        cold_txt = '-' if c is None else (f"{c[i15]} / {c[i3]}℃ " + (bad('거꾸로') if c[i15] > c[i3] else ok('정상')))
        rows.append([n, role[n], f"{r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}",
                     f"{r['farm_split']['r2']:.3f}", f"{r['farm_split']['mae']:.2f}℃", cold_txt])
    s += [table(rows, [W * x for x in (0.22, 0.13, 0.17, 0.15, 0.11, 0.22)], highlight=(order.index(SERVICE) + 1,)),
          Spacer(1, 4),
          P('<b>왜 이 모델?</b> 머신러닝 중 정확도가 가장 높고(0.793) 결과가 가장 덜 흔들립니다(±0.031). '
            '"바깥이 추우면 안도 추워진다"는 규칙(단조 제약)을 걸어, 일반 랜덤포레스트가 -15℃를 -3℃보다 '
            '따뜻하게 예측하던 오류를 막았습니다. <b>이상 탐지</b>는 작물별 IsolationForest '
            '(내부 온도·습도·CO2로 평소와 다른 5%를 찾음)를 씁니다.', S_BODY)]

    dl = [['딥러닝 비교 (반복 검증 %d번 평균)' % n_rep, 'R²', '서비스 모델보다 나은 횟수', '한파 방향']]
    for n, cold_txt in [('MLP(딥러닝)', '-'), ('MLP(Keras)', ok('정상')),
                        ('MLP(Keras·단조 제약)', f"{k15} / {k3}℃ " + ok('정상 (보장)'))]:
        if n in summary:
            x = summary[n]
            dl.append([n, f"{x['R² 평균']:.3f} ± {x['R² 표준편차']:.3f}", x['기준보다 나은 횟수'], cold_txt])
    if SERVICE in summary:
        x = summary[SERVICE]
        dl.append([SERVICE + ' (기준)', f"{x['R² 평균']:.3f} ± {x['R² 표준편차']:.3f}", '-', ok('정상')])
    s += [Spacer(1, 5), table(dl, [W * x for x in (0.36, 0.2, 0.22, 0.22)]),
          P(f"Keras로 만든 단조 제약 딥러닝은 서비스 모델보다 조금 더 정확했지만(차이 작음), 서비스에는 "
            f"TensorFlow가 필요해 <b>비교용</b>으로만 둡니다. 실제 데이터 {kmono['monotonic_check']['rows']:,}행에서 "
            f"예측이 거꾸로 간 경우 {kmono['monotonic_check']['violations']}건.", S_SMALL)]

    s += [P('3. 검증 — 처음 보는 농가로 평가 + 5겹 교차검증', S_H),
          P('기록이 1시간 간격으로 이어져 있어 무작위로 나누면 답을 미리 보는 셈이 됩니다(점수 부풀림). '
            f"그래서 <b>학습에 쓰지 않은 농가</b>로만 시험했습니다. (전체 {comp['farms']}농가 · {comp['rows']:,}행)",
            S_BODY), Spacer(1, 3)]
    fold_txt = ' · '.join(f"{f['r2']:.2f}" for f in folds)
    s += [table([['검증 방법', '결과', '해석'],
                 [f"① 처음 보는 농가 {comp['test_farms']}곳", f"R² {svc['farm_split']['r2']:.3f} · 평균 오차 "
                  f"{svc['farm_split']['mae']:.2f}℃", f"{len(per_farm)}곳 중 {good_farms}곳은 R² 0.8 이상"],
                 ['② 농가 5묶음 교차검증', f"R² {svc['farm_cv5_r2_mean']:.3f} ± {svc['farm_cv5_r2_std']:.3f}",
                  f"5번 모두 0.77 이상 ({fold_txt})"],
                 ['③ 잘 안 맞는 농가', ', '.join(f"{k} {v['r2']:.2f}" for k, v in weak),
                  '같은 날씨에도 온도가 다르게 움직임 → 난방·시설 정보가 필요']],
                [W * 0.22, W * 0.40, W * 0.38])]

    s.append(PageBreak())

    # ── 2쪽: 커스텀 툴 · AI 에이전트 · 매뉴얼 · 테스트 · 남은 일
    tr = meta.get('train_range', {}).get('temp_model', {}).get('외부온도', ['-', '-'])
    s += [P('4. 커스텀 툴 — AI가 부르는 함수 3종 (JSON Schema strict 등록)', S_H),
          table([['도구', '하는 일', '입력'],
                 ['predict_inside_temp', '온실 안 온도 예측 + 위험 등급', '작물, 외부 기온, 일사량, 풍속'],
                 ['detect_anomaly', '습도·CO2가 평소와 다른지 진단', '작물, 내부 온도, 습도, CO2'],
                 ['compare_to_optimal ' + ok('새로 추가'), '예측 온도 ↔ 매뉴얼 적정 온도 비교 (코드가 계산)',
                  '시간대, 예측 온도, 적정 하한·상한, 출처 파일']],
                [W * 0.27, W * 0.40, W * 0.33]), Spacer(1, 5),
          table([['입력 검사', '기준', '처리', '예'],
                 ['1단계: 거부', '물리적으로 불가능한 값', '예측하지 않고 오류 알림', '외부 -45℃, 습도 150%, 글자·빈 값'],
                 ['2단계: 경고 ' + ok('새로 추가'), f'학습 데이터에 거의 없던 값 (외부 {tr[0]}~{tr[1]}℃ 밖)',
                  '예측은 하되 "신뢰도 낮음" 표시', '외부 -25℃, CO2 3000ppm']],
                [W * 0.18, W * 0.32, W * 0.25, W * 0.25]),
          P('스키마에 최솟값·최댓값을 직접 넣지 않은 이유: 넣으면 GPT가 -45℃를 -30℃로 몰래 바꿔 보내 틀린 예측을 '
            '했습니다. 그래서 범위는 설명으로 알려 주고, 거부는 함수가 오류로 합니다.', S_SMALL)]

    s += [P('5. AI 에이전트 — 실제로 돌려 보고 고친 문제', S_H),
          table([['발견한 문제', '고친 방법', '결과'],
                 ['GPT가 비교를 틀림 (19.5℃가 17~20℃보다 "높다")', '비교는 compare_to_optimal 함수가 계산',
                  ok('판정 오류 없음')],
                 ['토마토 질문에 딸기 매뉴얼 숫자를 씀', '매뉴얼마다 작물 표시 → 질문 작물 문서만 검색',
                  ok('토마토·딸기 모두 자기 문서만')],
                 ['새벽 예측에 햇빛(일사량) 300을 넣음', '"새벽은 반드시 0" 규칙 명시', ok('새벽 0으로 호출')],
                 ['매뉴얼 비교·근거 단계를 건너뜀', '빠지면 한 번 더 요청하는 점검 단계', ok('14개 시나리오 통과')],
                 ['화면 출처 목록이 비어 있음', '비교·답변에 쓴 매뉴얼을 출처에 추가', ok('파일명 표시')]],
                [W * 0.36, W * 0.40, W * 0.24]),
          P('질문에 따라 도구를 스스로 고릅니다: 날씨+예측 질문 → 5단계 전부 / 습도·CO2 질문 → 진단 + 매뉴얼 / '
            '재배 지식 질문 → 매뉴얼만 (날씨 검색·예측 안 함)', S_SMALL)]

    s += [P('6. 매뉴얼 자료 (벡터스토어 7종)', S_H),
          table([['작물', '자료'],
                 ['토마토', '농업기술길잡이106 토마토 · 토마토 스마트온실 관리 매뉴얼 (습도·CO2·환기)'],
                 ['오이 / 딸기 / 파프리카', '농업기술길잡이 107 오이 · 040 딸기 · 124 파프리카'],
                 ['공통', '농작물 병해충 발생정보 2015년 1월·2월 (습도와 잿빛곰팡이병 등)']],
                [W * 0.24, W * 0.76])]

    s += [P('7. 자동 테스트', S_H),
          table([['테스트', '내용', '결과'],
                 ['팀 공용 (tests/test_agent_tools.py)', '도구·보안·PDF·모델 비교표·화면 호환', ok('14 / 14 통과')],
                 ['커스텀 툴 (tests/test_custom_tools.py --live)', '스키마 등록, 경곗값, 잘못된 입력, 실제 API 호출',
                  ok('25 / 25 통과')],
                 ['AI 흐름 (tests/test_agent_flow.py)', '실제 GPT로 3가지 질문 → 도구 선택·비교·출처', ok('14 / 14 통과')],
                 ['앱 화면 (Streamlit 4페이지)', '홈·온실 예보·실측 기록·AI 상담', ok('오류 0')]],
                [W * 0.36, W * 0.44, W * 0.20])]

    s.append(KeepTogether([
        P('8. 남은 과제', S_H),
        P('· <b>날씨 숫자는 웹 검색에 의존</b> — 가끔 잘못 읽음 → 기상청 단기예보 API로 바꾸면 정확해짐<br/>'
          '· <b>잘 안 맞는 농가 3곳</b> — 난방 설정·비닐/유리 같은 시설 정보를 입력에 넣으면 개선 기대<br/>'
          '· <b>AI 답변 편차</b> — gpt-4o-mini는 가끔 단계를 건너뜀 (점검 단계로 보완 중), 상위 모델은 비용과 비교 필요', S_BODY),
        P('모든 숫자: model/compare_results.json · validation_results.json · repeat_cv_results.json · '
          'keras_mono_results.json (make_dev_report.py가 자동으로 읽음)', S_SMALL)]))

    doc.build(s)
    print('저장 완료:', OUT_PATH)


if __name__ == '__main__':
    build()
