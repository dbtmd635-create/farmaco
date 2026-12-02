"""
FarmPAGO(팜파고) - 예보 리포트 PDF 만들기
reportlab(PDF) + matplotlib(차트 이미지, 수업에서 쓴 시각화 도구)
한글 폰트: Windows 기본 '맑은 고딕'을 PC에서 읽어 쓴다 (폰트 파일을 프로젝트에 넣지 않음)
"""
import io
from xml.sax.saxutils import escape  # AI 답변 속 <, & 같은 글자가 PDF 서식으로 오인되지 않게
import os
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # 화면 없이 이미지로만 그림
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from tools import META
from advice import action_plan, manual_temps, tone

# 한글 폰트 등록 (없으면 기본 폰트 → 한글이 깨질 수 있음)
FONT, FONT_B = 'Helvetica', 'Helvetica-Bold'
for name, path in [('Malgun', r'C:\Windows\Fonts\malgun.ttf'), ('MalgunBd', r'C:\Windows\Fonts\malgunbd.ttf')]:
    if os.path.exists(path):
        pdfmetrics.registerFont(TTFont(name, path))
if 'Malgun' in pdfmetrics.getRegisteredFontNames():
    FONT = 'Malgun'
    FONT_B = 'MalgunBd' if 'MalgunBd' in pdfmetrics.getRegisteredFontNames() else 'Malgun'
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

GREEN, INK, SUB, LINE = colors.HexColor('#1f4d2b'), colors.HexColor('#161616'), colors.HexColor('#5f625c'), colors.HexColor('#dcdfd6')
S_TITLE = ParagraphStyle('t', fontName=FONT_B, fontSize=18, leading=24, textColor=INK)
S_H = ParagraphStyle('h', fontName=FONT_B, fontSize=12, leading=18, textColor=INK, spaceBefore=10, spaceAfter=4)
S_BODY = ParagraphStyle('b', fontName=FONT, fontSize=9.5, leading=15, textColor=INK)
S_SMALL = ParagraphStyle('s', fontName=FONT, fontSize=8.5, leading=13, textColor=SUB)


def _table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ('FONT', (0, 0), (-1, -1), FONT, 9), ('FONT', (0, 0), (-1, 0), FONT_B, 9),
        ('TEXTCOLOR', (0, 0), (-1, 0), SUB), ('LINEBELOW', (0, 0), (-1, 0), 0.8, INK),
        ('LINEBELOW', (0, 1), (-1, -1), 0.4, LINE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return t


def _range_chart(report):
    """새벽·한낮 예측 범위(±오차) vs 실제 농가 평소 범위(25~75%) 비교 차트"""
    mae = META['metrics']['mae']
    st = META['crop_stats'][report['crop']]
    night_ref = st.get('온도_내부_밤', st['온도_내부'])
    rows = [('새벽', report['night']['predicted_inside_temp'], night_ref), ('한낮', report['day']['predicted_inside_temp'], st['온도_내부'])]
    fig, ax = plt.subplots(figsize=(6.4, 1.7), dpi=200)
    for i, (label, v, ref) in enumerate(rows):
        ax.barh(i, ref['p75'] - ref['p25'], left=ref['p25'], height=0.5, color='#e6ede3', label='실제 농가 평소 범위' if i == 0 else None)
        ax.errorbar(v, i, xerr=mae, fmt='o', color='#1f4d2b', capsize=5, label='예측 (±평균 오차)' if i == 0 else None)
        ax.text(v, i + 0.33, f'{v}℃', ha='center', fontsize=8, color='#1f4d2b')
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_xlabel('온실 내부 온도(℃)', fontsize=8)
    ax.tick_params(labelsize=8)
    ax.invert_yaxis()
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)  # 막대를 가리지 않게 위쪽에
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf


def _thermo_chart(report):
    """화면 계기판과 같은 내용: 바깥 온도(새벽·한낮) vs 온실 안 예측 온도 + 매뉴얼 적정 범위(초록 띠)"""
    mt = manual_temps(report['crop'])
    inp, n, d = report['inputs'], report['night']['predicted_inside_temp'], report['day']['predicted_inside_temp']
    bars = [('바깥 새벽', inp['최저기온'], '#a7aba0', None), ('바깥 한낮', inp['최고기온'], '#a7aba0', None),
            ('온실 새벽', n, tone(n, *mt['night']), mt['night']), ('온실 한낮', d, tone(d, *mt['day']), mt['day'])]
    fig, ax = plt.subplots(figsize=(6.4, 2.0), dpi=200)
    for i, (label, v, color, band) in enumerate(bars):
        if band:
            ax.add_patch(plt.Rectangle((i - 0.38, band[0]), 0.76, band[1] - band[0], color='#2f8a4a', alpha=0.22, lw=0))
            ax.text(i + 0.42, (band[0] + band[1]) / 2, f'적정\n{band[0]}~{band[1]}℃', fontsize=6.5, color='#1f4d2b', va='center')
        ax.bar(i, v, width=0.34, color=color, bottom=0)
        ax.text(i, v + (1.2 if v >= 0 else -3.2), f'{v}℃', ha='center', fontsize=8.5, color=color, fontweight='bold')
    ax.axhline(0, color='#c9cec2', lw=0.8)
    ax.axvspan(1.5, 3.6, color='#eef5ec', zorder=0)
    ax.text(2.5, 39, '온실 안 (모델 예측)', ha='center', fontsize=7.5, color='#1f4d2b')
    ax.text(0.5, 39, '바깥 (내일 예보)', ha='center', fontsize=7.5, color='#5f625c')
    ax.set_xticks(range(4), [b[0] for b in bars])
    ax.set_ylim(min(-10, inp['최저기온'] - 4), 42)
    ax.set_xlim(-0.6, 3.9)
    ax.set_ylabel('℃', fontsize=8)
    ax.tick_params(labelsize=8)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf


def make_pdf(report, cases, persona, source, agent_text=None, sources=None):
    """리포트 PDF를 bytes로 돌려준다. source: 날씨 입력 출처('직접 입력' 또는 'AI 웹 검색')"""
    mae = META['metrics']['mae']
    crop, night, day, inp = report['crop'], report['night'], report['day'], report['inputs']
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="FarmPAGO 온실 예보 리포트")
    W = A4[0] - 36 * mm
    story = [
        Paragraph("FarmPAGO 온실 예보 리포트", S_TITLE),
        Paragraph(f'작물: {crop} · 생성: {datetime.now():%Y-%m-%d %H:%M} · 스마트팜 실측 데이터 기반', S_SMALL),
        Spacer(1, 6),

        Paragraph('1. 입력한 내일 날씨', S_H),
        _table([['항목', '값', '출처'],
                ['최저기온 / 최고기온', f"{inp['최저기온']}℃ / {inp['최고기온']}℃", source],
                ['한낮 일사량', f"{inp['한낮 일사량']} W/㎡", source],
                ['풍속', f"새벽 {inp['새벽 풍속']} / 한낮 {inp['풍속']} m/s" if '새벽 풍속' in inp else f"{inp['풍속']} m/s", source]], [W * 0.35, W * 0.35, W * 0.30]),

        Paragraph('2. 온실 내부 온도 예측 [모델 예측]', S_H),
        _table([['구분', '예측', '참고 구간 (±MAE)', '위험 등급', '비교 기준'],
                ['새벽', f"{night['predicted_inside_temp']}℃",
                 f"{night['predicted_inside_temp'] - mae:.1f} ~ {night['predicted_inside_temp'] + mae:.1f}℃", night['level'], night.get('reference_basis', '')],
                ['한낮', f"{day['predicted_inside_temp']}℃",
                 f"{day['predicted_inside_temp'] - mae:.1f} ~ {day['predicted_inside_temp'] + mae:.1f}℃", day['level'], day.get('reference_basis', '')]],
               [W * 0.12, W * 0.14, W * 0.26, W * 0.18, W * 0.30]),
        Spacer(1, 4),
        Image(_range_chart(report), width=W, height=W * 1.7 / 6.4),
    ]
    if night.get('caution'):
        story.append(Paragraph('※ ' + night['caution'], S_SMALL))

    # 온도 계기판 + 시간대별 할 일 (화면과 같은 내용, 농진청 매뉴얼 근거)
    plan = action_plan(report)
    story += [Paragraph('3. 온도 계기판과 시간대별 할 일 [농진청 매뉴얼 권장]', S_H),
              Image(_thermo_chart(report), width=W, height=W * 2.0 / 6.4), Spacer(1, 4)]
    cell = lambda t, bold=False: Paragraph(escape(t), ParagraphStyle('c', parent=S_BODY, fontName=FONT_B if bold else FONT, fontSize=9, leading=13))
    rows = [['시간대', '할 일', '이유 · 근거']] + [[cell(when), cell(do, True), cell(why)] for _, when, _, do, why in plan['cards']]
    t = _table(rows, [W * 0.24, W * 0.28, W * 0.48])
    t.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP')] +
                          [('LINEBEFORE', (0, i), (0, i), 3, colors.HexColor(c)) for i, (_, _, c, _, _) in enumerate(plan['cards'], start=1)]))
    story += [t, Paragraph(escape(plan['source']), S_SMALL)]

    story += [Paragraph('4. 비슷한 날씨였던 실제 농가 기록 [실측 기록]', S_H)]
    rows = [['구분', '외부 조건', '실제 내부 온도 중앙값', '보통 범위', '기록 수 / 농가']]
    for key, label, t in [('night', '새벽', inp['최저기온']), ('day', '한낮', inp['최고기온'])]:
        cs = cases.get(key, {'n': 0})
        if cs['n'] >= 10:
            rows.append([label, f'외부 {t}℃ ±1℃', f"{cs['median']}℃", f"{cs['p25']} ~ {cs['p75']}℃", f"{cs['n']:,}건 / {cs['farms']}곳"])
        else:
            rows.append([label, f'외부 {t}℃', '비교 불가', '-', f"{cs['n']}건 (기록 부족)"])
    story.append(_table(rows, [W * 0.12, W * 0.22, W * 0.24, W * 0.20, W * 0.22]))

    title, _, text = persona
    story += [Paragraph('5. 온실 유형', S_H), Paragraph(f'<b>{title}</b> — {text}', S_BODY)]
    if report.get('anomaly'):
        a = report['anomaly']
        msg = ' / '.join(a['out_of_range']) if a['out_of_range'] else ('평소 패턴과 다른 조합' if a['is_anomaly'] else '평소 실제 농가 패턴 범위 안')
        story.append(Paragraph(f'현재 습도·CO2 진단 [모델 판정]: {msg}', S_BODY))

    if agent_text:
        story += [Paragraph('6. AI 코멘트 [AI 생성 · 숫자는 위 표 기준]', S_H),
                  Paragraph(escape(agent_text.replace('**', '')).replace('\n', '<br/>'), S_BODY)]
    if sources:
        labels = []
        for s in sources:
            label = s.get('title') or s.get('url', '') if isinstance(s, dict) else str(s)
            if label and label not in labels:
                labels.append(label)
        if labels:
            story.append(Paragraph('참고 매뉴얼·웹 출처: ' + escape(' · '.join(labels)), S_SMALL))

    story += [Spacer(1, 10),
              Paragraph(f"한계: {night['model_note']}. 난방기·보온 설정 정보가 없어 평균적인 스마트팜 운영 기준 예측입니다.", S_SMALL),
              Paragraph('데이터 출처: 경기도 스마트팜 농가 수집 데이터 (공공데이터포털, 이용허락범위 제한 없음)', S_SMALL)]
    doc.build(story)
    return buf.getvalue()
