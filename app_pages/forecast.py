"""온실 예보 페이지: 내일 날씨 입력(직접 / AI 자동) → 분석 → 리포트"""
import json
import streamlit as st

from tools import CROPS
from advice import report_context
from ui_common import (has_valid_api_key, has_valid_vector_store, SKY_SOLAR, MANUAL_ONLY, crop_photo, page_header, desc,
                       step_bar, html, build_report, render_report, make_persona)

HAS_KEY = has_valid_api_key()
HAS_VS = has_valid_vector_store()

page_header('Forecast', '온실 예보',
            '내일 날씨를 넣으면 새벽과 한낮의 온실 내부 온도, 위험 등급, 대응 방법을 알려 드립니다.')

if 'step' not in st.session_state:
    st.session_state.step = 1
    st.session_state.report = None
    st.session_state.mode = None

step_bar(st.session_state.step)

if st.session_state.step == 1:
    # 입력 카드 하나로 통합: 위쪽 선택으로 '직접 입력 / AI 자동 예보'를 고름 (기능·분석 로직은 기존과 동일)
    form_col, info_col = st.columns([1.35, 1], gap='large')
    with form_col:
        with st.container(border=True):
            # API 키가 있으면 'AI 자동 예보'(지역·작물만 입력)를 기본으로 → 처음 쓰는 사람도 바로 시작
            mode = st.segmented_control('입력 방식', ['AI 자동 예보', '직접 입력'],
                                        default='AI 자동 예보' if HAS_KEY else '직접 입력',
                                        key='input_mode', width='stretch')
            if mode != 'AI 자동 예보':
                desc('일기예보 앱에서 본 내일 기온과 하늘 상태만 고르면 됩니다.')
                crop = st.selectbox('작물', CROPS, key='m_crop')
                t_min, t_max = st.slider('내일 기온 범위(℃)', -20, 40, (-3, 8))
                sky = st.segmented_control('한낮 하늘 상태', list(SKY_SOLAR), default='맑음', key='m_sky') or '맑음'
                # 일사량·풍속·습도·CO2는 초보 농가가 모르는 값 → 기본값으로 두고 필요할 때만 펼쳐서 조정
                with st.expander('자세히 설정 (일사량·풍속·현재 습도·CO2)'):
                    solar = st.slider('한낮 일사량(W/㎡)', 0, 1000, SKY_SOLAR[sky],
                                      help='하늘 상태를 고르면 기본값이 정해져요. 직접 조정해도 됩니다.')
                    wind = st.slider('풍속(m/s)', 0.0, 10.0, 1.0, 0.5)
                    use_env = st.checkbox('현재 온실 습도·CO2도 진단하기')
                    hum = co2 = None
                    if use_env:
                        hum = st.slider('현재 내부 습도(%)', 0, 100, 80)
                        co2 = st.slider('현재 내부 CO2(ppm)', 200, 1500, 500)
                if st.button('분석하기', type='primary', width='stretch', key='manual_go'):
                    st.session_state.step = 2
                    st.session_state.mode = 'manual'
                    st.session_state.manual_guidance = None
                    st.session_state.params = dict(crop=crop, t_min=t_min, t_max=t_max, solar_day=solar,
                                                   wind=wind, humidity=hum, co2=co2)
                    st.rerun()
            else:
                desc('지역만 입력하면 AI가 웹에서 내일 예보를 찾아 자동으로 분석합니다.')
                region = st.text_input('지역', '평택')
                region_clean = region.strip()
                crop_ai = st.selectbox('작물', CROPS, key='a_crop')
                if not HAS_KEY:
                    st.caption('.env에 OPENAI_API_KEY를 넣으면 사용할 수 있어요.')
                elif not region_clean:
                    st.caption('지역 이름을 입력해 주세요. (예: 평택, 안성, 이천)')
                if st.button('AI에게 맡기기', type='primary', width='stretch',
                             disabled=not (HAS_KEY and region_clean), key='ai_go'):
                    st.session_state.step = 2
                    st.session_state.mode = 'ai'
                    st.session_state.manual_guidance = None
                    st.session_state.params = dict(region=region_clean, crop=crop_ai)
                    st.rerun()
    with info_col:
        # 지금 고른 작물 사진 (선택을 바꾸면 바로 바뀜)
        sel = crop_ai if mode == 'AI 자동 예보' else crop
        html(f'<div class="crop-hero"><img src="{crop_photo(sel)}" alt="{sel}">',
             f'<div class="ch-cap"><div class="ch-name">{sel}</div>',
             '<div class="ch-sub">내일 새벽·한낮 온실 온도를 예측해요</div></div></div>')
        st.markdown('##### 이렇게 분석합니다')
        st.markdown('- **새벽**: 최저기온, 일사량 0으로 내부 최저 온도 예측\n'
                    '- **한낮**: 최고기온과 하늘 상태별 일사량으로 내부 최고 온도 예측\n'
                    '- **등급**: 새벽은 실제 농가의 밤 기록, 한낮은 전체 기록과 비교\n'
                    '- **진단**: 습도·CO2를 넣으면 평소 패턴에서 벗어났는지 확인')
        st.caption('경기도 스마트팜 36곳의 실측 기록으로 학습한 랜덤포레스트 모델을 사용합니다. '
                   '난방·보온 설정에 따라 실제 값은 달라질 수 있어요.')
        chips = lambda names, on: ''.join(f'<span class="chip{" on" if on else ""}">{n}</span>' for n in names)
        html('<div class="scope"><div class="scope-head">지원 작물</div>',
             f'<div class="scope-row"><span class="scope-label">온도 예측</span>{chips(CROPS, True)}</div>',
             f'<div class="scope-row"><span class="scope-label">매뉴얼 상담만</span>{chips(MANUAL_ONLY, False)}</div>',
             '<div class="scope-note">딸기·파프리카는 바깥 날씨가 함께 적힌 기록이 없어 온도 예측 대신 ',
             '<b>AI 상담</b>에서 농진청 매뉴얼 기준 관리법을 안내해요.</div></div>')

elif st.session_state.step == 2:
    p = st.session_state.params
    with st.spinner('AI가 온실 환경을 정밀 분석하고 있어요...'):
        if st.session_state.mode == 'manual':
            st.session_state.report = build_report(**p)
            st.session_state.agent_out = None
        else:
            from agent import run_agent
            try:
                out = run_agent(f"{p['region']}에서 {p['crop']}를 키우고 있어. 내일 날씨 예보를 찾아서 "
                                f"새벽과 한낮의 온실 내부 온도를 예측하고 관리 방법을 알려줘.")
            except Exception as e:  # API 키 오류, 네트워크 오류 등
                st.error(f'AI 호출 중 오류가 발생했어요: {e}')
                st.session_state.step = 1
                st.stop()
            preds = [
                log for log in out['tool_logs']
                if log.get('name') == 'predict_inside_temp'
                and isinstance(log.get('args'), dict)
                and {'outside_temp', 'solar_radiation', 'wind_speed'}.issubset(log['args'])
                and 'error' not in (log.get('result') or {})
                and log['args'].get('crop') == p['crop']
            ]
            if len(preds) >= 2:
                preds.sort(key=lambda l: (l['args']['solar_radiation'], l['args']['outside_temp']))
                n_log, d_log = preds[0], preds[-1]
                n_args, d_args = n_log['args'], d_log['args']
                st.session_state.report = build_report(
                    p['crop'],
                    n_args['outside_temp'],
                    d_args['outside_temp'],
                    d_args['solar_radiation'],
                    d_args['wind_speed'],
                    solar_night=n_args['solar_radiation'],
                    wind_night=n_args['wind_speed'],
                    night_result=n_log['result'],
                    day_result=d_log['result'],
                )
            else:
                st.session_state.report = None
            st.session_state.agent_out = out
    st.session_state.step = 3
    st.rerun()

else:
    if st.button('← 다시 입력하기'):
        st.session_state.step = 1
        st.session_state.manual_guidance = None
        st.session_state.agent_out = None
        st.rerun()
    out = st.session_state.get('agent_out')

    def show_ai_comment():
        """AI 자동 예보일 때만: AI가 웹에서 찾은 예보와 코멘트 (결론·계기판·할 일 다음에 표시)"""
        if not out:
            return
        with st.container(border=True):
            st.markdown('##### AI 코멘트 :orange-badge[AI 생성 · 날씨는 웹 검색 결과]')
            st.markdown(out['text'].replace('~', r'\~'))
            if out['sources']:
                st.caption('출처: ' + ' · '.join(f"[{s['title'] or s['url']}]({s['url']})" if s['url'] else s['title']
                                                 for s in out['sources']))
            with st.expander('AI가 호출한 도구 보기 (Function Calling 로그)'):
                for log in out['tool_logs']:
                    st.code(f"{log['name']}({json.dumps(log['args'], ensure_ascii=False)})", language='python')

    if not st.session_state.report:
        show_ai_comment()   # 차트를 못 만든 경우에도 AI 답변은 보여 줌
    if st.session_state.report:
        cases = render_report(st.session_state.report, after_summary=show_ai_comment)

        # ── 위험 상황별 농진청 재배 매뉴얼 대응 안내 연결 (file_search)
        from agent import build_risk_manual_prompt, run_agent
        rep = st.session_state.report
        risk_q = build_risk_manual_prompt(rep)
        with st.container(border=True):
            st.markdown('##### 위험 상황별 농진청 매뉴얼 대응 안내 :green-badge[file_search RAG]')
            st.caption(
                f"새벽 **{rep['night']['level']}**({rep['night']['predicted_inside_temp']}℃) · "
                f"한낮 **{rep['day']['level']}**({rep['day']['predicted_inside_temp']}℃) 기준 "
                f"농촌진흥청 공식 {rep['crop']} 재배 매뉴얼에서 적정 온도·즉시 조치를 찾아 안내합니다."
            )
            b1, b2 = st.columns(2)
            if b1.button('농진청 매뉴얼 대응 보기', type='primary', width='stretch',
                         disabled=not (HAS_KEY and HAS_VS), key='risk_manual_btn'):
                with st.spinner('농촌진흥청 재배 매뉴얼에서 위험 상황별 대응 방안을 찾고 있어요...'):
                    st.session_state.manual_guidance = run_agent(risk_q, max_rounds=3)
            if b2.button('이 리포트로 AI 상담하기', width='stretch', icon=':material/forum:',
                         disabled=not HAS_KEY, key='risk_to_chat_btn'):
                # 리포트 요약(예측·시간대별 할 일·매뉴얼 출처)을 상담에 연결 → 첫 질문 때 AI에게만 함께 전달
                st.session_state.report_ctx = {
                    'text': report_context(rep), 'sent': False,
                    'label': f"{rep['crop']} · 새벽 {rep['night']['predicted_inside_temp']}℃ · 한낮 {rep['day']['predicted_inside_temp']}℃"}
                st.session_state.pending_q = '이 예보 리포트 기준으로 오늘 밤부터 내일까지 무엇을 해야 하는지 농진청 재배 매뉴얼 근거와 함께 알려줘.'
                st.switch_page('app_pages/chat.py')
            if not HAS_KEY:
                st.caption('.env에 OPENAI_API_KEY와 VECTOR_STORE_ID를 설정하면 매뉴얼 기반 대응 안내를 바로 볼 수 있어요.')
            elif not HAS_VS:
                st.caption('build_vector_store.py 실행 후 VECTOR_STORE_ID를 .env에 등록하면 매뉴얼 검색이 활성화됩니다.')

            mg = st.session_state.get('manual_guidance')
            if mg:
                st.markdown('---')
                st.markdown(mg['text'].replace('~', r'\~'))
                if mg.get('sources'):
                    st.caption('매뉴얼 출처: ' + ' · '.join(
                        f"[{s['title'] or s['url']}]({s['url']})" if s['url'] else s['title']
                        for s in mg['sources']
                    ))

        # ── 리포트 PDF 저장 (누르면 바로 다운로드; 패키지/폰트 환경 문제 시에도 화면 유지)
        source = '직접 입력' if st.session_state.mode == 'manual' else 'AI 웹 검색 (확인 필요)'
        mg = st.session_state.get('manual_guidance')
        comment_parts = []
        if out and out.get('text'):
            comment_parts.append(out['text'])
        if mg and mg.get('text'):
            comment_parts.append('[위험 상황별 농진청 매뉴얼 대응]\n' + mg['text'])
        pdf_comment = '\n\n'.join(comment_parts) if comment_parts else None
        pdf_sources = (out.get('sources') if out else []) + (mg.get('sources') if mg else [])
        try:
            from pdf_report import make_pdf
            pdf = make_pdf(st.session_state.report, cases, make_persona(st.session_state.report), source,
                           agent_text=pdf_comment, sources=pdf_sources)
            with st.container(border=True):
                st.markdown('##### 리포트를 PDF로 저장하시겠습니까?')
                st.caption('입력 날씨와 출처, 예측 범위, 실제 농가 기록, 할 일, 한계와 데이터 출처가 A4로 정리됩니다.')
                st.download_button('PDF로 저장', data=pdf, file_name=f"FarmPAGO_예보리포트_{st.session_state.report['crop']}.pdf",
                                   mime='application/pdf', type='primary', icon=':material/download:', key='pdf_save')
                # 저장 전에 내용을 확인할 수 있도록 같은 PDF를 화면에서 미리보기 (st.pdf → streamlit-pdf 패키지 필요)
                if st.toggle('PDF 미리보기', value=False, key='pdf_preview'):   # 처음엔 닫힘, 켜면 열림
                    try:
                        st.pdf(pdf, height=720)
                    except Exception as e:  # streamlit-pdf 미설치 등 → 저장 기능은 그대로 쓸 수 있게
                        st.caption(f'미리보기를 표시할 수 없습니다. `pip install streamlit-pdf` 후 다시 실행해 주세요. '
                                   f'({type(e).__name__}) PDF 저장 버튼은 그대로 쓸 수 있어요.')
        except Exception as e:
            st.info(f'PDF 저장 기능을 준비할 수 없습니다. (`pip install reportlab` 확인 필요 · {type(e).__name__})')
    elif out:
        st.info('AI가 예측 도구를 두 번 호출하지 않았거나 예보 숫자가 허용 범위 밖이라 차트는 생략했어요. '
                '위 코멘트를 참고해 주세요.')

