"""
[FarmPAGO(팜파고) - ⑥ AI 에이전트 흐름 검증 (실제 OpenAI API 호출)]
GPT가 질문에 맞는 도구를 스스로 고르고,
  날씨(web_search) → 내부 온도 예측(predict_inside_temp) → 매뉴얼 적정 온도 비교(file_search, RAG) → 근거 있는 할 일
순서로 답하는지 시나리오 3개로 확인한다.

실행 : python tests/test_agent_flow.py   (API 비용 발생, 약 1~2분)
※ GPT 답변은 매번 조금씩 달라질 수 있어, 도구 선택·숫자 근거·출처처럼 반드시 지켜야 할 것만 검사한다.
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402

MANUALS = {p.name for p in (ROOT / 'docs').glob('*.pdf')}


def names(out):
    return [log['name'] for log in out['tool_logs']]


def check(no, title, cond, detail=''):
    print(f"[{'PASS' if cond else 'FAIL'} {no:02d}] {title}" + (f'  → {detail}' if detail else ''))
    return bool(cond)


def show(out):
    print('\n  ── 도구 호출 순서')
    for log in out['tool_logs']:
        r = log['result']
        if log['name'] == 'file_search':
            top = ', '.join(f"{h['file']}({h['score']})" for h in r.get('hits', [])[:3])
            print(f"   · file_search {log['args']['queries']} → {top}")
        elif log['name'] == 'web_search':
            print(f"   · web_search {log['args']['query']!r}")
        else:
            res = r.get('predicted_inside_temp', r.get('is_anomaly', r.get('summary', r.get('error'))))
            print(f"   · {log['name']}({log['args']}) → {res}")
    print('  ── 답변\n' + '\n'.join('   ' + line for line in out['text'].splitlines()))
    print('  ── 출처:', [s['title'] or s['url'] for s in out['sources']], '\n')


if __name__ == '__main__':
    ok = []

    # 시나리오 1: 지역 + 내일 날씨 → 전체 흐름
    print('=== 시나리오 1: "평택 오이, 내일 날씨로 새벽·한낮 온실 온도 예측 + 관리 방법" ===')
    out = agent.run_agent('평택에서 오이를 키우고 있어. 내일 날씨 예보를 찾아서 새벽과 한낮의 온실 내부 온도를 '
                          '예측하고 관리 방법을 알려줘.')
    show(out)
    n = names(out)
    preds = [l for l in out['tool_logs'] if l['name'] == 'predict_inside_temp']
    ok.append(check(1, 'web_search로 날씨 검색', 'web_search' in n))
    ok.append(check(2, 'predict_inside_temp 새벽(일사량 0)·한낮 2회 호출',
                    len(preds) >= 2 and any(p['args']['solar_radiation'] == 0 for p in preds)
                    and any(p['args']['solar_radiation'] > 0 for p in preds),
                    [p['args'] for p in preds]))
    hits = {h['file'] for l in out['tool_logs'] if l['name'] == 'file_search' for h in l['result'].get('hits', [])}
    ok.append(check(3, 'file_search로 재배 매뉴얼 검색 (docs/ PDF에서 근거 발견)', hits & MANUALS, sorted(hits & MANUALS)))
    ok.append(check(4, "답변에 '매뉴얼 적정 온도와 비교' 항목", '매뉴얼 적정 온도와 비교' in out['text']))
    pred_vals = [p['result'].get('predicted_inside_temp') for p in preds if 'predicted_inside_temp' in p['result']]
    ok.append(check(5, '답변의 예측 온도 = 모델 예측값 (숫자를 지어내지 않음)',
                    pred_vals and all(f'{v}' in out['text'] for v in pred_vals), pred_vals))
    ok.append(check(6, '화면 출처 목록에 매뉴얼 파일명', any(s['title'] in MANUALS for s in out['sources']),
                    [s['title'] for s in out['sources']]))
    cmps = [l for l in out['tool_logs'] if l['name'] == 'compare_to_optimal' and 'summary' in l['result']]
    ok.append(check(12, 'compare_to_optimal 새벽·한낮 호출 + 판정 문장이 답변에 그대로',
                    {c['args']['period'] for c in cmps} == {'새벽', '한낮'}
                    and all(c['result']['judgment'] in out['text'] for c in cmps),
                    [c['result']['summary'] for c in cmps]))
    ok.append(check(13, '비교에 쓴 매뉴얼이 오이 문서', cmps and all('오이' in c['args']['source_file'] for c in cmps),
                    [c['args']['source_file'] for c in cmps]))

    # 시나리오 2: 날씨 없이 현재 습도·CO2 → 이상 진단 + 매뉴얼, 날씨 검색은 하지 않아야 함
    print('=== 시나리오 2: "오이 온실 지금 내부 18℃, 습도 95%, CO2 900ppm" ===')
    out = agent.run_agent('오이 온실인데 지금 내부 온도 18도, 습도 95%, CO2 900ppm이야. 괜찮아?')
    show(out)
    n = names(out)
    ok.append(check(7, 'detect_anomaly 호출', 'detect_anomaly' in n))
    ok.append(check(8, '날씨를 묻지 않았으므로 web_search·온도 예측 안 함',
                    'web_search' not in n and 'predict_inside_temp' not in n, n))
    ok.append(check(9, 'file_search로 습도·환기 관리 근거 검색', 'file_search' in n))

    # 시나리오 3: 일반 재배 지식 → 매뉴얼만
    print('=== 시나리오 3: "완숙토마토 야간 적정 온도랑 보온 방법" ===')
    out = agent.run_agent('완숙토마토 겨울철 야간 적정 온도랑 보온 방법 알려줘')
    show(out)
    n = names(out)
    ok.append(check(10, 'file_search만 사용 (예측·이상 진단 도구는 필요 없음)',
                    'file_search' in n and not {'predict_inside_temp', 'detect_anomaly'} & set(n), n))
    cited = [s['title'] for s in out['sources'] if s['title'] in MANUALS]
    ok.append(check(11, '답변에 온도 숫자(℃)와 매뉴얼 출처',
                    re.search(r'\d+(\.\d+)?\s*(℃|°C|도)', out['text']) and cited, cited))
    ok.append(check(14, '토마토 질문의 근거가 토마토 문서 (딸기·오이 문서를 근거로 쓰지 않음)',
                    cited and all('토마토' in c for c in cited) and '딸기' not in out['text'], cited))

    print(f'\n결과: {sum(ok)}/{len(ok)} 통과')
    sys.exit(0 if all(ok) else 1)
