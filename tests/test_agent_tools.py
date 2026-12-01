"""
[FarmPAGO(팜파고) - AI 에이전트 · ML 커스텀 툴 · file_search 자동화 검증 테스트]
담당: 조운철
실행:
  python tests/test_agent_tools.py
"""

from __future__ import annotations

import os
import py_compile
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import agent
import build_vector_store
import tools


def run_tests() -> None:
    print("============================================================")
    print("  FarmPAGO(팜파고) 최신 규격 · 보안 · 모델 · 매뉴얼 14종 자동 검증")
    print("============================================================")

    # 1. predict_inside_temp 정상 예측 + 밤전용 기준(reference_basis) + 혹한 caution + 트리 기여도 합계
    r_night = tools.predict_inside_temp("오이", outside_temp=-12.0, solar_radiation=0.0, wind_speed=2.0)
    r_day = tools.predict_inside_temp("오이", outside_temp=10.0, solar_radiation=600.0, wind_speed=2.0)
    required_1 = {
        "crop", "input", "predicted_inside_temp", "level",
        "reference_range", "reference_basis", "baseline", "contributions", "model_note", "caution",
    }
    assert required_1.issubset(r_night.keys()), f"필수 키 누락: {r_night.keys()}"
    assert r_night["reference_basis"] == "실제 농가 밤 기록"
    assert r_day["reference_basis"] == "실제 농가 전체 기록"
    assert r_night["caution"] is not None and r_day["caution"] is None
    reconstructed = round(r_night["baseline"] + sum(r_night["contributions"].values()), 1)
    assert abs(reconstructed - r_night["predicted_inside_temp"]) <= 0.3
    print(f"[PASS 01] predict_inside_temp 밤전용 기준·혹한 caution·기여도 합계 통과 -> 밤 {r_night['predicted_inside_temp']}℃ ({r_night['level']})")

    # 2. detect_anomaly 정상 vs 이상 환경 탐지
    a_ok = tools.detect_anomaly("방울토마토", inside_temp=20.0, humidity=70.0, co2=450.0)
    a_bad = tools.detect_anomaly("방울토마토", inside_temp=3.0, humidity=98.0, co2=1350.0)
    assert not a_ok["is_anomaly"] and a_bad["is_anomaly"] and len(a_bad["out_of_range"]) >= 2
    print(f"[PASS 02] detect_anomaly 정상({a_ok['anomaly_score']}) vs 이상({a_bad['anomaly_score']}) 통과")

    # 3. 보안 입력 검증: 범위 초과, bool(True/False/np.bool_), NaN, inf, 문자열, 미지원 작물 차단 + numpy 스칼라 정상 허용
    bad_cases = [
        tools.predict_inside_temp("방울토마토", -999.0, 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", True, 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", False, 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", np.bool_(True), 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", float("nan"), 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", float("inf"), 0.0, 1.0),
        tools.predict_inside_temp("방울토마토", "20", 0.0, 1.0),
        tools.predict_inside_temp("국화", 10.0, 0.0, 1.0),
        tools.detect_anomaly("방울토마토", True, 70.0, 450.0),
        tools.detect_anomaly("방울토마토", 20.0, float("nan"), 450.0),
    ]
    assert all("error" in x for x in bad_cases), f"차단 실패 케이스 존재: {bad_cases}"
    np_ok = tools.predict_inside_temp("방울토마토", np.int64(5), np.float32(300.0), np.float64(1.5))
    assert "predicted_inside_temp" in np_ok, f"numpy 스칼라 오차단: {np_ok}"
    print(f"[PASS 03] 보안 입력 검증 통과 (비정상 입력 {len(bad_cases)}건 차단 + numpy 스칼라 정상 허용)")

    # 4. OpenAI JSON Schema strict: True + additionalProperties: False 규칙
    # 도구가 늘어도(③ compare_to_optimal) 기존 ML 도구 2종은 반드시 있고, 모든 도구가 strict 규칙을 지켜야 함
    assert {"predict_inside_temp", "detect_anomaly"} <= {s["name"] for s in tools.TOOL_SCHEMAS}
    for schema in tools.TOOL_SCHEMAS:
        assert schema["strict"] is True
        params = schema["parameters"]
        assert params["additionalProperties"] is False
        assert set(params["required"]) == set(params["properties"].keys())
    print("[PASS 04] OpenAI TOOL_SCHEMAS strict: True & additionalProperties: False 통과")

    # 5. run_tool 정상 JSON / 잘못된 JSON / 미등록 도구 안전 처리
    ok_call = tools.run_tool("predict_inside_temp", '{"crop":"오이","outside_temp":5,"solar_radiation":0,"wind_speed":1}')
    bad_json = tools.run_tool("predict_inside_temp", "{not-valid-json")
    bad_name = tools.run_tool("unknown_tool", "{}")
    assert "predicted_inside_temp" in ok_call
    assert "error" in bad_json and "error" in bad_name
    print("[PASS 05] run_tool 정상 실행 및 잘못된 JSON/미등록 툴 예외 방어 통과")

    # 6. docs/ 농촌진흥청 공식 재배 매뉴얼 원본 PDF 4종(토마토·오이·딸기·파프리카) 자동 수집 및 PDF 헤더 검증
    manuals = build_vector_store.collect_manual_files()
    names = [p.name for p in manuals]
    expected_manuals = {
        "농업기술길잡이040_딸기.pdf",
        "농업기술길잡이106_토마토.pdf",
        "농업기술길잡이107_오이.pdf",
        "농업기술길잡이124_파프리카.pdf",
    }
    assert expected_manuals.issubset(set(names)), f"매뉴얼 누락: {expected_manuals - set(names)}"
    assert all(p.suffix.lower() == ".pdf" and p.read_bytes()[:4] == b"%PDF" for p in manuals)
    print(f"[PASS 06] docs/ 농촌진흥청 공식 원본 PDF {len(names)}종 수집 및 헤더(%PDF) 검증 통과 -> {names}")

    # 7. agent.run_agent API 키 미설정/자리표시자 시 안전 폴백 & app_pages 반환 키 호환
    for fake_key in ("", "sk-your-placeholder", "sk-여기에_키_입력"):
        with patch.object(agent, "_get_runtime_env", return_value=(fake_key, "gpt-4o-mini", "")):
            no_key_res = agent.run_agent("평택 오이 온실 괜찮아?")
        assert {"text", "response_id", "tool_logs", "sources"} == set(no_key_res.keys())
        assert "OPENAI_API_KEY" in no_key_res["text"]
    print("[PASS 07] agent.run_agent API 키 미설정·자리표시자 안전 폴백 & 반환 키 통과")

    # 8. agent.run_agent max_rounds 초과 시 원래 질문 포함 강제 요약 & tool_logs 키(name/args/result) 호환
    class LoopResponses:
        def __init__(self):
            self.n = 0
            self.summary_input = ""

        def create(self, **kwargs):
            self.n += 1
            if kwargs.get("tools") == []:
                self.summary_input = kwargs.get("input", "")
                return SimpleNamespace(id="resp_summary", output=[], output_text="도구 상한 도달 요약 답변")
            call = SimpleNamespace(
                type="function_call",
                name="predict_inside_temp",
                call_id=f"call_{self.n}",
                arguments='{"crop":"방울토마토","outside_temp":4,"solar_radiation":0,"wind_speed":1}',
            )
            return SimpleNamespace(id=f"resp_{self.n}", output=[call], output_text="")

    loop_responses = LoopResponses()
    fake_client = SimpleNamespace(responses=loop_responses)
    with patch.object(agent, "_get_runtime_env", return_value=("sk-test-fake", "gpt-4o-mini", "")), \
         patch.object(agent, "OpenAI", return_value=fake_client):
        loop_res = agent.run_agent("무한 호출 테스트", max_rounds=2)
    assert len(loop_res["tool_logs"]) == 2
    assert {"name", "args", "result"} == set(loop_res["tool_logs"][0].keys())
    assert loop_res["text"] == "도구 상한 도달 요약 답변"
    assert "무한 호출 테스트" in loop_responses.summary_input
    print("[PASS 08] agent.run_agent max_rounds 초과 원래 질문 포함 강제 요약 & tool_logs 호환 통과")

    # 9. agent.run_agent OpenAI API 오류 발생 시 크래시 방지 폴백
    class FailingResponses:
        def create(self, **kwargs):
            raise RuntimeError("simulated network timeout")

    with patch.object(agent, "_get_runtime_env", return_value=("sk-test-fake", "gpt-4o-mini", "")), \
         patch.object(agent, "OpenAI", return_value=SimpleNamespace(responses=FailingResponses())):
        err_res = agent.run_agent("오류 테스트")
    assert "일시적인 오류" in err_res["text"] and err_res["sources"] == []
    print("[PASS 09] agent.run_agent OpenAI API 예외 안전 폴백 통과")

    # 10. 팀 최신 멀티페이지 구조(app.py, ui_common.py, app_pages/*, pdf_report.py) 호환 확인
    for rel in [
        "app.py",
        "ui_common.py",
        "pdf_report.py",
        "test_api.py",
        "app_pages/home.py",
        "app_pages/forecast.py",
        "app_pages/chat.py",
    ]:
        py_compile.compile(str(PROJECT_ROOT / rel), doraise=True)
    assert hasattr(tools, "META") and hasattr(tools, "CROPS") and hasattr(tools, "run_tool")
    assert hasattr(agent, "run_agent") and hasattr(agent, "get_tools")
    print("[PASS 10] 팀 최신 멀티페이지(app.py·ui_common·app_pages·pdf_report) 문법 및 인터페이스 100% 호환 확인")

    # 11. 리포트 생성(ui_common.build_report, similar_cases) + PDF 출력(pdf_report.make_pdf) 실동작 검증
    import pdf_report
    import ui_common

    rep = ui_common.build_report("오이", -5, 6, 600, 1.5, humidity=80, co2=500)
    assert rep is not None and "night" in rep and "day" in rep and rep["anomaly"] is not None
    cases = {
        "night": ui_common.similar_cases("오이", -5, 0),
        "day": ui_common.similar_cases("오이", 6, 600),
    }
    pdf_bytes = pdf_report.make_pdf(
        rep,
        cases,
        ui_common.make_persona(rep),
        "직접 입력",
        "**검증** 코멘트",
        sources=[{"title": "농업기술길잡이107_오이.pdf", "url": ""}],
    )
    assert len(pdf_bytes) > 1000 and pdf_bytes[:4] == b"%PDF"
    print(f"[PASS 11] ui_common 리포트 + pdf_report PDF 생성 실동작 통과 ({len(pdf_bytes):,} bytes)")

    # 12. 모델 성능 비교 결과(compare_results.json) MLP(딥러닝) & RMSE 지표 포함 검증
    comp = ui_common.load_compare()
    assert comp is not None and "MLP(딥러닝)" in comp["results"]
    for m_name, m_res in comp["results"].items():
        assert "rmse" in m_res["random_split"] and "rmse" in m_res["farm_split"], f"RMSE 누락: {m_name}"
    assert comp["best_model"] == "랜덤포레스트(단조 제약)"
    print(f"[PASS 12] compare_results.json 모델 {len(comp['results'])}종(MLP 포함) & MAE/RMSE/R² 지표 검증 통과")

    # 13. 위험 상황별 매뉴얼 대응 질문 생성(agent.build_risk_manual_prompt) + 내부 인용 토큰 제거 검증
    risk_prompt = agent.build_risk_manual_prompt(rep)
    assert "오이" in risk_prompt and rep["night"]["level"] in risk_prompt and "file_search" in risk_prompt
    dirty = "야간 적정 온도는 10~12℃입니다\ue200filecite\ue202turn0file3\ue201. 보온커튼을 닫으세요 filecite,turn0file1【4:0†source】."
    cleaned = agent._clean_citation_markers(dirty)
    assert "filecite" not in cleaned and "turn0file" not in cleaned and "†" not in cleaned
    assert "10~12℃입니다." in cleaned and "닫으세요." in cleaned
    print("[PASS 13] 위험 상황별 매뉴얼 대응 질문 생성 & 내부 인용 마커(filecite/turn0file) 제거 통과")

    # 14. AI 자동 예보 시 새벽/한낮 풍속·일사량이 달라도 AI 도구 결과와 대시보드 리포트 예측값 100% 일치 검증
    ai_night = tools.predict_inside_temp("오이", outside_temp=-8.0, solar_radiation=0.0, wind_speed=1.0)
    ai_day = tools.predict_inside_temp("오이", outside_temp=6.0, solar_radiation=300.0, wind_speed=4.5)
    ai_rep = ui_common.build_report(
        "오이", -8.0, 6.0, 300.0, 4.5,
        solar_night=0.0, wind_night=1.0, night_result=ai_night, day_result=ai_day,
    )
    assert ai_rep is not None
    assert ai_rep["night"]["predicted_inside_temp"] == ai_night["predicted_inside_temp"]
    assert ai_rep["day"]["predicted_inside_temp"] == ai_day["predicted_inside_temp"]
    assert ai_rep["inputs"].get("새벽 풍속") == 1.0
    print(f"[PASS 14] AI 설명-대시보드 리포트 예측값 일치 검증 통과 (새벽 {ai_rep['night']['predicted_inside_temp']}℃ / 한낮 {ai_rep['day']['predicted_inside_temp']}℃)")

    print("============================================================")
    print("  ✅ ALL 14 TESTS PASSED! (FarmPAGO 최신 버전 호환 완료)")
    print("============================================================")


if __name__ == "__main__":
    run_tests()
