import re
from threading import Event
from unittest.mock import patch

from streamlit.delta_generator import DeltaGenerator
from streamlit.testing.v1 import AppTest


PREVIEW_TEXT = "这是逐 token 输出。" + "批量片段" * 100


class FakeDiagnosticEngine:
    def __init__(self):
        self.elapsed_updated = Event()
        self.preview_updated = Event()
        self.updated_while_waiting = False
        self.updated_while_streaming = False

    def run_text(self, *_args, progress_callback=None, stream_callback=None, **_kwargs):
        progress_callback("📋", "第1步", "正在整理输入")
        self.updated_while_waiting = self.elapsed_updated.wait(timeout=5)
        progress_callback("🔎", "第3步", "正在推断候选疾病方向")
        for token in PREVIEW_TEXT:
            stream_callback("candidate-0", "测试候选方向", token)
        self.updated_while_streaming = self.preview_updated.wait(timeout=5)
        return {
            "source": "non_medical_query_guard",
            "patient_summary": "",
            "potential_diagnoses": [],
        }


def test_diagnosis_page_updates_elapsed_and_batches_streamed_tokens(monkeypatch) -> None:
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    engine = FakeDiagnosticEngine()
    preview_frames = []
    progress_logs = []
    waiting_elapsed = []
    original_markdown = DeltaGenerator.markdown

    def capture_markdown(element, body, *args, **kwargs):
        rendered = original_markdown(element, body, *args, **kwargs)
        body = str(body)
        if "候选方向实时生成" in body:
            preview_frames.append(body)
            if PREVIEW_TEXT in body:
                engine.preview_updated.set()
        if body.startswith("> ") and "正在整理输入" in body:
            progress_logs.append(body)
        if "正在整理输入" in body:
            match = re.search(r"已运行 (\d+\.\d+) 秒", body)
            if match:
                waiting_elapsed.append(float(match.group(1)))
                if waiting_elapsed[-1] - waiting_elapsed[0] >= 0.4:
                    engine.elapsed_updated.set()
        return rendered

    with (
        patch.object(DeltaGenerator, "markdown", capture_markdown),
        patch("medical_assistant.unified.get_unified_engine", return_value=engine),
    ):
        app = AppTest.from_file("app.py")
        app.session_state["authenticated"] = True
        app.session_state["auth_email"] = "user@example.com"
        app.session_state["auth_user_key"] = "test-user"
        app.session_state["active_module"] = "病情诊断"
        app.session_state["medical_ai_consent"] = True
        app.run(timeout=30)

        app.text_area(key="diag_symptom_text").set_value("持续头痛两天")
        analyze_button = next(
            button
            for button in app.button
            if button.label == "开始 AI 综合诊断分析"
        )
        analyze_button.click().run(timeout=30)

    assert not list(app.exception)
    assert engine.updated_while_waiting, waiting_elapsed
    assert engine.updated_while_streaming
    assert len(progress_logs) == 1
    assert 2 <= len(preview_frames) <= 22
    assert PREVIEW_TEXT not in preview_frames[0]
    assert PREVIEW_TEXT in preview_frames[-1]
    assert all("正在整理输入" not in frame and "▌" not in frame for frame in preview_frames)
    shown = [frame.split("**测试候选方向**")[-1].strip() for frame in preview_frames]
    assert all(PREVIEW_TEXT.startswith(part) for part in shown)
    assert all(len(before) < len(after) for before, after in zip(shown, shown[1:]))
    assert any("您的输入未识别" in item.value for item in app.info)
    rendered_text = "\n".join(str(item.value) for item in app.markdown)
    assert "AI 诊断实时分析" not in rendered_text
    assert "候选方向实时生成" not in rendered_text
    assert "分析过程" not in rendered_text
    assert all(item.label != "查看分析过程" for item in app.expander)
    progress = app.session_state["diagnosis_job"]["progress"]
    assert any(item.get("msg") == "正在整理输入" for item in progress)


def test_diagnosis_page_keeps_recognized_symptoms_when_model_returns_no_response(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "user@example.com"
    app.session_state["auth_user_key"] = "candidate-status-test"
    app.session_state["active_module"] = "病情诊断"
    app.session_state["medical_ai_consent"] = True
    app.session_state["diagnosis_result"] = {
        "triage_level": "insufficient",
        "patient_summary": "咳嗽两天，已报告不发热。",
        "phenotype_profile": {"information_gaps": ["未说明严重程度。"]},
        "lifestyle_advice": {"warning_signs": ["疾病推断服务未返回结果，可以稍后用同一份描述重试。"]},
        "engineering_meta": {"candidate_status": "no_response"},
    }
    app.run(timeout=30)

    assert not list(app.exception)
    rendered_text = "\n".join(str(item.value) for item in app.markdown)
    assert "已识别的症状" in rendered_text
    assert "咳嗽两天，已报告不发热" in rendered_text
    assert "用同一份描述重试" in rendered_text
    assert "未说明严重程度" not in rendered_text


def test_diagnosis_page_discloses_when_it_analyzed_the_original_text(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "user@example.com"
    app.session_state["auth_user_key"] = "original-text-test"
    app.session_state["active_module"] = "病情诊断"
    app.session_state["medical_ai_consent"] = True
    app.session_state["diagnosis_result"] = {
        "triage_level": "routine",
        "phenotype_profile": {"extraction_status": "raw_only", "extraction_reason": "timeout"},
        "potential_diagnoses": [{"name": "测试方向", "probability": 0.5}],
    }
    app.run(timeout=30)
    assert not list(app.exception)
    assert any("直接按您的原文分析" in item.value for item in app.caption)


def test_diagnosis_page_shows_chinese_links_for_saved_cough_report(monkeypatch):
    monkeypatch.setenv("CCARE_SYNC_ENABLED", "0")
    app = AppTest.from_file("app.py")
    app.session_state["authenticated"] = True
    app.session_state["auth_email"] = "user@example.com"
    app.session_state["auth_user_key"] = "chinese-references-test"
    app.session_state["active_module"] = "病情诊断"
    app.session_state["medical_ai_consent"] = True
    app.session_state["diagnosis_result"] = {
        "triage_level": "routine",
        "phenotype_profile": {"primary_symptoms": ["咳嗽", "咽干"]},
        "literature_references": [
            {
                "title": "Chronic Cough.",
                "source": "PubMed",
                "link": "https://pubmed.ncbi.nlm.nih.gov/34918623/",
            },
        ],
    }
    app.run(timeout=30)

    assert not list(app.exception)
    rendered_text = "\n".join(str(item.value) for item in app.markdown)
    assert "中文医学参考" in rendered_text
    assert rendered_text.count("查看来源") == 3
    assert "中国咳嗽基层诊疗与管理指南" in rendered_text
    assert "pubmed.ncbi.nlm.nih.gov" not in rendered_text
