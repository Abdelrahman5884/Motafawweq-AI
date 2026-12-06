"""Unit & API tests for Lesson AI Analysis (Chapters, NotebookLM Concept Graph, Quiz, Summary, GPU Coordinator)."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.core.gpu_manager import GpuCoordinator
from app.main import app
from app.schemas.analysis import (
    AnalysisResult,
    AnalysisSegmentInput,
    ChapterItem,
    ConceptGraphNode,
    QuizQuestionItem,
    StudentCoachReport,
    StudentMistakeInput,
    WeakAreaDiagnosisItem,
)
from app.services.document_loader import extract_document_segments
from app.services.llm_service import (
    AnalysisJobManager,
    LlmAnalysisEngine,
    extract_json_payload,
    normalize_chapters,
    normalize_coach_report,
    normalize_concept_graph,
    normalize_quiz_questions,
)

AUTH_HEADERS = {"X-AI-Internal-Secret": get_settings().ai_internal_secret}


def test_extract_json_payload_handles_fences_and_trailing_commas() -> None:
    raw = """Here is the result:
```json
{
  "chapters": [
    {"title_ar": "مقدمة البناء الضوئي", "title_en": "Intro", "timestamp": "00:00",},
  ],
}
```"""
    parsed = extract_json_payload(raw)
    assert isinstance(parsed, dict)
    assert len(parsed["chapters"]) == 1
    assert parsed["chapters"][0]["title_ar"] == "مقدمة البناء الضوئي"


def test_normalize_chapters_grounds_timestamps_and_sorts() -> None:
    segments = [
        AnalysisSegmentInput(start_seconds=0, end_seconds=25, timestamp="00:00", text="مقدمة الدرس"),
        AnalysisSegmentInput(start_seconds=45, end_seconds=90, timestamp="00:45", text="التفاعلات الضوئية ATP"),
        AnalysisSegmentInput(start_seconds=120, end_seconds=180, timestamp="02:00", text="دورة كالفن"),
    ]
    chapters = normalize_chapters(
        [
            {"title_ar": "دورة كالفن", "title_en": "Calvin Cycle", "timestamp": "02:04"},
            {"title_ar": "المقدمة", "title_en": "Introduction", "timestamp": "00:02"},
        ],
        segments,
        duration_seconds=185,
        lesson_title="البناء الضوئي",
        lang="ar",
    )
    assert len(chapters) == 2
    assert chapters[0].start_seconds == 0
    assert chapters[0].timestamp == "00:00"
    assert chapters[1].start_seconds == 120
    assert chapters[1].timestamp == "02:00"


def test_normalize_concept_graph_builds_valid_tree_and_fallback() -> None:
    segments = [
        AnalysisSegmentInput(start_seconds=0, end_seconds=30, timestamp="00:00", text="البناء الضوئي في البلاستيدة"),
        AnalysisSegmentInput(start_seconds=40, end_seconds=80, timestamp="00:40", text="التفاعلات الضوئية داخل الجرانا"),
    ]
    tree = normalize_concept_graph(
        {
            "labelAr": "البناء الضوئي",
            "labelEn": "Photosynthesis",
            "summaryAr": "عملية تحويل الطاقة الضوئية إلى كيميائية",
            "children": [
                {
                    "labelAr": "التفاعلات الضوئية",
                    "labelEn": "Light Reactions",
                    "summaryAr": "تتم في أغشية الثايلاكويد",
                    "timestamp": "00:38",
                    "children": [],
                }
            ],
        },
        segments,
        duration_seconds=90,
        lesson_title="البناء الضوئي",
        lang="ar",
    )
    assert tree.id == "root-1"
    assert tree.labelAr == "البناء الضوئي"
    assert len(tree.children) == 1
    assert tree.children[0].startSeconds == 40

    # Malformed input falls back cleanly to grounded nodes
    fallback = normalize_concept_graph(None, segments, 90, "البناء الضوئي", "ar")
    assert fallback.id == "root-1"
    assert len(fallback.children) == 2


def test_normalize_concept_graph_rejects_off_topic_hallucination() -> None:
    segments = [
        AnalysisSegmentInput(
            start_seconds=1,
            end_seconds=15,
            timestamp="00:01",
            text="امشي خطوتين لورا واطلع تاني خطوتين لقدام واركب العربية للمنصورة",
        ),
    ]
    # Simulate off-topic Biology hallucination ("ميكروبات وعوامل البيئة")
    hallucinated = {
        "label": "ميكروبات وعوامل البيئة",
        "summary": "تأثير البكتيريا والفطريات على البيئة",
        "timestamp": "00:00",
        "children": [
            {"label": "البكتيريا والفطريات", "summary": "كائنات دقيقة", "timestamp": "00:01", "children": []}
        ],
    }
    tree = normalize_concept_graph(hallucinated, segments, 20, "ميكس", "ar")
    assert "ميكروبات" not in tree.labelAr
    assert "البكتيريا" not in str([c.labelAr for c in tree.children])
    assert any("المنصورة" in c.labelAr or "خطوتين" in c.labelAr for c in tree.children)


def test_normalize_quiz_questions_validates_options_and_index() -> None:
    segments = [AnalysisSegmentInput(start_seconds=10, end_seconds=40, timestamp="00:10", text="ATP")]
    questions = normalize_quiz_questions(
        [
            {
                "questionAr": "أين تحدث التفاعلات الضوئية؟",
                "questionEn": "Where do light reactions occur?",
                "optionsAr": ["الثايلاكويد", "الستروما", "النواة", "الميتوكوندريا"],
                "optionsEn": ["Thylakoid", "Stroma", "Nucleus", "Mitochondria"],
                "correctIndex": 0,
                "explanationAr": "تحدث في أغشية الثايلاكويد لوجود الكلوروفيل.",
                "timestamp": "00:10",
            },
            # Invalid question with only 2 options should be skipped safely
            {
                "questionAr": "سؤال ناقص",
                "optionsAr": ["أ", "ب"],
                "correctIndex": 0,
            },
        ],
        segments,
        quiz_count=5,
        lang="ar",
    )
    assert len(questions) == 1
    assert questions[0].correctIndex == 0
    assert len(questions[0].optionsAr) == 4


def test_gpu_coordinator_evicts_previous_owner() -> None:
    coord = GpuCoordinator()
    state = {"stt": True, "llm": False}

    def release_stt() -> bool:
        if state["stt"]:
            state["stt"] = False
            return True
        return False

    def release_llm() -> bool:
        if state["llm"]:
            state["llm"] = False
            return True
        return False

    coord.register("stt", release_stt)
    coord.register("llm", release_llm)

    # Even if STT was warmed up before acquire(), acquiring LLM deterministically evicts STT
    with coord.acquire("llm"):
        assert coord.active_owner == "llm"
        assert state["stt"] is False
        state["llm"] = True

    with coord.acquire("stt"):
        assert coord.active_owner == "stt"
        assert state["llm"] is False
        state["stt"] = True


def test_extract_document_segments_txt(tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("الفقرة الأولى عن القوة والحركة.\n\nالفقرة الثانية عن قانون نيوتن الثاني.", encoding="utf-8")
    segments = extract_document_segments(doc)
    assert len(segments) >= 1
    assert "نيوتن" in segments[0].text


def test_analysis_api_end_to_end_with_mock_engine(monkeypatch) -> None:
    class _FakeLlmEngine(LlmAnalysisEngine):
        def analyze(self, req, *, progress_cb=None) -> AnalysisResult:
            if progress_cb:
                progress_cb(50, "generating_concept_graph")
            return AnalysisResult(
                model="Qwen/Qwen2.5-3B-Instruct",
                device="cuda",
                quantization="nf4-4bit",
                language="ar",
                processing_seconds=1.4,
                summary_ar="ملخص شامل للحصة.",
                summary_en="Complete lesson summary.",
                chapters=[
                    ChapterItem(id="ch-1", title_ar="المقدمة", title_en="Intro", start_seconds=0, timestamp="00:00")
                ],
                concept_graph=ConceptGraphNode(
                    id="root-1",
                    label="البناء الضوئي",
                    labelAr="البناء الضوئي",
                    labelEn="Photosynthesis",
                    summaryAr="نظرة عامة",
                    startSeconds=0,
                    timestamp="00:00",
                    children=[],
                ),
                concepts_count=1,
                quiz_questions=[
                    QuizQuestionItem(
                        id="ai-q-1",
                        questionAr="ما هو ناتج التفاعلات الضوئية؟",
                        questionEn="What is produced in light reactions?",
                        optionsAr=["ATP و NADPH", "الجلوكوز فقط", "ثاني أكسيد الكربون", "النيتروجين"],
                        optionsEn=["ATP & NADPH", "Glucose only", "CO2", "Nitrogen"],
                        correctIndex=0,
                        explanationAr="يتم إنتاج ATP و NADPH.",
                        explanationEn="ATP and NADPH are produced.",
                    )
                ],
            )

    fake_manager = AnalysisJobManager(_FakeLlmEngine(get_settings()), get_settings())
    monkeypatch.setattr("app.routers.analysis.get_analysis_job_manager", lambda: fake_manager)

    client = TestClient(app)
    res = client.post(
        "/api/v1/analysis/jobs",
        headers=AUTH_HEADERS,
        json={
            "title": "البناء الضوئي",
            "tasks": ["chapters", "concept_graph", "quiz", "summary"],
            "segments": [
                {"start_seconds": 0, "end_seconds": 30, "timestamp": "00:00", "text": "شرح البناء الضوئي"}
            ],
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    final_data = None
    for _ in range(30):
        poll = client.get(f"/api/v1/analysis/jobs/{job_id}", headers=AUTH_HEADERS)
        assert poll.status_code == 200
        final_data = poll.json()
        if final_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert final_data is not None
    assert final_data["status"] == "completed"
    assert len(final_data["result"]["chapters"]) == 1
    assert final_data["result"]["concept_graph"]["labelAr"] == "البناء الضوئي"
    assert len(final_data["result"]["quiz_questions"]) == 1

    del_res = client.delete(f"/api/v1/analysis/jobs/{job_id}", headers=AUTH_HEADERS)
    assert del_res.status_code == 204
    fake_manager.shutdown()


def test_health_exposes_all_ai_capabilities() -> None:
    from app.core.config import get_settings

    client = TestClient(app)
    secret = get_settings().ai_internal_secret
    res = client.get("/health", headers={"X-AI-Internal-Secret": secret})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    for cap in ("speech_to_text", "chapter_indexing", "concept_graph", "quiz_generation", "summary"):
        assert cap in body["capabilities"]


def test_analysis_job_manager_cold_init_does_not_deadlock(monkeypatch) -> None:
    import app.services.llm_service as llm_mod

    monkeypatch.setattr(llm_mod, "_llm_engine", None)
    monkeypatch.setattr(llm_mod, "_analysis_manager", None)
    mgr = llm_mod.get_analysis_job_manager()
    assert mgr is not None
    mgr.shutdown()


def test_extract_document_segments_docx_and_pptx(tmp_path: Path) -> None:
    import zipfile

    docx_path = tmp_path / "lecture.docx"
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>التفاعلات الضوئية في البلاستيدة</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>إنتاج ATP و NADPH في الجرانا</w:t></w:r></w:p></w:body></w:document>",
        )
    docx_segs = extract_document_segments(docx_path)
    assert len(docx_segs) == 1
    assert "البلاستيدة" in docx_segs[0].text
    assert "ATP" in docx_segs[0].text

    pptx_path = tmp_path / "slides.pptx"
    with zipfile.ZipFile(pptx_path, "w") as zf:
        zf.writestr(
            "ppt/slides/slide2.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<a:t>الشريحة الثانية عن دورة كالفن</a:t></p:sld>",
        )
        zf.writestr(
            "ppt/slides/slide1.xml",
            '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            "<a:t>الشريحة الأولى مقدمة البناء الضوئي</a:t></p:sld>",
        )
    pptx_segs = extract_document_segments(pptx_path)
    assert len(pptx_segs) == 2
    assert "الشريحة الأولى" in pptx_segs[0].text
    assert "الشريحة الثانية" in pptx_segs[1].text


def test_normalize_coach_report_valid_and_fallback() -> None:
    mistakes = [
        StudentMistakeInput(
            question="أين تحدث التفاعلات الضوئية؟",
            subject="الأحياء",
            student_answer="الستروما",
            correct_answer="أغشية الثايلاكويد",
            explanation="لوجود الكلوروفيل في الجرانا.",
        )
    ]
    report = normalize_coach_report(
        {
            "overviewAr": "تحتاج لمراجعة موقع التفاعلات الضوئية.",
            "revisionPlanAr": ["راجع تركيب البلاستيدة", "حل 3 أسئلة تدريبية"],
            "diagnoses": [
                {
                    "topicAr": "موقع التفاعلات الضوئية",
                    "subjectAr": "الأحياء",
                    "severity": "high",
                    "rootCauseAr": "خلط بين الستروما والجرانا",
                    "actionTipAr": "ارسم البلاستيدة وحدد موقع كل تفاعل.",
                }
            ],
        },
        mistakes,
        "ar",
    )
    assert len(report.diagnoses) == 1
    assert report.diagnoses[0].severity == "high"
    assert len(report.revisionPlanAr) == 2

    fallback = normalize_coach_report(None, mistakes, "ar")
    assert len(fallback.diagnoses) == 1
    assert "الستروما" in fallback.diagnoses[0].rootCauseAr


def test_student_coach_api_accepts_mistakes_without_segments(monkeypatch) -> None:
    class _FakeCoachEngine(LlmAnalysisEngine):
        def analyze(self, req, *, progress_cb=None) -> AnalysisResult:
            return AnalysisResult(
                model="Qwen/Qwen2.5-3B-Instruct",
                device="cuda",
                quantization="nf4-4bit",
                language="ar",
                processing_seconds=0.9,
                coach_report=StudentCoachReport(
                    overviewAr="تشخيص دقيق لأخطائك.",
                    overviewEn="Accurate mistake diagnosis.",
                    revisionPlanAr=["راجع الدرس الأول"],
                    revisionPlanEn=["Review Lesson 1"],
                    diagnoses=[
                        WeakAreaDiagnosisItem(
                            id="diag-1",
                            topicAr="قانون أوم",
                            topicEn="Ohm's Law",
                            subjectAr="الفيزياء",
                            severity="high",
                            rootCauseAr="خلط بين المقاومة والتيار",
                            rootCauseEn="Confused resistance with current",
                            actionTipAr="تذكر أن V = I × R.",
                            actionTipEn="Remember V = I * R.",
                        )
                    ],
                ),
                quiz_questions=[
                    QuizQuestionItem(
                        id="ai-q-1",
                        questionAr="إذا زادت المقاومة للضعف عند ثبوت الجهد، ماذا يحدث للتيار؟",
                        questionEn="If resistance doubles at constant voltage, what happens to current?",
                        optionsAr=["يقل للنصف", "يزداد للضعف", "يظل ثابتاً", "ينعدم"],
                        optionsEn=["Halves", "Doubles", "Stays constant", "Becomes zero"],
                        correctIndex=0,
                        explanationAr="العلاقة عكسية بين التيار والمقاومة.",
                        explanationEn="Current is inversely proportional to resistance.",
                    )
                ],
            )

    fake_manager = AnalysisJobManager(_FakeCoachEngine(get_settings()), get_settings())
    monkeypatch.setattr("app.routers.analysis.get_analysis_job_manager", lambda: fake_manager)

    client = TestClient(app)
    res = client.post(
        "/api/v1/analysis/jobs",
        headers=AUTH_HEADERS,
        json={
            "tasks": ["student_coach", "quiz"],
            "quiz_count": 3,
            "mistakes": [
                {
                    "question": "العلاقة بين شدة التيار والمقاومة عند ثبوت الجهد",
                    "subject": "الفيزياء",
                    "student_answer": "طردية",
                    "correct_answer": "عكسية",
                }
            ],
        },
    )
    assert res.status_code == 202
    job_id = res.json()["job_id"]

    final_data = None
    for _ in range(30):
        poll = client.get(f"/api/v1/analysis/jobs/{job_id}", headers=AUTH_HEADERS)
        final_data = poll.json()
        if final_data["status"] in ("completed", "failed"):
            break
        time.sleep(0.05)

    assert final_data is not None
    assert final_data["status"] == "completed"
    assert final_data["result"]["coach_report"]["diagnoses"][0]["topicAr"] == "قانون أوم"
    assert len(final_data["result"]["quiz_questions"]) == 1
    fake_manager.shutdown()


def test_extract_text_endpoint_handles_documents_and_mocked_image_ocr(monkeypatch, tmp_path: Path) -> None:
    from PIL import Image

    client = TestClient(app)

    # 1. Text file extraction
    txt_res = client.post(
        "/api/v1/analysis/extract-text",
        headers=AUTH_HEADERS,
        files={"file": ("notes.txt", "ملاحظات السبورة عن قانون كيرشوف الأول".encode("utf-8"), "text/plain")},
        data={"label": "مرفق: notes.txt"},
    )
    assert txt_res.status_code == 200
    body = txt_res.json()
    assert body["kind"] == "document"
    assert "كيرشوف" in body["text"]
    assert body["segments"][0]["speaker"] == "مرفق: notes.txt"

    # 2. Image OCR endpoint (mocked EasyOCR reader so unit test runs in milliseconds without network download)
    class _FakeOcrReader:
        def readtext(self, image_np, detail=1, paragraph=True):
            return [
                ([[0, 10], [100, 10], [100, 30], [0, 30]], "معادلة البناء الضوئي ATP"),
                ([[0, 50], [100, 50], [100, 70], [0, 70]], "6CO2 + 6H2O -> C6H12O6"),
            ]

    monkeypatch.setattr("app.services.document_loader._get_ocr_reader", lambda: _FakeOcrReader())
    monkeypatch.setattr(
        "app.services.document_loader.get_settings",
        lambda: get_settings().model_copy(update={"ai_provider": "local"}),
    )

    img_path = tmp_path / "board.png"
    Image.new("RGB", (200, 100), color=(255, 255, 255)).save(img_path)

    with img_path.open("rb") as fh:
        img_res = client.post(
            "/api/v1/analysis/extract-text",
            headers=AUTH_HEADERS,
            files={"file": ("board.png", fh, "image/png")},
            data={"label": "صورة: board.png"},
        )
    assert img_res.status_code == 200
    img_body = img_res.json()
    assert img_body["kind"] == "image"
    assert "البناء الضوئي" in img_body["text"]
    assert "C6H12O6" in img_body["text"]
    assert img_body["segments"][0]["speaker"] == "صورة: board.png"


def test_normalize_concept_graph_expands_enumerated_types_from_description_into_real_child_branches() -> None:
    segments = [
        AnalysisSegmentInput(
            start_seconds=0,
            end_seconds=60,
            timestamp="00:00",
            text="نتحدث عن أنواع الذكاء الاصطناعي وهي الذكاء الضيق والذكاء العام والذكاء الفائق ومكونات الخلية النواة والسيتوبلازم والغشاء البلازمي",
        ),
    ]
    # Simulate an LLM compressing types into the description instead of branching them
    compressed_tree = {
        "labelAr": "الذكاء الاصطناعي والخلية",
        "summaryAr": "مراجعة شاملة للمفاهيم الأساسية",
        "timestamp": "00:00",
        "children": [
            {
                "labelAr": "أنواع الذكاء الاصطناعي",
                "summaryAr": "ينقسم الذكاء الاصطناعي حسب القدرة إلى: الذكاء الضيق (ينفذ مهمة واحدة محددة)، الذكاء العام (يفكر مثل الإنسان)، والذكاء الفائق (يتفوق على القدرات البشرية)",
                "timestamp": "00:00",
                "children": [],
            },
            {
                "labelAr": "مكونات الخلية",
                "summaryAr": "1- النواة: تتحكم في نشاط الخلية 2- السيتوبلازم: وسط التفاعلات الحيوية 3- الغشاء البلازمي: ينظم مرور المواد",
                "timestamp": "00:00",
                "children": [],
            },
        ],
    }

    expanded = normalize_concept_graph(compressed_tree, segments, 60, "مراجعة", "ar")
    assert len(expanded.children) == 2

    # First branch ("أنواع الذكاء الاصطناعي") must now branch into 3 individual type child nodes with their meanings!
    ai_types_node = expanded.children[0]
    assert len(ai_types_node.children) == 3
    type_labels = [c.labelAr for c in ai_types_node.children]
    assert "الذكاء الضيق" in type_labels
    assert "الذكاء العام" in type_labels
    assert "الذكاء الفائق" in type_labels
    narrow = next(c for c in ai_types_node.children if c.labelAr == "الذكاء الضيق")
    assert "مهمة واحدة" in (narrow.summaryAr or "")

    # Second branch ("مكونات الخلية") must branch into 3 numbered components with each meaning inside its own summary!
    cell_node = expanded.children[1]
    assert len(cell_node.children) == 3
    cell_labels = [c.labelAr for c in cell_node.children]
    assert cell_labels == ["النواة", "السيتوبلازم", "الغشاء البلازمي"]
    assert "نشاط الخلية" in (cell_node.children[0].summaryAr or "")

    # Redundant duplicate wrapper (A -> A -> [B, C]) must collapse cleanly into A -> [B, C]
    wrapped = normalize_concept_graph(
        {
            "labelAr": "تعلم الآلة",
            "summaryAr": "مقدمة",
            "children": [
                {
                    "labelAr": "أنواع التعلم الآلي",
                    "summaryAr": "تصنيفات التعلم الآلي",
                    "children": [
                        {
                            "labelAr": "أنواع التعلم الآلي",
                            "summaryAr": "تكرار",
                            "children": [
                                {"labelAr": "التعلم تحت إشراف", "summaryAr": "بيانات مصنفة", "children": []},
                                {"labelAr": "التعلم المعزز", "summaryAr": "المكافأة والعقاب", "children": []},
                            ],
                        }
                    ],
                }
            ],
        },
        [AnalysisSegmentInput(start_seconds=0, end_seconds=20, timestamp="00:00", text="أنواع التعلم الآلي تحت إشراف ومعزز")],
        20,
        "تعلم الآلة",
        "ar",
    )
    assert len(wrapped.children) == 1
    assert wrapped.children[0].labelAr == "أنواع التعلم الآلي"
    assert [c.labelAr for c in wrapped.children[0].children] == ["التعلم تحت إشراف", "التعلم المعزز"]


def test_polish_transcript_safety_guard_and_batch_normalization() -> None:
    from app.services.llm_service import is_safe_polish_edit, normalize_polished_batch

    # Valid Arabic ASR correction (typos + punctuation + Latin technical term) -> ACCEPTED
    assert is_safe_polish_edit(
        "سامو عليكم النهارده هنتكلم عن البلاستيده الخضرا وانتاج اي تي بي",
        "السلام عليكم، النهاردة هنتكلم عن البلاستيدة الخضراء وإنتاج ATP.",
    )
    # Wildly off-topic hallucination -> REJECTED
    assert not is_safe_polish_edit(
        "قانون أوم يربط بين فرق الجهد وشدة التيار والمقاومة",
        "تحدث الحرب العالمية الثانية في أوروبا عام 1939 بسبب عدة عوامل سياسية.",
    )
    # Severe truncation -> REJECTED
    assert not is_safe_polish_edit(
        "تحدث التفاعلات الضوئية في أغشية الثايلاكويد لإنتاج جزيئات الطاقة ATP و NADPH وتصاعد الأكسجين",
        "تحدث التفاعلات.",
    )

    batch = [
        AnalysisSegmentInput(start_seconds=0, end_seconds=18, timestamp="00:00", speaker="المعلم", text="اهلا بيكم فى درس البلاستيده الخضرا"),
        AnalysisSegmentInput(start_seconds=18, end_seconds=36, timestamp="00:18", speaker="المعلم", text="قانون نيوتن التاني القوة بتساوي الكتلة في العجلة"),
    ]
    polished = normalize_polished_batch(
        {
            "segments": [
                {"index": 1, "text": "أهلاً بكم في درس البلاستيدة الخضراء."},
                {"index": 2, "text": "الطقس اليوم مشمس في الإسكندرية تماماً."},  # hallucination -> must keep original!
            ]
        },
        batch,
    )
    assert len(polished) == 2
    assert polished[0].text == "أهلاً بكم في درس البلاستيدة الخضراء."
    assert polished[0].timestamp == "00:00"
    assert polished[1].text == batch[1].text  # protected by anti-hallucination guard


def test_normalize_lecture_explanation_rich_and_fallback() -> None:
    from app.services.llm_service import normalize_lecture_explanation

    segs = [
        AnalysisSegmentInput(start_seconds=0, end_seconds=40, timestamp="00:00", text="البناء الضوئي يتم في البلاستيدة الخضراء عبر التفاعلات الضوئية واللاضوئية."),
        AnalysisSegmentInput(start_seconds=40, end_seconds=80, timestamp="00:40", text="دورة كالفن تحدث في الستروما لتثبيت CO2 وإنتاج الجلوكوز."),
    ]
    exp = normalize_lecture_explanation(
        {
            "overviewAr": "تشرح هذه الحصة آلية البناء الضوئي في النبات خطوة بخطوة.",
            "sections": [
                {
                    "titleAr": "التفاعلات الضوئية في الثايلاكويد",
                    "timestamp": "00:00",
                    "explanationAr": "تمتص جزيئات الكلوروفيل طاقة الضوء لتحويلها إلى طاقة كيميائية مخزنة في ATP و NADPH.",
                    "keyPointsAr": ["تحدث في أغشية الثايلاكويد", "تنتج ATP و NADPH وأكسجين"],
                    "exampleOrAnalogyAr": "تشبه الألواح الشمسية التي تحوّل ضوء الشمس إلى كهرباء جاهزة للاستخدام.",
                },
                {
                    "titleAr": "التفاعلات اللاضوئية (دورة كالفن)",
                    "timestamp": "00:40",
                    "explanationAr": "تستخدم طاقة ATP و NADPH لتثبيت غاز ثاني أكسيد الكربون وبناء سكر الجلوكوز.",
                    "keyPointsAr": ["تحدث في الستروما", "تنتج سكر الجلوكوز"],
                },
            ],
            "keyTerms": [
                {"termAr": "الثايلاكويد", "termEn": "Thylakoid", "meaningAr": "أغشية داخل البلاستيدة تحتوي على الكلوروفيل."},
            ],
            "examTipsAr": ["فرق جيداً بين موقع التفاعلات الضوئية (الثايلاكويد) ودورة كالفن (الستروما)."],
            "takeawaySummaryAr": "الضوء يُشحن في الثايلاكويد (ATP/NADPH) ثم يُستخدم في الستروما لبناء الجلوكوز.",
        },
        segs,
        "البناء الضوئي",
        80,
        "ar",
    )
    assert len(exp.sections) == 2
    assert exp.sections[0].timestamp == "00:00"
    assert exp.sections[1].startSeconds == 40
    assert "الألواح الشمسية" in (exp.sections[0].exampleOrAnalogyAr or "")
    assert len(exp.keyTerms) == 1
    assert exp.keyTerms[0].termEn == "Thylakoid"
    assert len(exp.examTipsAr) == 1

    # Grounded deterministic fallback when LLM returns None
    fb = normalize_lecture_explanation(None, segs, "البناء الضوئي", 80, "ar")
    assert len(fb.sections) >= 1
    assert "البناء الضوئي" in fb.overviewAr


def test_normalize_concept_graph_never_uses_camera_filename_as_root_title() -> None:
    from app.services.llm_service import is_generic_filename_title

    assert is_generic_filename_title("photo_2026-11-28_13-53-25")
    assert is_generic_filename_title("IMG_20261128_120000.jpg")
    assert is_generic_filename_title("Screenshot_2026-11-28")
    assert not is_generic_filename_title("التحليل الكيميائي")

    segs = [
        AnalysisSegmentInput(
            start_seconds=0,
            end_seconds=55,
            timestamp="00:00",
            text="1:52 70% 17/2\nالتحليل الكيميائي\nينقسم إلى تحليل وصفي وتحليل كمي",
        ),
    ]
    # 1. Fallback tree must NOT use camera filename as root node label
    fallback_tree = normalize_concept_graph(None, segs, 60, "photo_2026-11-28_13-53-25", "ar")
    assert "photo_" not in fallback_tree.labelAr
    assert "التحليل الكيميائي" in fallback_tree.labelAr

    # 2. Even if an LLM echoes the camera filename as root label, sanitizer replaces it with content topic
    llm_echoed = normalize_concept_graph(
        {
            "labelAr": "photo_2026-11-28_13-53-25",
            "summaryAr": "مراجعة التحليل الكيميائي",
            "children": [
                {"labelAr": "التحليل الوصفي", "summaryAr": "التعرف على مكونات المادة الأساسية", "children": []},
                {"labelAr": "التحليل الكمي", "summaryAr": "التعرف على نسبة كل مكون", "children": []},
            ],
        },
        segs,
        60,
        "photo_2026-11-28_13-53-25",
        "ar",
    )
    assert "photo_" not in llm_echoed.labelAr
    assert "التحليل الكيميائي" in llm_echoed.labelAr
    assert len(llm_echoed.children) == 2


def test_explanation_language_modes_ar_mix_en() -> None:
    from app.services.llm_service import (
        normalize_lecture_explanation,
        resolve_explanation_mode,
    )

    assert resolve_explanation_mode("ar", None) == "ar"
    assert resolve_explanation_mode("en", None) == "en"
    assert resolve_explanation_mode("mix", None) == "mix"
    assert resolve_explanation_mode("auto", None) == "mix"
    assert resolve_explanation_mode("auto", "ar") == "ar"
    assert resolve_explanation_mode("ar", "en") == "en"
    assert resolve_explanation_mode(None, None) == "mix"

    segs = [
        AnalysisSegmentInput(
            start_seconds=0,
            end_seconds=35,
            timestamp="00:00",
            text="النهاردة هنشرح زمن Present Perfect اللي بيتكون من have أو has زائد Past Participle مثل He has studied.",
        ),
    ]

    # 1. Pure Arabic mode ('ar') hides English termEn badges and sets languageMode='ar'
    ar_exp = normalize_lecture_explanation(
        {
            "overviewAr": "يشرح الدرس زمن المضارع التام وكيفية تكوينه في اللغة الإنجليزية.",
            "sections": [
                {
                    "titleAr": "تكوين زمن المضارع التام",
                    "timestamp": "00:00",
                    "explanationAr": "يتكون الزمن من الفعل المساعد متبوعاً بالتصريف الثالث للفعل.",
                    "keyPointsAr": ["يُستخدم للتعبير عن حدث بدأ في الماضي وله أثر في الحاضر"],
                    "exampleOrAnalogyAr": "مثال: لقد درس الطالب دروسه جيداً.",
                }
            ],
            "keyTerms": [
                {"termAr": "المضارع التام", "termEn": "Present Perfect", "meaningAr": "زمن يربط الماضي بالحاضر"}
            ],
            "examTipsAr": ["انتبه للفرق بين الماضي البسيط والمضارع التام"],
            "takeawaySummaryAr": "المضارع التام يربط بين حدث ماضٍ وأثره الحالي.",
        },
        segs,
        "قواعد الإنجليزية",
        40,
        "ar",
        language_mode="ar",
    )
    assert ar_exp.languageMode == "ar"
    assert len(ar_exp.sections) == 1
    assert ar_exp.keyTerms[0].termAr == "المضارع التام"
    assert ar_exp.keyTerms[0].termEn is None

    # 2. Mixed mode ('mix') preserves verbatim English subject matter inside Arabic explanation + termEn
    mix_exp = normalize_lecture_explanation(
        {
            "overviewAr": "شرح مبسّط لقاعدة Present Perfect وكيفية استخدام have/has مع Past Participle.",
            "sections": [
                {
                    "titleAr": "قاعدة تكوين Present Perfect",
                    "timestamp": "00:00",
                    "explanationAr": "نستخدم have أو has ثم التصريف الثالث (Past Participle) كما في الجملة He has studied.",
                    "keyPointsAr": ["القاعدة: Subject + have/has + P.P."],
                    "exampleOrAnalogyAr": "He has studied since morning.",
                }
            ],
            "keyTerms": [
                {"termAr": "المضارع التام", "termEn": "Present Perfect", "meaningAr": "زمن يتكون من have/has + P.P."}
            ],
        },
        segs,
        "English Grammar",
        40,
        "ar",
        language_mode="mix",
    )
    assert mix_exp.languageMode == "mix"
    assert "Present Perfect" in mix_exp.sections[0].titleAr
    assert "He has studied" in mix_exp.sections[0].explanationAr
    assert mix_exp.keyTerms[0].termEn == "Present Perfect"

    # 3. Pure English mode ('en') parses English-only LLM JSON and mirrors clean English fields
    en_exp = normalize_lecture_explanation(
        {
            "overviewEn": "A clear guide to forming and using the Present Perfect tense.",
            "sections": [
                {
                    "titleEn": "Present Perfect Structure",
                    "timestamp": "00:00",
                    "explanationEn": "Form the Present Perfect using have or has followed by the past participle.",
                    "keyPointsEn": ["Use has with singular subjects and have with plural subjects."],
                    "exampleOrAnalogyEn": "Example: He has studied all evening.",
                }
            ],
            "keyTerms": [
                {"termEn": "Present Perfect", "meaningEn": "A tense linking a past action to the present."}
            ],
            "examTipsEn": ["Always use the third form (past participle) after have/has."],
            "takeawaySummaryEn": "Combine have/has with the past participle to connect past actions to now.",
        },
        segs,
        "English Grammar",
        40,
        "en",
        language_mode="en",
    )
    assert en_exp.languageMode == "en"
    assert len(en_exp.sections) == 1
    assert en_exp.overviewEn.startswith("A clear guide")
    assert en_exp.overviewAr == en_exp.overviewEn
    assert en_exp.keyTerms[0].termEn == "Present Perfect"
    assert en_exp.keyTerms[0].meaningEn == "A tense linking a past action to the present."


def test_cross_script_concept_graph_and_english_only_quiz_normalize() -> None:
    ar_segs = [
        AnalysisSegmentInput(
            start_seconds=0,
            end_seconds=30,
            timestamp="00:00",
            text="البناء الضوئي يتم في البلاستيدة الخضراء وينقسم إلى تفاعلات ضوئية ودورة كالفن.",
        )
    ]
    # Pure English mind map translated from an Arabic lecture must NOT be rejected by same-script overlap guard
    en_tree = normalize_concept_graph(
        {
            "label": "Photosynthesis",
            "summary": "Process of converting light energy into chemical energy inside chloroplasts.",
            "timestamp": "00:00",
            "children": [
                {"label": "Light-Dependent Reactions", "summary": "Capture solar energy to make ATP.", "timestamp": "00:00", "children": []},
                {"label": "Calvin Cycle", "summary": "Fixes carbon dioxide into glucose.", "timestamp": "00:00", "children": []},
            ],
        },
        ar_segs,
        30,
        "البناء الضوئي",
        "en",
        explanation_mode="en",
        source_lang="ar",
    )
    assert en_tree.label == "Photosynthesis"
    assert en_tree.labelAr == "Photosynthesis"
    assert len(en_tree.children) == 2

    # English-only quiz JSON in 'en' mode parses cleanly even when optionsAr is omitted
    en_questions = normalize_quiz_questions(
        [
            {
                "questionEn": "Where does photosynthesis take place?",
                "optionsEn": ["Chloroplast", "Ribosome", "Nucleus", "Golgi apparatus"],
                "correctIndex": 0,
                "explanationEn": "Photosynthesis occurs inside chloroplasts.",
                "timestamp": "00:00",
            }
        ],
        ar_segs,
        quiz_count=3,
        lang="en",
        explanation_mode="en",
    )
    assert len(en_questions) == 1
    assert en_questions[0].questionEn == "Where does photosynthesis take place?"
    assert en_questions[0].questionAr == en_questions[0].questionEn
    assert en_questions[0].optionsAr[0] == "Chloroplast"
