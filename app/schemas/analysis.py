"""Pydantic v2 schemas for Lesson AI Analysis & Student AI Coach."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AnalysisTaskName = Literal[
    "polish_transcript",
    "explanation",
    "chapters",
    "concept_graph",
    "quiz",
    "summary",
    "student_coach",
]

ExplanationLanguageMode = Literal["ar", "mix", "en"]


class AnalysisSegmentInput(BaseModel):
    start_seconds: int = Field(default=0, ge=0)
    end_seconds: int = Field(default=0, ge=0)
    timestamp: str | None = Field(default=None, max_length=20)
    speaker: str | None = Field(default=None, max_length=120)
    text: str = Field(default="", max_length=4000)


class StudentMistakeInput(BaseModel):
    question: str = Field(min_length=2, max_length=600)
    subject: str = Field(default="", max_length=140)
    exam_title: str = Field(default="", max_length=200)
    student_answer: str = Field(default="", max_length=300)
    correct_answer: str = Field(default="", max_length=300)
    explanation: str = Field(default="", max_length=500)


class AnalysisJobCreateRequest(BaseModel):
    title: str = Field(default="", max_length=255)
    subject: str = Field(default="", max_length=120)
    grade: str = Field(default="", max_length=120)
    language: str | None = Field(default=None, max_length=16)
    explanation_language: str | None = Field(default=None, max_length=16)
    duration_seconds: int = Field(default=0, ge=0)
    tasks: list[AnalysisTaskName] = Field(
        default_factory=lambda: ["chapters", "concept_graph"],
        min_length=1,
        max_length=7,
    )
    quiz_count: int = Field(default=5, ge=2, le=12)
    segments: list[AnalysisSegmentInput] = Field(default_factory=list, max_length=1500)
    raw_text: str | None = Field(default=None, max_length=250000)
    mistakes: list[StudentMistakeInput] = Field(default_factory=list, max_length=40)


class ChapterItem(BaseModel):
    id: str
    title_ar: str
    title_en: str
    start_seconds: int = Field(ge=0)
    timestamp: str


class ConceptGraphNode(BaseModel):
    id: str
    label: str
    labelAr: str
    labelEn: str
    summaryAr: str | None = None
    startSeconds: int = Field(default=0, ge=0)
    timestamp: str = "00:00"
    children: list["ConceptGraphNode"] = Field(default_factory=list)


ConceptGraphNode.model_rebuild()


class QuizQuestionItem(BaseModel):
    id: str
    questionAr: str
    questionEn: str
    optionsAr: list[str] = Field(min_length=4, max_length=4)
    optionsEn: list[str] = Field(min_length=4, max_length=4)
    correctIndex: int = Field(ge=0, le=3)
    explanationAr: str
    explanationEn: str
    startSeconds: int | None = Field(default=None, ge=0)
    timestamp: str | None = None


class WeakAreaDiagnosisItem(BaseModel):
    id: str
    topicAr: str
    topicEn: str
    subjectAr: str
    severity: Literal["high", "medium", "low"] = "high"
    rootCauseAr: str
    rootCauseEn: str
    actionTipAr: str
    actionTipEn: str


class StudentCoachReport(BaseModel):
    overviewAr: str
    overviewEn: str
    revisionPlanAr: list[str] = Field(default_factory=list)
    revisionPlanEn: list[str] = Field(default_factory=list)
    diagnoses: list[WeakAreaDiagnosisItem] = Field(default_factory=list)


class ExplanationSectionItem(BaseModel):
    id: str
    titleAr: str
    titleEn: str
    startSeconds: int = Field(default=0, ge=0)
    timestamp: str = "00:00"
    explanationAr: str
    explanationEn: str
    keyPointsAr: list[str] = Field(default_factory=list)
    keyPointsEn: list[str] = Field(default_factory=list)
    exampleOrAnalogyAr: str | None = None
    exampleOrAnalogyEn: str | None = None


class KeyTermItem(BaseModel):
    termAr: str
    termEn: str | None = None
    meaningAr: str
    meaningEn: str | None = None


class LectureExplanation(BaseModel):
    languageMode: ExplanationLanguageMode = "mix"
    overviewAr: str
    overviewEn: str
    sections: list[ExplanationSectionItem] = Field(default_factory=list)
    keyTerms: list[KeyTermItem] = Field(default_factory=list)
    examTipsAr: list[str] = Field(default_factory=list)
    examTipsEn: list[str] = Field(default_factory=list)
    takeawaySummaryAr: str = ""
    takeawaySummaryEn: str = ""


class AnalysisResult(BaseModel):
    model: str
    device: str
    quantization: str
    language: str
    language_mode: ExplanationLanguageMode = "mix"
    processing_seconds: float
    summary_ar: str | None = None
    summary_en: str | None = None
    polished_segments: list[AnalysisSegmentInput] = Field(default_factory=list)
    explanation: LectureExplanation | None = None
    chapters: list[ChapterItem] = Field(default_factory=list)
    concept_graph: ConceptGraphNode | None = None
    concepts_count: int = Field(default=0, ge=0)
    quiz_questions: list[QuizQuestionItem] = Field(default_factory=list)
    extracted_segments: list[AnalysisSegmentInput] = Field(default_factory=list)
    coach_report: StudentCoachReport | None = None


class AnalysisJobCreatedResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    progress: int = 2
    stage: str = "queued"
    model: str
    tasks: list[AnalysisTaskName]


class AnalysisJobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    progress: int = Field(ge=0, le=100)
    stage: str
    model: str | None = None
    tasks: list[AnalysisTaskName] = Field(default_factory=list)
    error: str | None = None
    result: AnalysisResult | None = None


class ExtractTextResponse(BaseModel):
    kind: Literal["image", "document"]
    filename: str
    char_count: int = Field(ge=0)
    text: str = ""
    segments: list[AnalysisSegmentInput] = Field(default_factory=list)
