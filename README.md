# Motafawweq AI Microservice (`Motafawweq-ai` v3.0 — NotebookLM-Grade Engine)

Modular **FastAPI** AI microservice powering **Motafawweq LMS** with a **Cloud-First Google Gemini Native Multimodal Engine** (the exact same model family powering Google NotebookLM!) + **100% Local Offline GPU/CPU Fallback** for consumer GPUs (`RTX 4050 6 GB`).

---

## Architecture: Cloud-First NotebookLM Quality + Offline Fallback

### 1. Primary Engine (`AI_PROVIDER=auto` / `gemini` — Google Gemini API)
Set `GEMINI_API_KEY` in `Motafawweq-ai/.env` (free key in 30 seconds at https://aistudio.google.com/apikey):
- **Native Multimodal Audio STT (`gemini-2.5-flash`)**: Listens directly to Egyptian Arabic, MSA, and embedded English scientific/technical terms (`ATP`, `DNA`, `Python`, `Machine Learning`) with ~96%–99% accuracy and accurate `[MM:SS]` timestamps in **5–10 seconds** (`0 MB` local GPU VRAM).
- **Native Vision & Scanned PDF OCR (`gemini-2.5-flash`)**: Reads handwritten Arabic whiteboards, classroom photos, mathematical formulas, chemical equations, diagrams, and scanned PDFs.
- **Full AI Private-Tutor Lecture Explanation (`explanation`)**: Generates rich, section-by-section Arabic explanations with timestamps, key points, examples/analogies, bilingual key-terms glossary, exam tips, and quick revision takeaways.
- **Deep NotebookLM Mind Maps (`concept_graph`)**: Multi-level (up to 6 levels / 120 nodes) zero-hallucination interactive concept trees with explicit child branching.
- **Smart Chapters, Exam Quizzes & Student Weak-Area Coach**: `180K` char input context & `8,192` output tokens with automatic model fallback (`gemini-2.5-flash` → `gemini-2.5-pro` → dynamic `models.list()`).

### 2. Automatic Local Offline Fallback (`AI_PROVIDER=local` or when no API key is set)
- **Speech-to-Text**: `mohammedaly22/QwenCleo-ASR` (1.7B, Egyptian Arabic + Ar↔En code-switching, `19.85% WER`) + `faster-whisper` `large-v3` (99+ languages) + CPU Silero VAD + audio high-pass & RMS leveling + context prompting.
- **Structured LLM**: `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`4-bit NF4`) with LLM Arabic ASR proofreading (`polish_transcript`), lecture explanation, deep mind maps, quizzes, and student coach.
- **Image OCR**: CPU `EasyOCR` (`ar` + `en`, `0 MB VRAM`) + stdlib `PDF`/`DOCX`/`PPTX`/`TXT` extraction.

---

## Quick Setup (30 Seconds for NotebookLM Quality)
```powershell
cd Motafawweq-ai
Copy-Item .env.example .env
# Edit .env and paste your free key from https://aistudio.google.com/apikey into GEMINI_API_KEY=...
.\run.ps1
```
Service listens on `http://127.0.0.1:8001` by default. Check `GET http://127.0.0.1:8001/health` to confirm `"provider": "gemini"`.

---

## Automated Tests
```powershell
pytest -v
```

## API Endpoints
All `/api/v1/*` routes require `X-AI-Internal-Secret` matching Laravel's `AI_SERVICE_SECRET`.
- `GET /health` — Service health, active provider (`gemini` or `local`), GPU & capabilities.
- `POST /api/v1/stt/jobs` / `POST /api/v1/stt/jobs/from-url` — Async audio/video/YouTube transcription (accepts optional `context`).
- `GET /api/v1/stt/jobs/{job_id}` / `DELETE /api/v1/stt/jobs/{job_id}` — Poll or clean up STT job.
- `POST /api/v1/analysis/jobs` — Structured analysis (`polish_transcript`, `explanation`, `chapters`, `concept_graph`, `quiz`, `summary`, `student_coach`).
- `POST /api/v1/analysis/jobs/from-document` — Async document/image analysis (`PDF`, `DOCX`, `PPTX`, `TXT`, `MD`, images).
- `POST /api/v1/analysis/extract-text` — Synchronous Vision OCR / document text extraction.
- `GET /api/v1/analysis/jobs/{job_id}` / `DELETE /api/v1/analysis/jobs/{job_id}` — Poll or clean up analysis job.
