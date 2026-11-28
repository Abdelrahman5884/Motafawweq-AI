# Motafawweq AI Microservice (`Motafawweq-ai` v2.0)

Modular **FastAPI** AI microservice powering **Motafawweq LMS** — built to run **100% locally on consumer GPUs (6 GB+ VRAM such as RTX 4050)** with automatic VRAM coordination (`gpu_manager.py`) and zero paid external APIs.

---

## Core AI Capabilities

1. **Hybrid Dual-Engine Speech-to-Text (STT)**
   - **Egyptian Arabic & Ar↔En Code-Switching (`mohammedaly22/QwenCleo-ASR`, 1.7B)**: Fine-tuned on `Qwen3-ASR-1.7B` specifically for Egyptian Arabic and embedded English terms (`DNA`, `ATP`, `React`, `Newton`) in Latin script.
   - **Multilingual 99+ Languages (`faster-whisper` `large-v3`)**: Automatic high-accuracy transcription for English, French, German, Spanish, Italian, Turkish, and more.
   - **Zero-VRAM Language Router + Silero VAD**: Lightweight CPU `faster-whisper` `small` detector (`0 MB VRAM`) routes Arabic/code-switched audio to `QwenCleo-ASR` and non-Arabic audio to `Whisper large-v3`, paired with CPU **Silero VAD** (`vad_chunker.py`) for clickable `[MM:SS]` timestamps.
   - **Multi-Source Media**: Audio/video file uploads + verified HTTPS YouTube/Vimeo URLs (`yt-dlp`).

2. **Local Bilingual Structured-JSON LLM (`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`)**
   - **Deep NotebookLM Mind Maps**: Full multi-level concept trees (up to depth 6 / 120 nodes) where every type, component, step, law, and example branches into explicit child nodes while `summary` strictly explains meaning — backed by deterministic post-processors (`expand_enumerated_summaries`, `collapse_redundant_wrappers`) and anti-hallucination grounding verification.
   - **Smart Chapter Indexing**: Timestamp-aligned video/audio lecture chapters.
   - **Exam-Level Practice Quiz Generator**: Bilingual 4-option MCQs with verified `correctIndex` and explanations from lecture transcripts, documents, or student mistake banks.
   - **Student Weak-Area AI Coach**: Root-cause diagnosis of past exam mistakes + personalized 3-step revision plans + targeted remediation drills.

3. **Multi-Modal Document & Image Extraction (`document_loader.py`)**
   - **Documents**: `PDF` (`pypdf`), `DOCX` (`python-docx`), `PPTX` (`python-pptx`), `TXT` / `MD`.
   - **Images (CPU EasyOCR, `0 MB VRAM`)**: Bilingual Arabic + English OCR (`JPG`, `PNG`, `WEBP`, `BMP`) for whiteboard photos, lecture slides, and handwritten/printed notes.

---

## Model Accuracy & Measured Benchmarks

### 1. Official Published Model Benchmarks
| Model | Role | Published Benchmark Metrics |
| --- | --- | --- |
| `mohammedaly22/QwenCleo-ASR` (1.7B) | Egyptian Arabic + Ar↔En Code-Switching STT | **19.85% WER** (~**80.15%** word accuracy), **10.52% CER** (~**89.48%** char accuracy) on 3,699 utterances; Arabic-only **19.08% WER**, Code-Switching **20.75% WER** (>3× more accurate than stock Whisper large-v3's ~63.94% WER on Egyptian Arabic) |
| `openai/whisper-large-v3` | Multilingual STT (99+ non-Arabic languages) | **3%–8% WER** (~**92%–97%** word accuracy) on major languages (English, French, German, Spanish, Italian); **2%–5% WER** on clean read speech |
| `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` | Bilingual Structured-JSON LLM (Chapters, Mind Map, Quiz, Coach) | **86.7% GSM8K**, **65.9% MATH**, **64.4% MMLU-redux**, **43.7% MMLU-Pro** |
| `EasyOCR` (`ar` + `en`, CPU) | Slide / Board Image OCR | Dual-script CRAFT + CRNN recognition running at **0 MB GPU VRAM** |

### 2. Real Local Empirical Benchmarks (RTX 4050 6 GB Laptop GPU)
| Pipeline Task | Measured Result | Latency |
| --- | --- | --- |
| **Live STT (`Whisper large-v3`, English audio)** | **100.0%** word accuracy (`0.0%` WER), language `en` detected accurately | `21.44s` |
| **Live Image OCR (`EasyOCR ar+en`, CPU)** | **100.0%** word accuracy on rendered science slide text | `7.43s` |
| **LLM Grounding Score (Arabic Biology)** | **93.8%** strict source-transcript grounding (anti-hallucination gate) | `106.04s` (all 4 tasks combined) |
| **LLM MCQ Structural Validity** | **100.0%** (4/4 valid MCQs with 4 distinct options, valid `correctIndex`, & explanation) | Included above |
| **Student AI Coach Diagnosis** | **100.0%** mistake coverage (`2/2` mistakes diagnosed + `3`-step personalized revision plan) | `222.08s` (queued behind active GPU load) |

---

## Automated Test Results
Run the AI test suite:
```powershell
pytest -v
```
- **`Motafawweq-ai` (`pytest`)**: **23/23 passed** (`tests/test_analysis_api.py`: 15 tests, `tests/test_stt_api.py`: 8 tests).

---

## Running Locally
```powershell
cd Motafawweq-ai
Copy-Item .env.example .env
.\run.ps1
```
Service listens on `http://127.0.0.1:8001` by default.

---

## API Endpoints
All `/api/v1/*` routes require `X-AI-Internal-Secret` matching Laravel's `AI_SERVICE_SECRET`.

- `GET /health` — Service, active engine, GPU & model readiness check.
- `POST /api/v1/stt/jobs` — Upload audio/video file → `202 Accepted`.
- `POST /api/v1/stt/jobs/from-url` — Submit HTTPS YouTube/Vimeo URL → `202 Accepted`.
- `GET /api/v1/stt/jobs/{job_id}` — Poll live progress, language, model, and timestamped segments.
- `DELETE /api/v1/stt/jobs/{job_id}` — Release completed STT job.
- `POST /api/v1/stt/transcribe` — Synchronous transcription for short clips.
- `POST /api/v1/analysis/jobs` — Submit structured LLM analysis (`chapters`, `concept_graph`, `quiz`, `summary`, `student_coach`) → `202 Accepted`.
- `POST /api/v1/analysis/jobs/from-document` — Extract & analyze `PDF`, `DOCX`, `PPTX`, `TXT`, or `Image` files → `202 Accepted`.
- `POST /api/v1/analysis/extract-text` — Synchronous multi-modal text extraction (documents + EasyOCR images).
- `GET /api/v1/analysis/jobs/{job_id}` — Poll LLM job status & structured JSON output.
- `DELETE /api/v1/analysis/jobs/{job_id}` — Release completed analysis job.
