"""Secure text extraction for uploaded PDF, DOCX, PPTX, TXT, MD documents and Images (Arabic + English OCR)."""

from __future__ import annotations

import logging
import re
import threading
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from app.core.config import get_settings
from app.schemas.analysis import AnalysisSegmentInput

logger = logging.getLogger(__name__)

MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".pptx"}

MAX_ZIP_ENTRIES = 400
MAX_ZIP_XML_BYTES = 25 * 1024 * 1024  # 25 MB zip-bomb safety cap
MAX_IMAGE_SIDE_PX = 2048

_ocr_reader = None
_ocr_lock = threading.Lock()
_ocr_infer_sem = threading.Semaphore(2)


def _clean_doc_text(text: str) -> str:
    cleaned = ZERO_WIDTH_RE.sub("", text or "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = MULTISPACE_RE.sub(" ", cleaned)
    cleaned = MULTINEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _format_pseudo_timestamp(index: int, step_seconds: int = 60) -> tuple[int, str]:
    secs = max(0, index * step_seconds)
    mins, rem = divmod(secs, 60)
    return secs, f"{mins:02d}:{rem:02d}"


def _chunk_paragraphs(paragraphs: list[str], max_chars: int, target_chunk_size: int = 650) -> list[str]:
    chunks: list[str] = []
    buf = ""
    total = 0
    for para in paragraphs:
        cleaned = _clean_doc_text(para)
        if not cleaned:
            continue
        remaining = max_chars - total
        if remaining <= 0:
            break
        piece = cleaned[:remaining]
        if len(buf) + len(piece) > target_chunk_size and buf:
            chunks.append(buf.strip())
            buf = piece
        else:
            buf = f"{buf}\n{piece}".strip() if buf else piece
        total += len(piece)
    if buf:
        chunks.append(buf.strip())
    return chunks


def _read_zip_xml_safely(zf: zipfile.ZipFile, member_name: str, budget_left: int) -> bytes:
    info = zf.getinfo(member_name)
    if info.file_size > budget_left:
        raise ValueError("Document archive exceeds safe XML decompression limit.")
    # SECURITY: Never trust ZipInfo.file_size alone; enforce actual decompressed byte limit on stream.
    with zf.open(info, "r") as stream:
        data = stream.read(budget_left + 1)
    if len(data) > budget_left:
        raise ValueError("Document archive exceeds safe XML decompression limit.")
    return data


def _extract_docx_chunks(file_path: Path, max_chars: int) -> list[str]:
    """Extract ordered paragraph text from a .docx OpenXML archive using Python stdlib only."""
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            names = zf.namelist()
            if len(names) > MAX_ZIP_ENTRIES:
                raise ValueError("DOCX archive contains too many entries.")
            if "word/document.xml" not in names:
                raise ValueError("Invalid DOCX document: missing word/document.xml.")
            xml_bytes = _read_zip_xml_safely(zf, "word/document.xml", MAX_ZIP_XML_BYTES)
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded DOCX file is corrupted or not a valid Word document.") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ValueError("Unable to parse DOCX XML content.") from exc

    paragraphs: list[str] = []
    for elem in root.iter():
        if elem.tag.endswith("}p") or elem.tag == "p":
            texts = [
                node.text
                for node in elem.iter()
                if (node.tag.endswith("}t") or node.tag == "t") and node.text
            ]
            line = "".join(texts).strip()
            if line:
                paragraphs.append(line)

    return _chunk_paragraphs(paragraphs, max_chars=max_chars)


def _extract_pptx_chunks(file_path: Path, max_chars: int) -> list[str]:
    """Extract ordered slide text from a .pptx OpenXML presentation using Python stdlib only."""
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            names = zf.namelist()
            if len(names) > MAX_ZIP_ENTRIES:
                raise ValueError("PPTX archive contains too many entries.")

            slide_files = [
                n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml")
            ]

            def _slide_order(name: str) -> int:
                m = SLIDE_NUM_RE.search(name)
                return int(m.group(1)) if m else 99999

            slide_files.sort(key=_slide_order)
            raw_chunks: list[str] = []
            xml_budget = MAX_ZIP_XML_BYTES
            total_chars = 0

            for slide_name in slide_files:
                if total_chars >= max_chars or xml_budget <= 0:
                    break
                xml_bytes = _read_zip_xml_safely(zf, slide_name, xml_budget)
                xml_budget -= len(xml_bytes)
                try:
                    root = ET.fromstring(xml_bytes)
                except ET.ParseError:
                    continue

                texts = [
                    node.text.strip()
                    for node in root.iter()
                    if (node.tag.endswith("}t") or node.tag == "t") and node.text and node.text.strip()
                ]
                slide_text = _clean_doc_text(" ".join(texts))
                if not slide_text:
                    continue
                clipped = slide_text[: max_chars - total_chars]
                raw_chunks.append(clipped)
                total_chars += len(clipped)

            return raw_chunks
    except zipfile.BadZipFile as exc:
        raise ValueError("Uploaded PPTX file is corrupted or not a valid PowerPoint file.") from exc


def _get_ocr_reader():
    """Lazy-init CPU-only Arabic + English EasyOCR reader (0 MB GPU VRAM contention)."""
    global _ocr_reader
    if _ocr_reader is not None:
        return _ocr_reader

    with _ocr_lock:
        if _ocr_reader is not None:
            return _ocr_reader

        import easyocr

        settings = get_settings()
        model_dir = Path(settings.ocr_model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Initializing EasyOCR (ar + en, CPU, models=%s)...", model_dir)
        _ocr_reader = easyocr.Reader(
            ["ar", "en"],
            gpu=False,
            model_storage_directory=str(model_dir),
            verbose=False,
        )
        return _ocr_reader


def _extract_image_chunks(file_path: Path, max_chars: int) -> list[str]:
    """Extract Arabic + English text from whiteboard/notebook/slide images.

    Uses SHA-256 content cache first (0 tokens on repeat uploads), then routes across
    Gemini Vision -> Groq Multimodal -> OpenRouter Free -> NVIDIA Vision, with CPU EasyOCR fallback.
    """
    settings = get_settings()
    if settings.use_cloud:
        try:
            from app.services.ai_cache import get_ai_cache, hash_file
            from app.services.cloud_router import CloudAiRouter, get_cloud_router

            router = get_cloud_router() if settings is get_settings() else CloudAiRouter(settings)
            if router.configured_providers():
                cache = get_ai_cache()
                img_hash = hash_file(file_path)
                cached_text = cache.get("vision_ocr", img_hash)
                if isinstance(cached_text, str) and cached_text.strip():
                    paragraphs = [p.strip() for p in cached_text.split("\n") if p.strip()]
                    return _chunk_paragraphs(paragraphs, max_chars=max_chars, target_chunk_size=750)

                raw_vision, _model_lbl, _provider = router.extract_visual_text(file_path)
                vision_text = _clean_doc_text(raw_vision)
                if vision_text:
                    # Estimate ~1,200 vision tokens + output tokens saved on every repeat upload
                    cache.set("vision_ocr", img_hash, vision_text, estimated_tokens=1500 + len(vision_text) // 3)
                    paragraphs = [p.strip() for p in vision_text.split("\n") if p.strip()]
                    return _chunk_paragraphs(paragraphs, max_chars=max_chars, target_chunk_size=750)
        except Exception as exc:
            logger.warning("Free cloud Vision OCR failed (%s); falling back to local CPU EasyOCR.", exc)

    import numpy as np
    from PIL import Image, ImageOps

    try:
        with Image.open(file_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            w, h = img.size
            max_side = max(w, h)
            if max_side > MAX_IMAGE_SIDE_PX:
                scale = MAX_IMAGE_SIDE_PX / float(max_side)
                img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
            image_np = np.array(img)
    except Exception as exc:
        raise ValueError(f"Uploaded file is not a valid image: {exc}") from exc

    reader = _get_ocr_reader()
    with _ocr_infer_sem:
        detections = reader.readtext(image_np, detail=1, paragraph=True)
    if not detections:
        return []

    # Sort detections top-to-bottom so multi-line board notes stay in natural reading order
    ordered: list[tuple[float, str]] = []
    for item in detections:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        bbox = item[0]
        text = _clean_doc_text(str(item[1] or ""))
        if not text:
            continue
        try:
            top_y = float(min(pt[1] for pt in bbox))
        except Exception:
            top_y = 0.0
        ordered.append((top_y, text))

    ordered.sort(key=lambda pair: pair[0])
    paragraphs = [text for _, text in ordered]
    return _chunk_paragraphs(paragraphs, max_chars=max_chars, target_chunk_size=700)


def extract_document_segments(
    file_path: Path,
    max_chars: int = 120000,
    speaker_label: str | None = None,
) -> list[AnalysisSegmentInput]:
    """Extract clean study segments from a PDF, DOCX, PPTX, TXT, MD, or Image file."""
    suffix = file_path.suffix.lower()
    raw_chunks: list[str] = []
    default_speaker = "صورة مرفقة" if suffix in IMAGE_EXTENSIONS else "المستند"

    if suffix == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(file_path))
            if getattr(reader, "is_encrypted", False):
                raise ValueError("ملف PDF محمي بكلمة مرور ولا يمكن قراءته.")
            pages = reader.pages
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("تعذر قراءة ملف PDF؛ تأكد أن الملف سليم وغير تالف.") from exc

        total_chars = 0
        max_pdf_pages = 150
        for page_idx, page in enumerate(pages):
            if page_idx >= max_pdf_pages or total_chars >= max_chars:
                break
            try:
                page_text = _clean_doc_text(page.extract_text() or "")
            except Exception as exc:
                logger.warning("Failed to extract text from PDF page %d: %s", page_idx + 1, exc)
                continue
            if not page_text:
                continue
            raw_chunks.append(page_text[: max_chars - total_chars])
            total_chars += len(page_text)

        # If PDF is scanned images (0 selectable text), read it natively with Gemini Vision when available
        if not raw_chunks and get_settings().use_gemini:
            try:
                from app.services.gemini_service import get_gemini_client

                gemini = get_gemini_client()
                if gemini.is_configured:
                    vision_pdf_text = _clean_doc_text(gemini.extract_visual_text(file_path))
                    if vision_pdf_text:
                        paragraphs = [p.strip() for p in vision_pdf_text.split("\n") if p.strip()]
                        raw_chunks = _chunk_paragraphs(paragraphs, max_chars=max_chars, target_chunk_size=750)
            except Exception as exc:
                logger.warning("Gemini scanned-PDF Vision fallback failed: %s", exc)
    elif suffix == ".docx":
        raw_chunks = _extract_docx_chunks(file_path, max_chars=max_chars)
    elif suffix == ".pptx":
        raw_chunks = _extract_pptx_chunks(file_path, max_chars=max_chars)
    elif suffix in (".txt", ".md"):
        content = _clean_doc_text(file_path.read_text(encoding="utf-8", errors="ignore"))[:max_chars]
        if content:
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            raw_chunks = _chunk_paragraphs(paragraphs, max_chars=max_chars, target_chunk_size=600)
    elif suffix in IMAGE_EXTENSIONS:
        raw_chunks = _extract_image_chunks(file_path, max_chars=max_chars)
    else:
        raise ValueError(f"Unsupported document or image format: {suffix or 'unknown'}")

    speaker = (speaker_label or default_speaker)[:120]
    segments: list[AnalysisSegmentInput] = []
    for idx, chunk in enumerate(raw_chunks):
        start_secs, ts = _format_pseudo_timestamp(idx, step_seconds=60)
        segments.append(
            AnalysisSegmentInput(
                start_seconds=start_secs,
                end_seconds=start_secs + 55,
                timestamp=ts,
                speaker=speaker,
                text=chunk[:3500],
            )
        )

    return segments
