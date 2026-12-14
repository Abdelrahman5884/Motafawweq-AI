"""Media decoding, gentle loudness normalization, and safe embed audio extraction."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

logger = logging.getLogger(__name__)

ALLOWED_MEDIA_EXTENSIONS = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus",
    ".webm", ".flac", ".wma", ".mp4", ".mov", ".mkv", ".avi", ".ogv", ".m4v",
}

ALLOWED_EMBED_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "vimeo.com",
    "www.vimeo.com",
    "player.vimeo.com",
}

TARGET_SAMPLE_RATE = 16000


def sanitize_extension(filename: str | None) -> str:
    if not filename:
        return ".bin"
    ext = Path(filename).suffix.lower()
    return ext if ext in ALLOWED_MEDIA_EXTENSIONS else ".bin"


def _decode_with_pyav(file_path: Path, sampling_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Decode any audio/video container to 16 kHz mono float32 PCM via PyAV (PyAV 12–19+ compatible)."""
    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono",
        rate=sampling_rate,
    )

    chunks: list[np.ndarray] = []
    max_samples = sampling_rate * 7200  # 2-hour PCM ceiling (~230 MB int16 max)
    total_samples = 0
    with av.open(str(file_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio stream found in this media file.")

        stream = audio_streams[0]
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1)
                total_samples += int(arr.size)
                if total_samples > max_samples:
                    raise ValueError("Audio duration exceeds the maximum allowed limit (2 hours).")
                chunks.append(arr)

        # Flush buffered samples from resampler
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1)
            total_samples += int(arr.size)
            if total_samples > max_samples:
                raise ValueError("Audio duration exceeds the maximum allowed limit (2 hours).")
            chunks.append(arr)

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    pcm_i16 = np.concatenate(chunks)
    return pcm_i16.astype(np.float32) / 32768.0


def decode_and_prepare_audio(file_path: Path) -> tuple[np.ndarray, float]:
    """Decode any audio/video file to 16 kHz mono float32 PCM using PyAV (embedded FFmpeg).

    Applies gentle peak-safe gain boost ONLY for quiet recordings so distant
    classroom audio is clearly understood without distorting normal audio.
    """
    if not file_path.is_file() or file_path.stat().st_size == 0:
        raise ValueError("Uploaded media file is empty or unreadable.")

    try:
        audio = _decode_with_pyav(file_path, sampling_rate=TARGET_SAMPLE_RATE)
    except ValueError:
        raise
    except Exception as exc:
        logger.warning("Failed to decode media file %s: %s", file_path.name, exc)
        raise ValueError(
            "Unable to decode audio track from this file. Please ensure it is a valid audio or video file with sound."
        ) from exc

    if not isinstance(audio, np.ndarray) or audio.size == 0:
        raise ValueError("No audio samples were found in the uploaded file.")

    audio = np.asarray(audio, dtype=np.float32)
    duration_seconds = float(audio.shape[0]) / float(TARGET_SAMPLE_RATE)
    if duration_seconds < 0.15:
        raise ValueError("Audio clip is too short to transcribe.")

    # Replace any NaN/Inf samples and remove DC offset
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)

    mean_val = float(np.mean(audio))
    if abs(mean_val) > 1e-5:
        audio = audio - mean_val

    # Gentle high-pass pre-emphasis / rumble filter (~80 Hz) to suppress mic hum & AC noise
    if audio.shape[0] > 32:
        # 1st-order high-pass IIR approximation via short moving-average subtraction (~12.5 ms window)
        win = max(16, int(TARGET_SAMPLE_RATE / 80))
        if audio.shape[0] > win * 2:
            cumsum = np.cumsum(np.insert(audio.astype(np.float64), 0, 0.0))
            low_freq = (cumsum[win:] - cumsum[:-win]) / float(win)
            pad_left = win // 2
            pad_right = audio.shape[0] - low_freq.shape[0] - pad_left
            baseline = np.pad(low_freq, (pad_left, max(0, pad_right)), mode="edge")[: audio.shape[0]]
            audio = (audio - baseline.astype(np.float32)).astype(np.float32)

    # RMS + peak-safe speech leveling for consistent classroom & phone mic ASR clarity
    peak = float(np.max(np.abs(audio)))
    if peak > 0.001:
        active_samples = audio[np.abs(audio) > peak * 0.05]
        rms = float(np.sqrt(np.mean(active_samples * active_samples))) if active_samples.size > 0 else 0.0
        if 0.002 < rms < 0.11:
            target_gain = min(0.125 / rms, 0.92 / peak, 10.0)
            if target_gain > 1.05:
                audio = np.clip(audio * target_gain, -0.96, 0.96)
        elif peak < 0.25:
            gain = min(0.75 / peak, 10.0)
            audio = np.clip(audio * gain, -0.96, 0.96)

    return audio, duration_seconds


def validate_embed_url(raw_url: str) -> str:
    """Strictly allow HTTPS YouTube/Vimeo URLs only (SSRF defense)."""
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() != "https":
        raise ValueError("Only HTTPS YouTube or Vimeo links are supported for transcription.")

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_EMBED_HOSTS:
        raise ValueError("Only YouTube and Vimeo URLs are allowed for remote audio extraction.")

    return cleaned


def download_embed_audio(raw_url: str, target_dir: Path, max_bytes: int) -> Path:
    """Download the best audio-only stream from a verified YouTube/Vimeo link via yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise ValueError(
            "التفريغ المباشر من روابط YouTube/Vimeo غير متاح على الخادم السحابي؛ يرجى رفع ملف الصوت أو الفيديو أو صور السبورة/PDF مباشرة."
        ) from exc

    safe_url = validate_embed_url(raw_url)
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = f"embed_{uuid.uuid4().hex}"
    out_tmpl = str(target_dir / f"{stem}.%(ext)s")

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": max_bytes,
        "socket_timeout": 30,
        "retries": 2,
        "nocheckcertificate": False,
        "allowed_extractors": ["youtube", "vimeo", "Youtube", "Vimeo"],
        "match_filter": yt_dlp.utils.match_filter_func("!is_live & !is_upcoming & duration <= 7200"),
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(safe_url, download=True)
            if info is None:
                raise ValueError("Could not extract media metadata from this link.")
            downloaded = ydl.prepare_filename(info)
    except ValueError:
        for leftover in target_dir.glob(f"{stem}.*"):
            leftover.unlink(missing_ok=True)
        raise
    except Exception as exc:
        for leftover in target_dir.glob(f"{stem}.*"):
            leftover.unlink(missing_ok=True)
        logger.warning("yt-dlp download failed for %s: %s", safe_url, exc)
        raise ValueError(
            "Could not fetch audio from this video link. Make sure the video is public and accessible, or upload the audio/video file directly."
        ) from exc

    path = Path(downloaded)
    if not path.is_file():
        matches = list(target_dir.glob(f"{stem}.*"))
        if not matches:
            raise ValueError("Downloaded audio stream could not be located.")
        path = matches[0]

    if path.stat().st_size > max_bytes:
        path.unlink(missing_ok=True)
        raise ValueError("Remote video audio exceeds the maximum allowed size.")

    return path
