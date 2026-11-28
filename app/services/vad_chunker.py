"""Silero VAD speech segmentation for accurate timestamps and bounded VRAM chunking."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class SpeechChunk:
    start_sec: float
    end_sec: float
    audio: np.ndarray


def _find_lowest_energy_split(
    audio: np.ndarray,
    start_sample: int,
    min_end_sample: int,
    max_end_sample: int,
    sample_rate: int = SAMPLE_RATE,
) -> int:
    """Pick the quietest 100ms window inside [min_end, max_end] to avoid mid-word cuts."""
    window = int(0.10 * sample_rate)
    step = int(0.05 * sample_rate)
    best_pos = max_end_sample
    best_energy = float("inf")

    upper = min(max_end_sample, audio.shape[0]) - window
    lower = max(start_sample + window, min_end_sample)
    if lower >= upper:
        return min(max_end_sample, audio.shape[0])

    for pos in range(lower, upper, step):
        frame = audio[pos : pos + window]
        energy = float(np.mean(frame * frame))
        if energy < best_energy:
            best_energy = energy
            best_pos = pos + window // 2

    return best_pos


def _split_long_span(
    audio: np.ndarray,
    span_start: int,
    span_end: int,
    max_chunk_sec: float,
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[int, int]]:
    max_samples = int(max_chunk_sec * sample_rate)
    min_samples = int(max(8.0, max_chunk_sec * 0.65) * sample_rate)
    spans: list[tuple[int, int]] = []
    cursor = span_start

    while span_end - cursor > max_samples:
        cut = _find_lowest_energy_split(
            audio,
            cursor,
            cursor + min_samples,
            cursor + max_samples,
            sample_rate=sample_rate,
        )
        if cut <= cursor:
            cut = cursor + max_samples
        spans.append((cursor, cut))
        cursor = cut

    if span_end > cursor:
        spans.append((cursor, span_end))

    return spans


def segment_speech_with_vad(
    audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    target_chunk_sec: float = 16.0,
    max_chunk_sec: float = 24.0,
    max_merge_gap_sec: float = 1.25,
    pad_sec: float = 0.22,
) -> list[SpeechChunk]:
    """Run CPU Silero VAD and group speech spans into timestamped chunks <= max_chunk_sec."""
    total_samples = int(audio.shape[0])
    if total_samples == 0:
        return []

    raw_spans: list[tuple[int, int]] = []
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        vad_opts = VadOptions(
            threshold=0.38,
            min_speech_duration_ms=220,
            min_silence_duration_ms=420,
            speech_pad_ms=int(pad_sec * 1000),
        )
        timestamps = get_speech_timestamps(audio, vad_options=vad_opts, sampling_rate=sample_rate)
        for item in timestamps:
            s = max(0, int(item["start"]))
            e = min(total_samples, int(item["end"]))
            if e - s >= int(0.15 * sample_rate):
                raw_spans.append((s, e))
    except Exception as exc:
        logger.warning("Silero VAD unavailable, falling back to fixed windows: %s", exc)

    # Fallback if VAD filtered everything (e.g. very faint audio)
    if not raw_spans:
        raw_spans = [(0, total_samples)]

    # Group short consecutive utterances into balanced chunks without exceeding max_chunk_sec
    max_samples = int(max_chunk_sec * sample_rate)
    target_samples = int(target_chunk_sec * sample_rate)
    max_gap_samples = int(max_merge_gap_sec * sample_rate)
    pad_samples = int(pad_sec * sample_rate)

    grouped: list[tuple[int, int]] = []
    cur_start, cur_end = raw_spans[0]

    for seg_start, seg_end in raw_spans[1:]:
        gap = max(0, seg_start - cur_end)
        projected_len = seg_end - cur_start
        current_len = cur_end - cur_start

        if gap <= max_gap_samples and projected_len <= max_samples and current_len < target_samples:
            cur_end = max(cur_end, seg_end)
        else:
            grouped.extend(_split_long_span(audio, cur_start, cur_end, max_chunk_sec, sample_rate))
            cur_start, cur_end = seg_start, seg_end

    grouped.extend(_split_long_span(audio, cur_start, cur_end, max_chunk_sec, sample_rate))

    chunks: list[SpeechChunk] = []
    for s, e in grouped:
        padded_s = max(0, s - pad_samples)
        padded_e = min(total_samples, e + pad_samples)
        clip = np.ascontiguousarray(audio[padded_s:padded_e], dtype=np.float32)
        if clip.size < int(0.15 * sample_rate):
            continue
        chunks.append(
            SpeechChunk(
                start_sec=round(s / float(sample_rate), 2),
                end_sec=round(e / float(sample_rate), 2),
                audio=clip,
            )
        )

    return chunks


def extract_language_probe_audio(
    audio: np.ndarray,
    chunks: list[SpeechChunk],
    *,
    max_probe_sec: float = 28.0,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Concatenate up to max_probe_sec of real VAD speech for accurate language detection."""
    max_samples = int(max_probe_sec * sample_rate)
    if not chunks:
        return audio[:max_samples]

    collected: list[np.ndarray] = []
    total = 0
    for ch in chunks:
        if total >= max_samples:
            break
        remaining = max_samples - total
        piece = ch.audio[:remaining]
        collected.append(piece)
        total += piece.shape[0]

    return np.concatenate(collected) if collected else audio[:max_samples]
