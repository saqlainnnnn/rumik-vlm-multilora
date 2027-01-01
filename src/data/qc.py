"""Ticket 06: Pure-CPU automated Audio QC Gate (duration, clipping, RMS, frame-energy SNR)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from src.data.schemas import AudioQCConfig, AudioSample, QCDecision, QCMetrics, QCReport

EPSILON = 1e-12
CLIP_THRESHOLD = 0.999


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile on an already-sorted non-empty sequence."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _to_mono_floats(waveform: Sequence[float] | Sequence[Sequence[float]]) -> list[float]:
    """Convert 1D or 2D (multi-channel) audio arrays/lists to normalized mono float list."""
    if len(waveform) == 0:
        return []
    first = waveform[0]
    if isinstance(first, (int, float)):
        return [float(x) for x in waveform]  # type: ignore[arg-type]

    # Multi-channel (either [channels, samples] or [samples, channels]); average channels.
    rows = [list(map(float, row)) for row in waveform]  # type: ignore[arg-type]
    if len(rows) <= 8 and all(len(r) == len(rows[0]) for r in rows):
        # Shape [channels, samples]
        num_ch = len(rows)
        num_samples = len(rows[0])
        return [sum(rows[c][i] for c in range(num_ch)) / num_ch for i in range(num_samples)]
    # Shape [samples, channels]
    return [sum(frame) / max(len(frame), 1) for frame in rows]


def _compute_qc_numpy(
    waveform: Any,
    sample_rate: int,
    cleaned_text: str,
    *,
    duration_override: float | None,
    frame_ms: int,
) -> QCMetrics | None:
    """Fast vectorized QC path when waveform is a NumPy ndarray (100x faster on Colab)."""
    if not hasattr(waveform, "ndim") or not hasattr(waveform, "astype"):
        return None
    try:
        import numpy as np
    except ImportError:
        return None

    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=0 if arr.shape[0] <= 8 else -1)
    num_samples = int(arr.shape[0])
    if num_samples == 0 or sample_rate <= 0:
        dur = float(duration_override) if duration_override and duration_override > 0 else 0.0
        return QCMetrics(
            duration_sec=round(dur, 4),
            rms_dbfs=-120.0,
            clipping_ratio=0.0,
            snr_db=0.0,
            text_len=len(cleaned_text),
        )

    duration = (
        float(duration_override)
        if duration_override is not None and duration_override > 0
        else num_samples / float(sample_rate)
    )
    rms = float(np.sqrt(np.mean(arr * arr)))
    rms_dbfs = 20.0 * math.log10(max(rms, EPSILON))
    clipping_ratio = float(np.mean(np.abs(arr) >= CLIP_THRESHOLD))

    frame_len = max(int(sample_rate * frame_ms / 1000), 1)
    num_frames = num_samples // frame_len
    if num_frames >= 4:
        framed = arr[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_powers = np.mean(framed * framed, axis=1)
        noise_power = max(float(np.percentile(frame_powers, 15.0)), EPSILON)
        speech_power = max(float(np.percentile(frame_powers, 90.0)), EPSILON)
        snr_db = max(0.0, 10.0 * math.log10(speech_power / noise_power))
    else:
        snr_db = 0.0

    return QCMetrics(
        duration_sec=round(duration, 4),
        rms_dbfs=round(rms_dbfs, 2),
        clipping_ratio=round(clipping_ratio, 6),
        snr_db=round(snr_db, 2),
        text_len=len(cleaned_text),
    )


def compute_audio_qc_metrics(
    waveform: Any,
    sample_rate: int,
    transcript: str,
    *,
    duration_override: float | None = None,
    frame_ms: int = 20,
) -> QCMetrics:
    """Compute duration, RMS dBFS, clipping ratio, and frame-energy SNR estimate."""
    cleaned_text = " ".join(transcript.split())
    np_metrics = _compute_qc_numpy(
        waveform,
        sample_rate,
        cleaned_text,
        duration_override=duration_override,
        frame_ms=frame_ms,
    )
    if np_metrics is not None:
        return np_metrics

    mono = _to_mono_floats(waveform)
    num_samples = len(mono)

    if num_samples == 0 or sample_rate <= 0:
        duration = float(duration_override) if duration_override and duration_override > 0 else 0.0
        return QCMetrics(
            duration_sec=round(duration, 4),
            rms_dbfs=-120.0,
            clipping_ratio=0.0,
            snr_db=0.0,
            text_len=len(cleaned_text),
        )

    duration = (
        float(duration_override)
        if duration_override is not None and duration_override > 0
        else num_samples / float(sample_rate)
    )

    sq_sum = 0.0
    clipped = 0
    for val in mono:
        abs_v = abs(val)
        if abs_v >= CLIP_THRESHOLD:
            clipped += 1
        sq_sum += val * val

    rms = math.sqrt(sq_sum / num_samples)
    rms_dbfs = 20.0 * math.log10(max(rms, EPSILON))
    clipping_ratio = clipped / num_samples

    # Estimate SNR via short-time frame power distribution (90th pct speech vs. 15th pct floor).
    frame_len = max(int(sample_rate * frame_ms / 1000), 1)
    frame_powers: list[float] = []
    for start in range(0, num_samples - frame_len + 1, frame_len):
        end = start + frame_len
        power = sum(mono[i] * mono[i] for i in range(start, end)) / frame_len
        frame_powers.append(power)

    if len(frame_powers) >= 4:
        frame_powers.sort()
        noise_power = max(_percentile(frame_powers, 15.0), EPSILON)
        speech_power = max(_percentile(frame_powers, 90.0), EPSILON)
        snr_db = max(0.0, 10.0 * math.log10(speech_power / noise_power))
    else:
        snr_db = 0.0

    return QCMetrics(
        duration_sec=round(duration, 4),
        rms_dbfs=round(rms_dbfs, 2),
        clipping_ratio=round(clipping_ratio, 6),
        snr_db=round(snr_db, 2),
        text_len=len(cleaned_text),
    )


def evaluate_sample_qc(
    sample: AudioSample,
    waveform: Any,
    qc_config: AudioQCConfig,
) -> QCDecision:
    """Apply all configured QC rules to a single sample and return explicit rejection reasons."""
    metrics = compute_audio_qc_metrics(
        waveform=waveform,
        sample_rate=sample.sample_rate,
        transcript=sample.transcript,
        duration_override=sample.duration_sec if sample.duration_sec > 0 else None,
        frame_ms=qc_config.frame_ms,
    )

    reasons: list[str] = []
    if metrics.text_len < qc_config.min_text_chars:
        reasons.append("empty_or_short_transcript")
    if metrics.duration_sec < qc_config.min_duration_sec:
        reasons.append("too_short")
    if metrics.duration_sec > qc_config.max_duration_sec:
        reasons.append("too_long")
    if metrics.clipping_ratio > qc_config.max_clipping_ratio:
        reasons.append("clipped")
    if metrics.rms_dbfs < qc_config.min_rms_dbfs:
        reasons.append("too_quiet")
    if metrics.snr_db < qc_config.min_snr_db:
        reasons.append("low_snr")

    return QCDecision(passed=len(reasons) == 0, reasons=reasons, metrics=metrics)


class QCAggregator:
    """Accumulates transparent per-filter acceptance and rejection counts."""

    def __init__(self, source: str) -> None:
        self._source = source
        self._seen = 0
        self._passed = 0
        self._passed_sec = 0.0
        self._rejections: dict[str, int] = {}

    def record(self, decision: QCDecision) -> None:
        self._seen += 1
        if decision.passed:
            self._passed += 1
            self._passed_sec += decision.metrics.duration_sec
        else:
            for reason in decision.reasons:
                self._rejections[reason] = self._rejections.get(reason, 0) + 1

    def to_report(self) -> QCReport:
        return QCReport(
            source=self._source,
            total_seen=self._seen,
            total_passed=self._passed,
            total_rejected=self._seen - self._passed,
            passed_hours=round(self._passed_sec / 3600.0, 4),
            rejection_counts=dict(sorted(self._rejections.items())),
        )
