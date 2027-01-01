"""Ticket 06: Multi-source audio ingestion (Rasa + Vaani + synthetic) and Adapter 1/2 selection.

Usage:
    # Local CPU dry-run (zero network / HF download):
    python -m src.data.ingest --dry-run --output-dir results/dry_run_manifests

    # Live streaming HF ingestion (respects max_hours cap to protect Colab CCUs/disk):
    python -m src.data.ingest --models-config configs/models.yaml \\
        --data-config configs/data.yaml --output-dir data/manifests
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import statistics
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from src.common.config import DatasetSourceConfig, ModelRegistryConfig, load_models_config
from src.common.logging import configure_logging
from src.data.qc import QCAggregator, evaluate_sample_qc
from src.data.schemas import (
    AdapterDatasetSelection,
    AdapterSelectionConfig,
    AudioSample,
    DataPipelineConfig,
    IngestManifestSummary,
    QCDecision,
    TranscriptPromptRecord,
    load_data_config,
)

logger = logging.getLogger(__name__)


def _parse_duration_field(raw_duration: Any) -> float:
    """Safely parse duration fields stored as strings (e.g. ai4bharat/Rasa) or numbers."""
    if raw_duration is None:
        return 0.0
    try:
        val = float(str(raw_duration).strip())
        return val if val > 0.0 and math.isfinite(val) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clean_text(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(text.split())


def _extract_audio_tuple(audio_field: Any, default_sr: int = 24000) -> tuple[Any, int]:
    """Extract (samples, sample_rate) from a HF dict, datasets 4.x AudioDecoder, or sequence."""
    if audio_field is None:
        return [], default_sr
    if isinstance(audio_field, (list, tuple)):
        return [float(x) for x in audio_field], default_sr
    if hasattr(audio_field, "__getitem__") and not isinstance(audio_field, (str, bytes)):
        try:
            raw_arr = audio_field["array"]
            sr = int(audio_field["sampling_rate"] or default_sr)
            if raw_arr is None:
                return [], sr
            return raw_arr, sr
        except (KeyError, IndexError, TypeError):
            pass
    return [], default_sr


def normalize_rasa_row(row: dict[str, Any], index: int) -> tuple[AudioSample, Any]:
    """Normalize a single row from ai4bharat/Rasa (Hindi schema) into AudioSample + waveform."""
    waveform, sr = _extract_audio_tuple(row.get("audio"), default_sr=48000)
    language = str(row.get("language") or "Hindi").strip()
    gender = str(row.get("gender") or "").strip().lower()
    style = str(row.get("style") or "neutral").strip().lower()
    filename = str(row.get("filename") or f"rasa_{index:06d}")
    wav_path = str(row.get("wav_path") or filename)
    duration = _parse_duration_field(row.get("duration"))
    if duration <= 0.0 and len(waveform) > 0 and sr > 0:
        duration = len(waveform) / float(sr)

    speaker_id = f"rasa_{language.lower()}_{gender or 'unknown'}"
    sample = AudioSample(
        sample_id=f"rasa:{filename}",
        source="rasa",
        speaker_id=speaker_id,
        gender=gender,
        language=language,
        style=style,
        transcript=_clean_text(row.get("text")),
        duration_sec=round(duration, 4),
        sample_rate=sr,
        audio_ref=wav_path,
    )
    return sample, waveform


def normalize_vaani_row(row: dict[str, Any], index: int) -> tuple[AudioSample, Any]:
    """Normalize a row from ARTPARK-IISc/Vaani-transcription-part into AudioSample + waveform.

    Note: `Vaani-transcription-part` does not include a `speaker_id` column by default;
    `speaker_id` is populated ONLY when explicitly present in the row so multi-speaker
    district recordings are never mistakenly treated as a single TTS speaker.
    """
    waveform, sr = _extract_audio_tuple(row.get("audio"), default_sr=16000)
    language = str(row.get("language") or "Hindi").strip()
    gender = str(row.get("gender") or "").strip().lower()
    state = str(row.get("state") or "").strip()
    district = str(row.get("district") or "").strip()
    transcript = _clean_text(row.get("transcript") or row.get("text"))
    raw_speaker = row.get("speaker_id")
    speaker_id = str(raw_speaker).strip() if raw_speaker and str(raw_speaker).strip() else None

    duration = _parse_duration_field(row.get("duration"))
    if duration <= 0.0 and len(waveform) > 0 and sr > 0:
        duration = len(waveform) / float(sr)

    audio_field = row.get("audio")
    audio_ref = f"vaani_{index:06d}"
    if isinstance(audio_field, dict) and audio_field.get("path"):
        audio_ref = str(audio_field["path"])

    sample = AudioSample(
        sample_id=f"vaani:{index:06d}",
        source="vaani",
        speaker_id=speaker_id,
        gender=gender,
        language=language,
        style="spontaneous",
        transcript=transcript,
        duration_sec=round(duration, 4),
        sample_rate=sr,
        audio_ref=audio_ref,
        state=state,
        district=district,
    )
    return sample, waveform


def stream_hf_dataset_rows(
    source_cfg: DatasetSourceConfig,
    *,
    decode_audio: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream rows from a Hugging Face dataset (or local path) without full download."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' library is required for live HF ingestion. "
            "Install with: uv pip install -e '.[train]'"
        ) from exc

    dataset_path = source_cfg.local_path or source_cfg.repo_id
    ds = load_dataset(
        dataset_path,
        name=source_cfg.config_name,
        split=source_cfg.split,
        streaming=True,
    )
    if not decode_audio and "audio" in getattr(ds, "column_names", []):
        ds = ds.cast_column("audio", Audio(decode=False))
    for row in ds:
        if isinstance(row, dict):
            yield row


def _make_speech_like_waveform(
    duration_sec: float,
    sample_rate: int,
    *,
    amplitude: float = 0.35,
    noise_amp: float = 0.002,
    clipped: bool = False,
    seed: int = 0,
) -> list[float]:
    """Generate a lightweight CPU synthetic speech-burst waveform for --dry-run testing."""
    rng = random.Random(seed)
    total = int(duration_sec * sample_rate)
    samples: list[float] = []
    # Alternate speech bursts (0.3s) and short inter-word pauses (0.12s) like real speech.
    period = max(int(0.42 * sample_rate), 1)
    active = max(int(0.30 * sample_rate), 1)
    for i in range(total):
        in_speech = (i % period) < active
        sig = amplitude * math.sin(2.0 * math.pi * 180.0 * i / sample_rate) if in_speech else 0.0
        val = sig + rng.uniform(-noise_amp, noise_amp)
        if clipped and in_speech:
            val = 1.0 if val >= 0 else -1.0
        samples.append(max(-1.0, min(1.0, val)))
    return samples


def generate_synthetic_dry_run_streams(
    *,
    seed: int = 42,
    sample_rate: int = 8000,
) -> tuple[list[tuple[AudioSample, list[float]]], list[tuple[AudioSample, list[float]]]]:
    """Build synthetic Rasa + Vaani streams covering clean, noisy, clipped, and short clips."""
    rasa_stream: list[tuple[AudioSample, list[float]]] = []
    studio_texts = [
        "आज का मौसम बहुत सुहावना है और हवा ठंडी चल रही है।",
        "भारत के विभिन्न राज्यों में विविध भाषाएं बोली जाती हैं।",
        "यह स्टूडियो रिकॉर्डिंग स्पष्ट उच्चारण के लिए तैयार की गई है।",
        "कृपया अपनी बैठक का समय कल सुबह दस बजे तय कर लें।",
    ]
    conv_texts = [
        "अरे यार, आज office का traffic तो सच में बहुत crazy था!",
        "सुनो भाई, weekend plan क्या है? Movie देखने चलें क्या?",
        "हाँ बिल्कुल, मैं दस minutes में call back करता हूँ।",
        "वाह, यह idea तो एकदम बढ़िया है, चलो अभी शुरू करते हैं!",
    ]

    # Clean neutral/studio Rasa Male samples.
    for i, text in enumerate(studio_texts):
        wav = _make_speech_like_waveform(3.0, sample_rate, seed=seed + i)
        rasa_stream.append(
            normalize_rasa_row(
                {
                    "filename": f"hi_male_neutral_{i:03d}.wav",
                    "text": text,
                    "language": "Hindi",
                    "gender": "Male",
                    "style": "neutral",
                    "duration": "3.0",
                    "wav_path": f"Hindi/male/neutral_{i:03d}.wav",
                    "audio": {"array": wav, "sampling_rate": sample_rate},
                },
                index=i,
            )
        )

    # Clean conversational/expressive Rasa Male samples.
    for j, text in enumerate(conv_texts):
        idx = 100 + j
        wav = _make_speech_like_waveform(3.2, sample_rate, seed=seed + idx)
        rasa_stream.append(
            normalize_rasa_row(
                {
                    "filename": f"hi_male_conv_{j:03d}.wav",
                    "text": text,
                    "language": "Hindi",
                    "gender": "Male",
                    "style": "conversational" if j % 2 == 0 else "happy",
                    "duration": "3.2",
                    "wav_path": f"Hindi/male/conv_{j:03d}.wav",
                    "audio": {"array": wav, "sampling_rate": sample_rate},
                },
                index=idx,
            )
        )

    # Intentionally defective samples to prove QC filters fire cleanly.
    rasa_stream.append(
        normalize_rasa_row(
            {
                "filename": "bad_too_short.wav",
                "text": "छोटा क्लिप",
                "language": "Hindi",
                "gender": "Male",
                "style": "neutral",
                "duration": "0.5",
                "audio": {
                    "array": _make_speech_like_waveform(0.5, sample_rate, seed=seed + 201),
                    "sampling_rate": sample_rate,
                },
            },
            index=201,
        )
    )
    rasa_stream.append(
        normalize_rasa_row(
            {
                "filename": "bad_clipped.wav",
                "text": "यह ऑडियो क्लिप्ड है और डिस्टॉर्टेड सुनाई देता है।",
                "language": "Hindi",
                "gender": "Male",
                "style": "neutral",
                "duration": "3.0",
                "audio": {
                    "array": _make_speech_like_waveform(
                        3.0, sample_rate, clipped=True, seed=seed + 202
                    ),
                    "sampling_rate": sample_rate,
                },
            },
            index=202,
        )
    )
    rasa_stream.append(
        normalize_rasa_row(
            {
                "filename": "bad_noisy.wav",
                "text": "इस रिकॉर्डिंग में बहुत ज्यादा शोर है।",
                "language": "Hindi",
                "gender": "Male",
                "style": "neutral",
                "duration": "3.0",
                "audio": {
                    "array": _make_speech_like_waveform(
                        3.0, sample_rate, amplitude=0.08, noise_amp=0.07, seed=seed + 203
                    ),
                    "sampling_rate": sample_rate,
                },
            },
            index=203,
        )
    )

    # Synthetic Vaani Hinglish stream (matches real Vaani-transcription-part: no speaker_id).
    vaani_transcripts = [
        "यह market के पास वाला metro station बहुत busy रहता है।",
        "आप online payment करके अपना ticket तुरंत book कर सकते हैं।",
        "सुबह के टाइम park में काफी लोग jogging और yoga करते हैं।",
        "मेरे phone की battery लो हो गई है, charger कहाँ रखा है?",
        "आज शाम को family के साथ dinner करने बाहर जाना है।",
        "इस दुकान पर fresh fruits और vegetables अच्छे rate पर मिलते हैं।",
        "School की बस ठीक सात बजकर तीस मिनट पर आ जाती है।",
        "क्या आप मुझे nearby hospital का रास्ता बता सकते हैं?",
    ]
    vaani_stream: list[tuple[AudioSample, list[float]]] = []
    for k, transcript in enumerate(vaani_transcripts):
        # Mix noisy field recordings & cleaner ones to exercise Vaani QC accounting.
        noise = 0.08 if k % 2 == 0 else 0.004
        wav = _make_speech_like_waveform(
            2.8, sample_rate, amplitude=0.25, noise_amp=noise, seed=seed + 300 + k
        )
        vaani_stream.append(
            normalize_vaani_row(
                {
                    "transcript": transcript,
                    "language": "Hindi",
                    "gender": "Male",
                    "state": "Uttar Pradesh",
                    "district": "Lucknow",
                    "audio": {"array": wav, "sampling_rate": sample_rate, "path": f"vaani_{k}.wav"},
                },
                index=k,
            )
        )

    return rasa_stream, vaani_stream


def _cap_by_hours(
    records: list[tuple[AudioSample, QCDecision]],
    max_hours: float,
) -> list[tuple[AudioSample, QCDecision]]:
    """Keep samples up to `max_hours` cumulative audio duration."""
    max_sec = max_hours * 3600.0
    kept: list[tuple[AudioSample, QCDecision]] = []
    acc_sec = 0.0
    for item in records:
        dur = item[1].metrics.duration_sec
        if kept and acc_sec + dur > max_sec:
            break
        kept.append(item)
        acc_sec += dur
    return kept


def _rank_by_preferred_styles(
    records: list[tuple[AudioSample, QCDecision]],
    preferred_styles: Sequence[str],
) -> list[tuple[AudioSample, QCDecision]]:
    """Sort samples so preferred styles come first while preserving deterministic order."""
    preferred_set = {s.lower() for s in preferred_styles}
    return sorted(
        records,
        key=lambda item: (
            0 if item[0].style.lower() in preferred_set else 1,
            -item[1].metrics.snr_db,
            item[0].sample_id,
        ),
    )


def select_adapter_datasets(
    *,
    rasa_passed: list[tuple[AudioSample, QCDecision]],
    vaani_passed: list[tuple[AudioSample, QCDecision]],
    selection_cfg: AdapterSelectionConfig,
    studio_adapter_name: str = "male_hi_studio",
    studio_speaker_tag: str = "kabir",
    conv_adapter_name: str = "male_hinglish_conv",
    conv_speaker_tag: str = "rohan",
) -> tuple[
    list[AdapterDatasetSelection],
    dict[str, list[AudioSample]],
]:
    """Select clean manifests for Adapter 1 (studio) & Adapter 2 (Vaani or Rasa fallback)."""
    target_gender = selection_cfg.target_gender.lower()

    rasa_gender = [
        item
        for item in rasa_passed
        if not item[0].gender or item[0].gender.lower() == target_gender
    ]
    vaani_gender = [
        item
        for item in vaani_passed
        if not item[0].gender or item[0].gender.lower() == target_gender
    ]

    # Adapter 1: Studio Hindi Male from ai4bharat/Rasa.
    studio_ordered = _rank_by_preferred_styles(rasa_gender, selection_cfg.studio_preferred_styles)
    studio_selected = _cap_by_hours(studio_ordered, selection_cfg.max_hours_per_adapter)
    studio_hours = sum(d.metrics.duration_sec for _, d in studio_selected) / 3600.0
    studio_snr = (
        statistics.median(d.metrics.snr_db for _, d in studio_selected) if studio_selected else 0.0
    )
    studio_speaker = (
        studio_selected[0][0].speaker_id or "rasa_hindi_male" if studio_selected else "none"
    )

    sel_studio = AdapterDatasetSelection(
        adapter_name=studio_adapter_name,
        speaker_tag=studio_speaker_tag,
        strategy="rasa_studio",
        selected_speaker_id=studio_speaker,
        sample_count=len(studio_selected),
        total_hours=round(studio_hours, 4),
        median_snr_db=round(studio_snr, 2),
        fallback_reason=None,
    )

    # Adapter 2: Check Vaani single-speaker candidates (requires explicit speaker_id + duration).
    by_vaani_speaker: dict[str, list[tuple[AudioSample, QCDecision]]] = {}
    for sample, decision in vaani_gender:
        if sample.speaker_id:
            by_vaani_speaker.setdefault(sample.speaker_id, []).append((sample, decision))

    qualifying_vaani: list[tuple[float, float, str, list[tuple[AudioSample, QCDecision]]]] = []
    for spk_id, items in by_vaani_speaker.items():
        total_hrs = sum(d.metrics.duration_sec for _, d in items) / 3600.0
        med_snr = statistics.median(d.metrics.snr_db for _, d in items)
        if total_hrs >= selection_cfg.min_vaani_speaker_hours:
            qualifying_vaani.append((med_snr, total_hrs, spk_id, items))

    if qualifying_vaani:
        qualifying_vaani.sort(key=lambda entry: (entry[0], entry[1], entry[2]), reverse=True)
        best_snr, _, best_spk, best_items = qualifying_vaani[0]
        conv_selected = _cap_by_hours(best_items, selection_cfg.max_hours_per_adapter)
        conv_hours = sum(d.metrics.duration_sec for _, d in conv_selected) / 3600.0
        sel_conv = AdapterDatasetSelection(
            adapter_name=conv_adapter_name,
            speaker_tag=conv_speaker_tag,
            strategy="vaani_single_speaker",
            selected_speaker_id=best_spk,
            sample_count=len(conv_selected),
            total_hours=round(conv_hours, 4),
            median_snr_db=round(best_snr, 2),
            fallback_reason=None,
        )
    else:
        reason = (
            "No Vaani samples carried an explicit speaker_id column (multi-speaker district audio)."
            if not by_vaani_speaker
            else (
                f"No single Vaani {target_gender} speaker met the "
                f"{selection_cfg.min_vaani_speaker_hours:.2f}h studio QC duration bar."
            )
        )
        conv_ordered = _rank_by_preferred_styles(rasa_gender, selection_cfg.conv_preferred_styles)
        conv_selected = _cap_by_hours(conv_ordered, selection_cfg.max_hours_per_adapter)
        conv_hours = sum(d.metrics.duration_sec for _, d in conv_selected) / 3600.0
        conv_snr = (
            statistics.median(d.metrics.snr_db for _, d in conv_selected) if conv_selected else 0.0
        )
        conv_speaker = (
            conv_selected[0][0].speaker_id or "rasa_hindi_male" if conv_selected else "none"
        )
        sel_conv = AdapterDatasetSelection(
            adapter_name=conv_adapter_name,
            speaker_tag=conv_speaker_tag,
            strategy="rasa_conversational_fallback",
            selected_speaker_id=conv_speaker,
            sample_count=len(conv_selected),
            total_hours=round(conv_hours, 4),
            median_snr_db=round(conv_snr, 2),
            fallback_reason=reason,
        )

    manifests = {
        studio_adapter_name: [s for s, _ in studio_selected],
        conv_adapter_name: [s for s, _ in conv_selected],
    }
    return [sel_studio, sel_conv], manifests


def split_vaani_transcripts(
    vaani_samples: Sequence[AudioSample],
    *,
    replay_limit: int,
    holdout_limit: int,
    min_text_chars: int = 3,
    seed: int = 42,
) -> tuple[list[TranscriptPromptRecord], list[TranscriptPromptRecord]]:
    """Deduplicate Vaani transcripts and build strictly disjoint replay vs. holdout sets."""
    seen_texts: set[str] = set()
    unique_samples: list[AudioSample] = []
    for sample in vaani_samples:
        cleaned = _clean_text(sample.transcript)
        if len(cleaned) < min_text_chars or cleaned in seen_texts:
            continue
        seen_texts.add(cleaned)
        unique_samples.append(sample)

    rng = random.Random(seed)
    rng.shuffle(unique_samples)

    # Allocate holdout first (at most 25% if total corpus is tiny) so eval stays leak-free.
    target_holdout = min(holdout_limit, max(1, len(unique_samples) // 4)) if unique_samples else 0
    holdout_slice = unique_samples[:target_holdout]
    replay_slice = unique_samples[target_holdout : target_holdout + replay_limit]

    holdout_records = [
        TranscriptPromptRecord(
            prompt_id=f"vaani_holdout_{i:05d}",
            transcript=s.transcript,
            language=s.language,
            state=s.state,
            district=s.district,
            split_role="holdout",
        )
        for i, s in enumerate(holdout_slice)
    ]
    replay_records = [
        TranscriptPromptRecord(
            prompt_id=f"vaani_replay_{i:05d}",
            transcript=s.transcript,
            language=s.language,
            state=s.state,
            district=s.district,
            split_role="replay",
        )
        for i, s in enumerate(replay_slice)
    ]
    return replay_records, holdout_records


def _write_jsonl(path: Path, records: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")


def run_ingestion_pipeline(
    *,
    models_config: ModelRegistryConfig,
    data_config: DataPipelineConfig,
    output_dir: Path,
    dry_run: bool = False,
    rasa_stream_override: Iterable[tuple[AudioSample, list[float]]] | None = None,
    vaani_stream_override: Iterable[tuple[AudioSample, list[float]]] | None = None,
) -> IngestManifestSummary:
    """Run multi-source ingestion, Audio QC Gate, Adapter 1/2 selection, and manifest export."""
    if rasa_stream_override is not None and vaani_stream_override is not None:
        rasa_iter: Iterable[tuple[AudioSample, list[float]]] = rasa_stream_override
        vaani_iter: Iterable[tuple[AudioSample, list[float]]] = vaani_stream_override
    elif dry_run:
        rasa_iter, vaani_iter = generate_synthetic_dry_run_streams(seed=data_config.seed)
    else:
        rasa_cfg = models_config.datasets["rasa"]
        vaani_cfg = models_config.datasets["vaani"]
        rasa_iter = (
            normalize_rasa_row(r, idx) for idx, r in enumerate(stream_hf_dataset_rows(rasa_cfg))
        )
        vaani_iter = (
            normalize_vaani_row(r, idx) for idx, r in enumerate(stream_hf_dataset_rows(vaani_cfg))
        )

    rasa_qc = QCAggregator("rasa")
    vaani_qc = QCAggregator("vaani")
    rasa_passed: list[tuple[AudioSample, QCDecision]] = []
    vaani_passed: list[tuple[AudioSample, QCDecision]] = []
    vaani_all_samples: list[AudioSample] = []

    target_gender = data_config.adapter_selection.target_gender.lower()
    # Stream enough Rasa audio to cover studio + conversational style selection budgets.
    rasa_stream_cap_sec = data_config.adapter_selection.max_hours_per_adapter * 3600.0 * 2.0
    rasa_kept_sec = 0.0

    for sample, waveform in rasa_iter:
        if sample.gender and sample.gender.lower() != target_gender:
            continue
        decision = evaluate_sample_qc(sample, waveform, data_config.qc)
        rasa_qc.record(decision)
        if decision.passed:
            rasa_passed.append((sample, decision))
            rasa_kept_sec += decision.metrics.duration_sec
            if not dry_run and rasa_kept_sec >= rasa_stream_cap_sec:
                break

    vaani_transcript_cap = (
        data_config.vaani_replay_transcript_limit + data_config.vaani_holdout_transcript_limit
    )
    for sample, waveform in vaani_iter:
        vaani_all_samples.append(sample)
        decision = evaluate_sample_qc(sample, waveform, data_config.qc)
        vaani_qc.record(decision)
        if decision.passed:
            vaani_passed.append((sample, decision))
        if not dry_run and len(vaani_all_samples) >= vaani_transcript_cap * 2:
            break

    adapter_specs = models_config.adapters
    studio_name = adapter_specs[0].name if len(adapter_specs) > 0 else "male_hi_studio"
    studio_tag = adapter_specs[0].speaker_tag if len(adapter_specs) > 0 else "kabir"
    conv_name = adapter_specs[1].name if len(adapter_specs) > 1 else "male_hinglish_conv"
    conv_tag = adapter_specs[1].speaker_tag if len(adapter_specs) > 1 else "rohan"

    selections, adapter_manifests = select_adapter_datasets(
        rasa_passed=rasa_passed,
        vaani_passed=vaani_passed,
        selection_cfg=data_config.adapter_selection,
        studio_adapter_name=studio_name,
        studio_speaker_tag=studio_tag,
        conv_adapter_name=conv_name,
        conv_speaker_tag=conv_tag,
    )

    replay_prompts, holdout_prompts = split_vaani_transcripts(
        vaani_all_samples,
        replay_limit=data_config.vaani_replay_transcript_limit,
        holdout_limit=data_config.vaani_holdout_transcript_limit,
        min_text_chars=data_config.qc.min_text_chars,
        seed=data_config.seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, str] = {}
    for adapter_name, samples in adapter_manifests.items():
        manifest_path = output_dir / f"{adapter_name}_samples.jsonl"
        _write_jsonl(manifest_path, samples)
        output_files[f"adapter:{adapter_name}"] = str(manifest_path)

    replay_path = output_dir / "vaani_replay_prompts.jsonl"
    holdout_path = output_dir / "vaani_holdout_prompts.jsonl"
    _write_jsonl(replay_path, replay_prompts)
    _write_jsonl(holdout_path, holdout_prompts)
    output_files["vaani_replay_prompts"] = str(replay_path)
    output_files["vaani_holdout_prompts"] = str(holdout_path)

    summary = IngestManifestSummary(
        is_dry_run=dry_run,
        qc_reports=[rasa_qc.to_report(), vaani_qc.to_report()],
        selections=selections,
        vaani_replay_transcripts_count=len(replay_prompts),
        vaani_holdout_transcripts_count=len(holdout_prompts),
        output_files=output_files,
    )
    summary_path = output_dir / "ingest_summary.json"
    summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    output_files["summary"] = str(summary_path)
    return summary


def format_ingest_summary(summary: IngestManifestSummary) -> str:
    """Render a readable terminal summary of QC filtering and adapter selection."""
    tag = "[DRY-RUN SYNTHETIC]" if summary.is_dry_run else "[LIVE HF STREAM]"
    lines = [
        "=" * 78,
        f"TICKET 06 INGESTION & AUDIO QC SUMMARY  |  {tag}",
        "=" * 78,
    ]
    for qc in summary.qc_reports:
        lines.append(
            f"QC [{qc.source:<5}] : seen={qc.total_seen}, passed={qc.total_passed} "
            f"({qc.passed_hours:.4f}h), rejected={qc.total_rejected}, "
            f"reasons={qc.rejection_counts}"
        )
    lines.append("-" * 78)
    for sel in summary.selections:
        lines.append(
            f"Adapter [{sel.adapter_name}] (tag={sel.speaker_tag}) -> "
            f"strategy={sel.strategy}, speaker={sel.selected_speaker_id}, "
            f"clips={sel.sample_count} ({sel.total_hours:.4f}h), med_snr={sel.median_snr_db} dB"
        )
        if sel.fallback_reason:
            lines.append(f"  Fallback reason: {sel.fallback_reason}")
    lines.extend(
        [
            "-" * 78,
            f"Vaani Prompts : replay={summary.vaani_replay_transcripts_count}, "
            f"holdout={summary.vaani_holdout_transcripts_count} (strictly disjoint)",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.ingest",
        description="Ingest Rasa + Vaani audio/transcripts through the automated Audio QC Gate.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to configs/models.yaml.",
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data.yaml"),
        help="Path to configs/data.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dry_run_manifests"),
        help="Directory to write JSONL manifests and ingest_summary.json.",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Optional override for max_hours_per_adapter.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run locally on CPU with synthetic Rasa + Vaani streams.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    models_config = load_models_config(args.models_config)
    data_config = load_data_config(args.data_config)
    if args.max_hours is not None:
        data_config.adapter_selection.max_hours_per_adapter = args.max_hours

    summary = run_ingestion_pipeline(
        models_config=models_config,
        data_config=data_config,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    print(format_ingest_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
