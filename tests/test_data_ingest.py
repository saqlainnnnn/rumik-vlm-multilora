"""CPU unit tests for Ticket 06: Rasa/Vaani ingestion, Audio QC Gate, and Adapter 2 fallback."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.data.ingest import (
    _make_speech_like_waveform,
    main,
    normalize_rasa_row,
    normalize_vaani_row,
    select_adapter_datasets,
    split_vaani_transcripts,
)
from src.data.qc import evaluate_sample_qc
from src.data.schemas import (
    AdapterSelectionConfig,
    AudioQCConfig,
    AudioSample,
    QCDecision,
    QCMetrics,
    load_data_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_data_config_defaults() -> None:
    cfg = load_data_config(REPO_ROOT / "configs" / "data.yaml")
    assert cfg.target_sample_rate == 24000
    assert cfg.qc.min_duration_sec == 1.5
    assert cfg.qc.max_duration_sec == 20.0
    assert cfg.qc.min_snr_db == 15.0
    assert cfg.adapter_selection.max_hours_per_adapter == 6.0


def test_normalize_rasa_parses_string_duration_and_vaani_respects_missing_speaker_id() -> None:
    rasa_sample, _ = normalize_rasa_row(
        {
            "filename": "hi_001.wav",
            "text": "नमस्ते दुनिया",
            "language": "Hindi",
            "gender": "Male",
            "style": "Neutral",
            "duration": "4.25",
            "wav_path": "Hindi/hi_001.wav",
            "audio": {"array": [0.1, -0.1], "sampling_rate": 48000},
        },
        index=0,
    )
    assert rasa_sample.duration_sec == 4.25
    assert rasa_sample.speaker_id == "rasa_hindi_male"
    assert rasa_sample.style == "neutral"

    vaani_sample, _ = normalize_vaani_row(
        {
            "transcript": "यह market बहुत बड़ा है",
            "language": "Hindi",
            "gender": "Male",
            "state": "Bihar",
            "district": "Patna",
            "audio": {"array": [0.0] * 16000, "sampling_rate": 16000},
        },
        index=7,
    )
    assert vaani_sample.speaker_id is None
    assert vaani_sample.transcript == "यह market बहुत बड़ा है"
    assert vaani_sample.duration_sec == 1.0


def test_normalize_rasa_supports_datasets_v4_audio_decoder_object() -> None:
    class _FakeAudioDecoder:
        def __getitem__(self, key: str) -> object:
            if key == "array":
                return [0.2, -0.2, 0.3, -0.3]
            if key == "sampling_rate":
                return 48000
            raise KeyError(key)

    sample, wav = normalize_rasa_row(
        {
            "filename": "book_001.wav",
            "text": "यह एक परीक्षण है।",
            "language": "Hindi",
            "gender": "Male",
            "style": "BOOK",
            "duration": "3.4",
            "audio": _FakeAudioDecoder(),
        },
        index=0,
    )
    assert sample.style == "book"
    assert sample.sample_rate == 48000
    assert len(wav) == 4


def test_audio_qc_gate_enforces_every_rejection_rule() -> None:
    qc = AudioQCConfig()
    sr = 8000
    base = AudioSample(
        sample_id="s1",
        source="rasa",
        speaker_id="spk1",
        gender="male",
        transcript="यह एक साफ रिकॉर्डिंग है।",
        duration_sec=3.0,
        sample_rate=sr,
    )

    clean_wav = _make_speech_like_waveform(3.0, sr, amplitude=0.35, noise_amp=0.002, seed=1)
    assert evaluate_sample_qc(base, clean_wav, qc).passed is True

    # Too short
    short_sample = base.model_copy(update={"duration_sec": 0.4})
    res_short = evaluate_sample_qc(short_sample, _make_speech_like_waveform(0.4, sr, seed=2), qc)
    assert not res_short.passed and "too_short" in res_short.reasons

    # Too long
    long_sample = base.model_copy(update={"duration_sec": 25.0})
    res_long = evaluate_sample_qc(long_sample, clean_wav, qc)
    assert not res_long.passed and "too_long" in res_long.reasons

    # Clipped
    clipped_wav = _make_speech_like_waveform(3.0, sr, clipped=True, seed=3)
    res_clip = evaluate_sample_qc(base, clipped_wav, qc)
    assert not res_clip.passed and "clipped" in res_clip.reasons

    # Too quiet
    quiet_wav = [0.0005 * math.sin(i) for i in range(sr * 3)]
    res_quiet = evaluate_sample_qc(base, quiet_wav, qc)
    assert not res_quiet.passed and "too_quiet" in res_quiet.reasons

    # Low SNR (constant loud noise)
    noisy_wav = _make_speech_like_waveform(3.0, sr, amplitude=0.05, noise_amp=0.08, seed=4)
    res_noisy = evaluate_sample_qc(base, noisy_wav, qc)
    assert not res_noisy.passed and "low_snr" in res_noisy.reasons

    # Empty transcript
    empty_txt = base.model_copy(update={"transcript": "  "})
    res_txt = evaluate_sample_qc(empty_txt, clean_wav, qc)
    assert not res_txt.passed and "empty_or_short_transcript" in res_txt.reasons


def test_select_adapter_datasets_supports_primary_vaani_and_deterministic_fallback() -> None:
    def _passed(sample: AudioSample, snr: float, dur: float) -> tuple[AudioSample, QCDecision]:
        return (
            sample,
            QCDecision(
                passed=True,
                metrics=QCMetrics(
                    duration_sec=dur, rms_dbfs=-18.0, clipping_ratio=0.0, snr_db=snr, text_len=20
                ),
            ),
        )

    rasa_items = [
        _passed(
            AudioSample(
                sample_id="rasa:1",
                source="rasa",
                speaker_id="rasa_hindi_male",
                gender="male",
                style="neutral",
                transcript="शुद्ध हिंदी वाक्य",
                duration_sec=5.0,
            ),
            snr=32.0,
            dur=5.0,
        ),
        _passed(
            AudioSample(
                sample_id="rasa:2",
                source="rasa",
                speaker_id="rasa_hindi_male",
                gender="male",
                style="conversational",
                transcript="अरे भाई क्या हाल हैं",
                duration_sec=5.0,
            ),
            snr=31.0,
            dur=5.0,
        ),
    ]

    # Case A: Vaani has no speaker_id -> deterministic fallback to Rasa conversational subset.
    vaani_no_spk = [
        _passed(
            AudioSample(
                sample_id="vaani:1",
                source="vaani",
                speaker_id=None,
                gender="male",
                transcript="market में traffic है",
                duration_sec=3600.0,
            ),
            snr=25.0,
            dur=3600.0,
        )
    ]
    sel_fallback, manifests_fb = select_adapter_datasets(
        rasa_passed=rasa_items,
        vaani_passed=vaani_no_spk,
        selection_cfg=AdapterSelectionConfig(
            max_hours_per_adapter=1.0, min_vaani_speaker_hours=1.0
        ),
    )
    assert sel_fallback[0].strategy == "rasa_studio"
    assert sel_fallback[1].strategy == "rasa_conversational_fallback"
    assert sel_fallback[1].fallback_reason is not None
    assert manifests_fb["male_hinglish_conv"][0].style == "conversational"

    # Case B: Vaani has an explicit clean single speaker >= min_vaani_speaker_hours -> primary path.
    vaani_with_spk = [
        _passed(
            AudioSample(
                sample_id="vaani:clean_spk_1",
                source="vaani",
                speaker_id="vaani_male_spk42",
                gender="male",
                transcript="आज office में presentation है",
                duration_sec=3700.0,
            ),
            snr=28.0,
            dur=3700.0,
        )
    ]
    sel_primary, manifests_p = select_adapter_datasets(
        rasa_passed=rasa_items,
        vaani_passed=vaani_with_spk,
        selection_cfg=AdapterSelectionConfig(
            max_hours_per_adapter=2.0, min_vaani_speaker_hours=1.0
        ),
    )
    assert sel_primary[1].strategy == "vaani_single_speaker"
    assert sel_primary[1].selected_speaker_id == "vaani_male_spk42"
    assert sel_primary[1].fallback_reason is None
    assert manifests_p["male_hinglish_conv"][0].speaker_id == "vaani_male_spk42"


def test_split_vaani_transcripts_is_strictly_disjoint() -> None:
    samples = [
        AudioSample(sample_id=f"v:{i}", source="vaani", transcript=f"Hinglish prompt number {i}")
        for i in range(20)
    ]
    replay, holdout = split_vaani_transcripts(samples, replay_limit=15, holdout_limit=5, seed=42)
    replay_texts = {r.transcript for r in replay}
    holdout_texts = {h.transcript for h in holdout}
    assert len(holdout_texts) == 5
    assert len(replay_texts) == 15
    assert replay_texts.isdisjoint(holdout_texts)


def test_cli_dry_run_writes_all_manifests_and_summary(tmp_path: Path) -> None:
    exit_code = main(
        [
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--data-config",
            str(REPO_ROOT / "configs" / "data.yaml"),
            "--output-dir",
            str(tmp_path),
            "--dry-run",
        ]
    )
    assert exit_code == 0
    summary_path = tmp_path / "ingest_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["is_dry_run"] is True
    assert summary["qc_reports"][0]["total_rejected"] == 3
    assert summary["selections"][0]["strategy"] == "rasa_studio"
    assert summary["selections"][1]["strategy"] == "rasa_conversational_fallback"
    assert (tmp_path / "male_hi_studio_samples.jsonl").exists()
    assert (tmp_path / "male_hinglish_conv_samples.jsonl").exists()
    assert (tmp_path / "vaani_replay_prompts.jsonl").exists()
    assert (tmp_path / "vaani_holdout_prompts.jsonl").exists()
