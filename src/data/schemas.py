"""Typed schemas for Ticket 06 multi-source audio ingestion and QC gating."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class AudioQCConfig(BaseModel):
    """Thresholds governing the automated Audio QC Gate."""

    min_duration_sec: float = Field(default=1.5, gt=0.0)
    max_duration_sec: float = Field(default=20.0, gt=0.0)
    max_clipping_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    min_rms_dbfs: float = Field(default=-45.0, le=0.0)
    min_snr_db: float = Field(default=15.0, ge=0.0)
    min_text_chars: int = Field(default=3, ge=1)
    frame_ms: int = Field(default=20, ge=5, le=100)


class AdapterSelectionConfig(BaseModel):
    """Selection budgets and fallback policy for Adapter 1 & Adapter 2."""

    max_hours_per_adapter: float = Field(default=6.0, gt=0.0)
    min_vaani_speaker_hours: float = Field(default=1.0, gt=0.0)
    target_gender: str = Field(default="male", min_length=1)
    studio_preferred_styles: list[str] = Field(
        default_factory=lambda: ["neutral", "news", "narration", "wikipedia", "book"]
    )
    conv_preferred_styles: list[str] = Field(
        default_factory=lambda: [
            "conversational",
            "happy",
            "excited",
            "sad",
            "angry",
            "surprise",
            "fear",
            "disgust",
            "command",
        ]
    )


class PrepShardConfig(BaseModel):
    """Codec framing, replay mixing, and shard split settings for Ticket 07."""

    first_unit_id: int = Field(default=261008, ge=0)
    last_unit_id: int = Field(default=277391, ge=0)
    num_quantizers: int = Field(default=8, ge=1, le=32)
    codebook_size: int = Field(default=2048, ge=64)
    frame_rate_hz: float = Field(default=12.5, gt=0.0)
    audio_start_token_id: int = Field(default=277393, ge=0)
    audio_end_token_id: int = Field(default=277394, ge=0)
    val_ratio: float = Field(default=0.05, gt=0.0, lt=0.5)
    max_audio_tokens: int = Field(default=2048, ge=64)
    min_audio_frames: int = Field(default=4, ge=1)
    replay_ratios: dict[str, float] = Field(
        default_factory=lambda: {"male_hi_studio": 0.15, "male_hinglish_conv": 0.25}
    )
    base_replay_speakers: list[str] = Field(
        default_factory=lambda: ["Ira", "Aisha", "Siya", "Zoya"]
    )


class DataPipelineConfig(BaseModel):
    """Top-level configuration loaded from configs/data.yaml."""

    target_sample_rate: int = Field(default=24000, ge=8000, le=48000)
    seed: int = 42
    qc: AudioQCConfig = Field(default_factory=AudioQCConfig)
    adapter_selection: AdapterSelectionConfig = Field(default_factory=AdapterSelectionConfig)
    vaani_replay_transcript_limit: int = Field(default=2000, ge=1)
    vaani_holdout_transcript_limit: int = Field(default=200, ge=1)
    prep: PrepShardConfig = Field(default_factory=PrepShardConfig)


class AudioSample(BaseModel):
    """Canonical audio + transcript record emitted by all dataset loaders."""

    sample_id: str = Field(..., min_length=1)
    source: Literal["rasa", "vaani", "replay", "synthetic"]
    speaker_id: str | None = None
    gender: str = ""
    language: str = "Hindi"
    style: str = ""
    transcript: str = ""
    duration_sec: float = Field(default=0.0, ge=0.0)
    sample_rate: int = Field(default=24000, ge=1)
    audio_ref: str = ""
    state: str = ""
    district: str = ""


class QCMetrics(BaseModel):
    """Signal-level and text-level measurements computed by the Audio QC Gate."""

    duration_sec: float
    rms_dbfs: float
    clipping_ratio: float
    snr_db: float
    text_len: int


class QCDecision(BaseModel):
    """Per-sample pass/reject decision with explicit failure reasons."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    metrics: QCMetrics


class QCReport(BaseModel):
    """Aggregated pass/reject accounting for transparent audio filtering."""

    source: str
    total_seen: int = 0
    total_passed: int = 0
    total_rejected: int = 0
    passed_hours: float = 0.0
    rejection_counts: dict[str, int] = Field(default_factory=dict)


class AdapterDatasetSelection(BaseModel):
    """Selected sample manifest summary and fallback audit trail for a target LoRA adapter."""

    adapter_name: str
    speaker_tag: str
    strategy: Literal["rasa_studio", "vaani_single_speaker", "rasa_conversational_fallback"]
    selected_speaker_id: str
    sample_count: int
    total_hours: float
    median_snr_db: float
    fallback_reason: str | None = None


class TranscriptPromptRecord(BaseModel):
    """Cleaned Vaani transcript reserved for either Hinglish self-replay or holdout eval."""

    prompt_id: str
    transcript: str
    language: str = "Hindi"
    state: str = ""
    district: str = ""
    split_role: Literal["replay", "holdout"]


class IngestManifestSummary(BaseModel):
    """Top-level report saved after running Ticket 06 ingestion + QC gating."""

    is_dry_run: bool = False
    qc_reports: list[QCReport] = Field(default_factory=list)
    selections: list[AdapterDatasetSelection] = Field(default_factory=list)
    vaani_replay_transcripts_count: int = 0
    vaani_holdout_transcripts_count: int = 0
    output_files: dict[str, str] = Field(default_factory=dict)


class TokenizedTrainingRecord(BaseModel):
    """Single pre-tokenized training/validation example ready for Ticket 08 PEFT training.

    Keeping `prompt_ids` and `audio_token_ids` separate guarantees exact loss masking
    (`labels = [-100] * len(prompt_ids) + audio_token_ids`) with zero off-by-one risk.
    """

    sample_id: str
    adapter_name: str
    split: Literal["train", "val_target", "val_replay"]
    is_replay: bool
    speaker_tag: str
    transcript: str
    duration_sec: float = Field(..., ge=0.0)
    prompt_ids: list[int] = Field(..., min_length=1)
    audio_token_ids: list[int] = Field(..., min_length=1)


class AdapterShardStats(BaseModel):
    """Per-adapter counts and token budgets written into prep_manifest.json."""

    adapter_name: str
    speaker_tag: str
    strategy: str
    train_target_count: int
    train_replay_count: int
    val_target_count: int
    val_replay_count: int
    achieved_replay_ratio: float
    total_train_audio_tokens: int


class ShardPrepSummary(BaseModel):
    """Top-level manifest emitted by Ticket 07 pre-tokenization."""

    is_dry_run: bool = False
    base_model_id: str
    first_unit_id: int
    last_unit_id: int
    audio_end_token_id: int
    num_quantizers: int
    adapter_stats: list[AdapterShardStats] = Field(default_factory=list)
    vaani_holdout_count: int = 0
    hf_hub_repo_id: str | None = None
    output_files: dict[str, str] = Field(default_factory=dict)


def load_data_config(path: str | Path = "configs/data.yaml") -> DataPipelineConfig:
    """Load and validate configs/data.yaml."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Data config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    return DataPipelineConfig.model_validate(raw)
