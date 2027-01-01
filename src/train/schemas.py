"""Typed configuration and run-summary schemas for Ticket 08 PEFT voice LoRA training."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

from src.common.config import VALID_LORA_RANKS


class TrainLoRAConfig(BaseModel):
    """Hyperparameters and safety guardrails for voice PEFT LoRA training."""

    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        min_length=1,
    )
    rank: int = Field(default=16)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    max_adapter_size_mb: float = Field(default=80.0, gt=0.0, le=256.0)

    pad_token_id: int = Field(default=0, ge=0)
    ignore_index: int = Field(default=-100)
    max_seq_len: int = Field(default=2048, ge=64, le=8192)

    learning_rate: float = Field(default=1e-4, gt=0.0, lt=0.1)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, lt=0.5)
    epochs: int = Field(default=3, ge=1, le=50)
    micro_batch_size: int = Field(default=1, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=16, ge=1, le=128)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    gradient_checkpointing: bool = True
    bf16: bool = True
    log_every_steps: int = Field(default=25, ge=1)
    save_every_steps: int = Field(default=200, ge=1)
    seed: int = 42

    @field_validator("rank")
    @classmethod
    def _validate_rank(cls, value: int) -> int:
        if value not in VALID_LORA_RANKS:
            raise ValueError(f"rank must be one of {VALID_LORA_RANKS}, got {value}")
        return value


class EpochMetrics(BaseModel):
    """Per-epoch training loss plus separate target-voice vs. Hinglish-replay validation losses."""

    epoch: int
    global_step: int
    train_loss: float
    val_target_loss: float | None = None
    val_replay_loss: float | None = None
    learning_rate: float


class TrainRunSummary(BaseModel):
    """Reproducible summary artifact saved alongside exported LoRA adapter weights."""

    is_dry_run: bool = False
    adapter_name: str
    base_model_id: str
    target_modules: list[str]
    rank: int
    lora_alpha: int
    trainable_params: int
    total_params: int
    trainable_ratio_pct: float
    frozen_modules_verified: list[str]
    train_examples: int
    val_target_examples: int
    val_replay_examples: int
    epochs_completed: int
    baseline_val_target_loss: float | None = None
    baseline_val_replay_loss: float | None = None
    best_val_target_loss: float | None = None
    final_val_replay_loss: float | None = None
    adapter_dir: str
    adapter_size_mb: float
    within_size_budget: bool
    preview_wavs: list[str] = Field(default_factory=list)
    hf_hub_repo_id: str | None = None
    history: list[EpochMetrics] = Field(default_factory=list)


def load_train_config(path: str | Path = "configs/train/lora_default.yaml") -> TrainLoRAConfig:
    """Load and validate a YAML LoRA training configuration."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Train config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(raw).__name__}")
    return TrainLoRAConfig.model_validate(raw)
