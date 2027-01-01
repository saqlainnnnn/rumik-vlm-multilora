"""Typed configuration schemas and YAML loaders for rumik-vllm-multilora."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

VALID_LORA_RANKS = (4, 8, 16, 32, 64, 128)


class DatasetSourceConfig(BaseModel):
    """Configuration for a Hugging Face or local audio dataset source."""

    repo_id: str = Field(..., min_length=1)
    config_name: str | None = None
    split: str = Field(default="train", min_length=1)
    language: str = Field(default="Hindi", min_length=1)
    gated: bool = False
    local_path: str | None = None


class AdapterSpecConfig(BaseModel):
    """Specification for a target voice PEFT LoRA adapter."""

    name: str = Field(..., min_length=1, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    speaker_tag: str = Field(..., min_length=1)
    description: str = ""
    rank: int = Field(default=16)
    alpha: int = Field(default=32)
    max_size_mb: int = Field(default=80, ge=1, le=256)

    @field_validator("rank")
    @classmethod
    def _validate_rank(cls, value: int) -> int:
        if value not in VALID_LORA_RANKS:
            raise ValueError(f"rank must be one of {VALID_LORA_RANKS}, got {value}")
        return value


class ModelRegistryConfig(BaseModel):
    """Top-level registry of checkpoints, datasets, adapters, and frozen modules."""

    base_model_id: str = Field(..., min_length=1)
    silver_model_id: str = Field(..., min_length=1)
    mimi_codec_id: str = Field(..., min_length=1)
    artifact_hub_namespace: str = ""
    datasets: dict[str, DatasetSourceConfig] = Field(default_factory=dict)
    adapters: list[AdapterSpecConfig] = Field(default_factory=list)
    frozen_module_patterns: list[str] = Field(
        default_factory=lambda: ["stop_predictor", "embed_tokens", "lm_head"]
    )


class HardwareProfileConfig(BaseModel):
    """GPU hardware profile governing vLLM VRAM, concurrency, and cost modeling."""

    name: str = Field(..., min_length=1)
    gpu_model: str = Field(..., min_length=1)
    vram_gb: int = Field(..., ge=8, le=256)
    dtype: Literal["bfloat16", "float16", "auto"] = "bfloat16"
    gpu_memory_utilization: float = Field(..., ge=0.1, le=0.95)
    mimi_reserved_mb: int = Field(..., ge=128, le=8192)
    max_model_len: int = Field(..., ge=512, le=32768)
    max_num_seqs: int = Field(..., ge=1, le=512)
    max_loras: int = Field(..., ge=1, le=64)
    max_lora_rank: int = Field(..., ge=4, le=128)
    max_cpu_loras: int = Field(..., ge=1, le=256)
    hourly_rate_usd: float = Field(..., gt=0.0)

    @field_validator("max_lora_rank")
    @classmethod
    def _validate_max_lora_rank(cls, value: int) -> int:
        if value not in VALID_LORA_RANKS:
            raise ValueError(f"max_lora_rank must be one of {VALID_LORA_RANKS}, got {value}")
        return value


def _load_yaml_dict(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def load_models_config(path: str | Path = "configs/models.yaml") -> ModelRegistryConfig:
    """Load and validate the model/dataset/adapter registry YAML."""
    return ModelRegistryConfig.model_validate(_load_yaml_dict(Path(path)))


def load_hw_profile(path: str | Path) -> HardwareProfileConfig:
    """Load and validate a GPU hardware profile YAML."""
    return HardwareProfileConfig.model_validate(_load_yaml_dict(Path(path)))
