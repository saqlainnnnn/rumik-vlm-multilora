"""CPU unit tests for typed configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.common.config import (
    HardwareProfileConfig,
    load_hw_profile,
    load_models_config,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_models_config_default() -> None:
    cfg = load_models_config(REPO_ROOT / "configs" / "models.yaml")
    assert cfg.base_model_id == "rumik-ai/rumik-oss-1"
    assert cfg.silver_model_id == "Sanyam0605/rumik-oss-1-male"
    assert cfg.mimi_codec_id == "kyutai/mimi"
    assert "rasa" in cfg.datasets
    assert "vaani" in cfg.datasets
    assert [a.name for a in cfg.adapters] == ["male_hi_studio", "male_hinglish_conv"]
    assert "stop_predictor" in cfg.frozen_module_patterns
    assert "embed_tokens" in cfg.frozen_module_patterns
    assert "lm_head" in cfg.frozen_module_patterns


@pytest.mark.parametrize(
    "profile_name",
    ["l4_24gb.yaml", "rtx4090_24gb.yaml", "a100_40gb.yaml", "a100_80gb.yaml"],
)
def test_load_all_hardware_profiles(profile_name: str) -> None:
    profile = load_hw_profile(REPO_ROOT / "configs" / "hw" / profile_name)
    assert profile.vram_gb >= 24
    assert 0.1 <= profile.gpu_memory_utilization <= 0.95
    assert profile.hourly_rate_usd > 0.0
    assert profile.max_loras >= 1


def test_hardware_profile_rejects_invalid_rank_and_memory() -> None:
    with pytest.raises(ValidationError):
        HardwareProfileConfig(
            name="bad_gpu",
            gpu_model="Bad GPU",
            vram_gb=24,
            gpu_memory_utilization=0.99,
            mimi_reserved_mb=512,
            max_model_len=4096,
            max_num_seqs=16,
            max_loras=4,
            max_lora_rank=12,
            max_cpu_loras=4,
            hourly_rate_usd=0.5,
        )


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_models_config(tmp_path / "does_not_exist.yaml")
