"""CPU unit tests for Ticket 08: PEFT voice LoRA dataset masking, frozen guards, and dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.schemas import TokenizedTrainingRecord
from src.train.dataset import (
    build_causal_example,
    collate_causal_batch,
    measure_adapter_size_mb,
    verify_frozen_parameters,
)
from src.train.schemas import load_train_config
from src.train.train_lora import main

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_load_train_config_defaults() -> None:
    cfg = load_train_config(REPO_ROOT / "configs" / "train" / "lora_default.yaml")
    assert cfg.rank == 16
    assert cfg.lora_alpha == 32
    assert cfg.micro_batch_size == 1
    assert cfg.gradient_accumulation_steps == 16
    assert cfg.log_every_steps == 25
    assert cfg.max_adapter_size_mb == 80.0
    assert cfg.pad_token_id == 0
    assert cfg.ignore_index == -100
    assert "stop_predictor" not in cfg.target_modules
    assert "embed_tokens" not in cfg.target_modules


def test_build_causal_example_masks_prompt_and_preserves_audio_labels() -> None:
    rec = TokenizedTrainingRecord(
        sample_id="s1",
        adapter_name="male_hi_studio",
        split="train",
        is_replay=False,
        speaker_tag="kabir",
        transcript="नमस्ते",
        duration_sec=1.0,
        prompt_ids=[277392, 101, 102, 277393],
        audio_token_ids=[261008, 261009, 277394],
    )
    input_ids, labels = build_causal_example(rec, max_seq_len=32, ignore_index=-100)
    assert input_ids == [277392, 101, 102, 277393, 261008, 261009, 277394]
    assert labels == [-100, -100, -100, -100, 261008, 261009, 277394]

    # Truncates audio cleanly if sequence exceeds max_seq_len.
    trunc_inp, trunc_lbl = build_causal_example(rec, max_seq_len=6, ignore_index=-100)
    assert len(trunc_inp) == 6
    assert trunc_lbl == [-100, -100, -100, -100, 261008, 261009]

    # Rejects if prompt alone consumes max_seq_len.
    with pytest.raises(ValueError, match="Prompt length"):
        build_causal_example(rec, max_seq_len=4)


def test_collate_causal_batch_right_pads_inputs_labels_and_masks() -> None:
    batch = collate_causal_batch(
        [
            ([10, 11, 261008], [-100, -100, 261008]),
            ([10, 11, 261008, 261009, 277394], [-100, -100, 261008, 261009, 277394]),
        ],
        pad_token_id=0,
        ignore_index=-100,
    )
    assert batch["input_ids"][0] == [10, 11, 261008, 0, 0]
    assert batch["labels"][0] == [-100, -100, 261008, -100, -100]
    assert batch["attention_mask"][0] == [1, 1, 1, 0, 0]
    assert batch["attention_mask"][1] == [1, 1, 1, 1, 1]


def test_verify_frozen_parameters_blocks_stop_predictor_and_embed_leaks() -> None:
    frozen = ["stop_predictor", "embed_tokens", "lm_head"]
    good = [
        ("base_model.model.model.embed_tokens.weight", False),
        ("base_model.model.stop_predictor.0.weight", False),
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", True),
    ]
    count, seen = verify_frozen_parameters(good, frozen)
    assert count == 1
    assert seen == ["embed_tokens", "stop_predictor"]

    bad_stop = [
        ("base_model.model.stop_predictor.0.weight", True),
        ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", True),
    ]
    with pytest.raises(RuntimeError, match="Frozen-module guardrail violated"):
        verify_frozen_parameters(bad_stop, frozen)

    bad_none_trainable = [("base_model.model.stop_predictor.0.weight", False)]
    with pytest.raises(RuntimeError, match="No trainable LoRA parameters"):
        verify_frozen_parameters(bad_none_trainable, frozen)


def test_measure_adapter_size_mb(tmp_path: Path) -> None:
    weights_file = tmp_path / "adapter_model.safetensors"
    weights_file.write_bytes(b"\x00" * (2 * 1024 * 1024))
    assert measure_adapter_size_mb(tmp_path) == 2.0


def test_train_lora_cli_dry_run_exports_valid_adapter_and_summary(tmp_path: Path) -> None:
    out_dir = tmp_path / "male_hi_studio_adapter"
    exit_code = main(
        [
            "--adapter",
            "male_hi_studio",
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--train-config",
            str(REPO_ROOT / "configs" / "train" / "lora_default.yaml"),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert exit_code == 0

    adapter_cfg = json.loads((out_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert adapter_cfg["peft_type"] == "LORA"
    assert adapter_cfg["r"] == 16
    assert adapter_cfg["modules_to_save"] is None
    assert "stop_predictor" not in adapter_cfg["target_modules"]

    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["is_dry_run"] is True
    assert summary["within_size_budget"] is True
    assert summary["adapter_size_mb"] == pytest.approx(57.66)
    assert summary["epochs_completed"] == 3
    assert "stop_predictor" in summary["frozen_modules_verified"]
    assert "embed_tokens" in summary["frozen_modules_verified"]
    assert len(summary["history"]) == 3
