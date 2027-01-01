"""CPU unit tests for Ticket 02: Hugging Face checkpoint inspector CLI."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from src.bench.inspect_checkpoint import (
    detect_audio_token_range,
    estimate_lora_size_mb,
    extract_special_tokens,
    main,
    parse_checkpoint_metadata,
    partition_checkpoint_modules,
    read_safetensors_keys_from_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_partition_checkpoint_modules_separates_targets_frozen_and_other() -> None:
    weight_names = [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.input_layernorm.weight",
        "model.norm.weight",
        "stop_predictor.0.weight",
        "stop_predictor.1.weight",
        "stop_predictor.3.weight",
        "lm_head.weight",
    ]
    frozen = ["stop_predictor", "embed_tokens", "lm_head"]
    candidates, excluded, other = partition_checkpoint_modules(weight_names, frozen)

    assert candidates == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert excluded == ["embed_tokens", "lm_head", "stop_predictor"]
    assert other == ["model.layers.*.input_layernorm", "model.norm"]


def test_detect_audio_token_range_supports_code_quantizer_and_bracketed() -> None:
    vocab_cq = {"hello": 0}
    for code in range(32):
        for q in range(8):
            vocab_cq[f"{code}_{q}"] = 261008 + code * 8 + q

    atr = detect_audio_token_range(vocab_cq)
    assert atr is not None
    assert atr.min_token_id == 261008
    assert atr.max_token_id == 261008 + 255
    assert atr.token_count == 256
    assert "0_0" in atr.sample_tokens

    vocab_bracket = {f"<|audio_{i}|>": 5000 + i for i in range(128)}
    atr_bracket = detect_audio_token_range(vocab_bracket)
    assert atr_bracket is not None
    assert atr_bracket.min_token_id == 5000
    assert atr_bracket.token_count == 128

    vocab_angle = {f"<{c}_{q}>": 261008 + c * 8 + q for c in range(16) for q in range(8)}
    atr_angle = detect_audio_token_range(vocab_angle)
    assert atr_angle is not None
    assert atr_angle.min_token_id == 261008
    assert atr_angle.token_count == 128

    assert detect_audio_token_range({"hello": 0, "world": 1}) is None


def test_extract_special_tokens_merges_sources() -> None:
    tok_json = {
        "added_tokens": [
            {"id": 100, "content": "<text>", "special": True},
            {"id": 101, "content": "<audio>", "special": False},
        ]
    }
    tok_cfg = {
        "added_tokens_decoder": {
            "102": {"content": "</audio>", "special": True},
        }
    }
    specials_map = {"bos_token": "<BOS>"}

    result = extract_special_tokens(tok_cfg, tok_json, specials_map)
    assert result["<text>"] == 100
    assert result["<audio>"] == 101
    assert result["</audio>"] == 102
    assert result["role:bos_token"] == "<BOS>"


def test_read_safetensors_keys_from_file_reads_header_only(tmp_path: Path) -> None:
    header = {
        "__metadata__": {"format": "pt"},
        "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4, 4]},
        "stop_predictor.0.weight": {"dtype": "BF16", "shape": [4]},
    }
    header_bytes = json.dumps(header).encode("utf-8")
    fake_file = tmp_path / "model.safetensors"
    fake_file.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 16)

    keys = read_safetensors_keys_from_file(fake_file)
    assert keys == ["model.layers.0.self_attn.q_proj.weight", "stop_predictor.0.weight"]


def test_parse_checkpoint_metadata_rejects_empty_config() -> None:
    with pytest.raises(ValueError, match="Malformed or empty config.json"):
        parse_checkpoint_metadata(
            model_id="bad/model",
            config={},
            weight_names=[],
            frozen_patterns=["stop_predictor"],
        )


def test_estimate_lora_size_mb_3b_class_target_envelope() -> None:
    mb_r16 = estimate_lora_size_mb(
        num_hidden_layers=32,
        hidden_size=3072,
        intermediate_size=8192,
        num_attention_heads=24,
        num_key_value_heads=8,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        rank=16,
    )
    assert 30.0 <= mb_r16 <= 80.0


def test_cli_dry_run_prints_report_and_writes_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "inspection.json"
    exit_code = main(
        [
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--dry-run",
            "--output",
            str(out_file),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "CHECKPOINT INSPECTION REPORT" in stdout
    assert "[DRY-RUN SYNTHETIC FIXTURE]" in stdout
    assert out_file.exists()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["is_dry_run_fixture"] is True
    assert payload["candidate_lora_target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert payload["excluded_frozen_modules"] == ["embed_tokens", "lm_head", "stop_predictor"]
    assert payload["other_modules"] == ["model.layers.*.input_layernorm", "model.norm"]
    assert payload["audio_token_range"]["token_count"] == 128
