"""CPU unit tests for Ticket 07: Mimi pre-tokenization, Hinglish self-replay, and shard prep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.prepare_shards import main
from src.data.replay import compute_replay_sample_count
from src.data.schemas import PrepShardConfig
from src.data.tokenize_mimi import (
    audio_tokens_to_codes,
    codes_to_audio_tokens,
    format_rumik_prompt,
    sanitize_generated_audio_tokens,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_codes_and_audio_tokens_exact_round_trip() -> None:
    # 8 quantizers x 5 frames using verified rumik-oss-1 constants (261008..277391, end=277394).
    codes = [[(q * 111 + t * 29) % 2048 for t in range(5)] for q in range(8)]
    tokens = codes_to_audio_tokens(codes)
    assert len(tokens) == 8 * 5 + 1
    assert tokens[-1] == 277394
    assert all(261008 <= tid <= 277391 for tid in tokens[:-1])
    # Verify exact frame-major, quantizer-minor ordering matching rumik-oss-1.
    for idx, tid in enumerate(tokens[:-1]):
        assert (tid - 261008) % 8 == idx % 8

    recovered = audio_tokens_to_codes(tokens)
    assert recovered == codes


def test_audio_tokens_to_codes_resyncs_on_stray_token() -> None:
    frame0 = [261008 + (10 + q) * 8 + q for q in range(8)]
    partial = [261008 + 5 * 8 + 0, 261008 + 5 * 8 + 1]  # incomplete frame
    stray_text = [42]
    frame1 = [261008 + (20 + q) * 8 + q for q in range(8)]
    stream = [*frame0, *partial, *stray_text, *frame1, 277394]

    recovered = audio_tokens_to_codes(stream)
    assert len(recovered) == 8
    assert len(recovered[0]) == 2  # frame0 + frame1 preserved; partial dropped cleanly


def test_sanitize_generated_audio_tokens_enforces_min_frames_and_alignment() -> None:
    cfg = PrepShardConfig(min_audio_frames=4, max_audio_tokens=2048)
    # 5 valid frames + 3 stray trailing tokens without </audio>
    valid_5 = [261008 + (t * 8 + q) for t in range(5) for q in range(8)]
    messy = [*valid_5, 261008, 261009, 261010]
    cleaned = sanitize_generated_audio_tokens(messy, cfg)
    assert cleaned is not None
    assert cleaned[-1] == 277394
    assert (len(cleaned) - 1) == 5 * 8

    # Too short (2 frames < min_audio_frames=4) -> rejected
    too_short = [261008 + (t * 8 + q) for t in range(2) for q in range(8)]
    assert sanitize_generated_audio_tokens(too_short, cfg) is None


def test_format_rumik_prompt_and_replay_ratio_math() -> None:
    assert format_rumik_prompt("Kabir", "  नमस्ते   दोस्त  ") == "<text>Kabir: नमस्ते दोस्त<audio>"
    assert compute_replay_sample_count(85, 0.15) == 15
    assert compute_replay_sample_count(75, 0.25) == 25
    assert compute_replay_sample_count(100, 0.0) == 0
    with pytest.raises(ValueError):
        compute_replay_sample_count(100, 0.95)


def test_prepare_shards_dry_run_produces_aligned_leak_free_shards(tmp_path: Path) -> None:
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

    manifest = json.loads((tmp_path / "prep_manifest.json").read_text(encoding="utf-8"))
    assert manifest["is_dry_run"] is True
    assert manifest["first_unit_id"] == 261008
    assert manifest["audio_end_token_id"] == 277394
    assert len(manifest["adapter_stats"]) == 2

    holdout_lines = (
        (tmp_path / "vaani_holdout_prompts.jsonl").read_text(encoding="utf-8").splitlines()
    )
    holdout_texts = {json.loads(line)["transcript"] for line in holdout_lines}
    assert len(holdout_texts) > 0

    for adapter in ("male_hi_studio", "male_hinglish_conv"):
        train_rows = [
            json.loads(line)
            for line in (tmp_path / f"{adapter}_train.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        val_target_rows = [
            json.loads(line)
            for line in (tmp_path / f"{adapter}_val_target.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        val_replay_rows = [
            json.loads(line)
            for line in (tmp_path / f"{adapter}_val_replay.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(train_rows) > 0
        assert any(r["is_replay"] for r in train_rows)
        assert any(not r["is_replay"] for r in train_rows)

        # Verify zero leakage from holdout prompts and exact 8-quantizer alignment on every row.
        all_rows = train_rows + val_target_rows + val_replay_rows
        for row in all_rows:
            assert row["transcript"] not in holdout_texts
            audio_ids = row["audio_token_ids"]
            assert audio_ids[-1] == 277394
            assert (len(audio_ids) - 1) % 8 == 0
            assert all(261008 <= tid <= 277391 for tid in audio_ids[:-1])

        # Train and validation IDs must be strictly disjoint.
        train_ids = {r["sample_id"] for r in train_rows}
        val_ids = {r["sample_id"] for r in val_target_rows + val_replay_rows}
        assert train_ids.isdisjoint(val_ids)
