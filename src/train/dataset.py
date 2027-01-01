"""Ticket 08: Pure-CPU shard loading, prompt loss masking (-100), collation, and frozen guards."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from src.data.schemas import TokenizedTrainingRecord


def load_tokenized_shard(path: Path) -> list[TokenizedTrainingRecord]:
    """Read a Ticket 07 pre-tokenized JSONL shard into validated records."""
    if not path.exists():
        return []
    records: list[TokenizedTrainingRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(TokenizedTrainingRecord.model_validate_json(stripped))
    return records


def build_causal_example(
    record: TokenizedTrainingRecord,
    *,
    max_seq_len: int = 2048,
    ignore_index: int = -100,
) -> tuple[list[int], list[int]]:
    """Build `(input_ids, labels)` with prompt tokens strictly masked to `ignore_index` (-100)."""
    prompt_len = len(record.prompt_ids)
    if prompt_len >= max_seq_len:
        raise ValueError(
            f"Prompt length ({prompt_len}) >= max_seq_len ({max_seq_len}) for {record.sample_id}"
        )

    max_audio = max_seq_len - prompt_len
    audio_slice = record.audio_token_ids[:max_audio]
    if not audio_slice:
        raise ValueError(f"Empty audio_token_ids for sample {record.sample_id}")

    input_ids = [*record.prompt_ids, *audio_slice]
    labels = [ignore_index] * prompt_len + list(audio_slice)
    return input_ids, labels


def collate_causal_batch(
    examples: Sequence[tuple[list[int], list[int]]],
    *,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> dict[str, list[list[int]]]:
    """Right-pad a batch of `(input_ids, labels)` pairs and emit exact `attention_mask`."""
    if not examples:
        raise ValueError("Cannot collate an empty batch")

    max_len = max(len(inp) for inp, _ in examples)
    batch_inputs: list[list[int]] = []
    batch_labels: list[list[int]] = []
    batch_masks: list[list[int]] = []

    for inp, lbl in examples:
        pad_len = max_len - len(inp)
        batch_inputs.append([*inp, *([pad_token_id] * pad_len)])
        batch_labels.append([*lbl, *([ignore_index] * pad_len)])
        batch_masks.append([1] * len(inp) + [0] * pad_len)

    return {
        "input_ids": batch_inputs,
        "labels": batch_labels,
        "attention_mask": batch_masks,
    }


def verify_frozen_parameters(
    named_requires_grad: Iterable[tuple[str, bool]],
    frozen_patterns: Sequence[str],
) -> tuple[int, list[str]]:
    """Hard guardrail: fail immediately if any frozen module has `requires_grad=True`.

    Returns:
        (trainable_tensor_count, verified_frozen_patterns_seen)
    """
    trainable_count = 0
    seen_frozen: set[str] = set()

    for name, req_grad in named_requires_grad:
        lowered = name.lower()
        matched_frozen = [pat for pat in frozen_patterns if pat.lower() in lowered]
        if matched_frozen:
            if req_grad:
                raise RuntimeError(
                    f"Frozen-module guardrail violated: parameter '{name}' "
                    f"(matched {matched_frozen}) has requires_grad=True."
                )
            seen_frozen.update(matched_frozen)
        if req_grad:
            trainable_count += 1

    if trainable_count == 0:
        raise RuntimeError("No trainable LoRA parameters found (trainable_count == 0).")

    return trainable_count, sorted(seen_frozen)


def measure_adapter_size_mb(adapter_dir: Path) -> float:
    """Measure exported PEFT adapter weights file size in MB."""
    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = adapter_dir / fname
        if candidate.exists():
            return round(candidate.stat().st_size / (1024 * 1024), 2)
    return 0.0
