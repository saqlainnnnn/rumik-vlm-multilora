"""Ticket 07: End-to-end streaming Mimi pre-tokenization & Hinglish self-replay shard builder.

Streams Rasa + Vaani through Ticket 06's Audio QC Gate, encodes target audio with
`rumik-oss-1/codec` Mimi on the fly (never storing multi-GB raw WAVs), generates
15-25% base Hinglish self-replay audio tokens via vLLM, and writes compact (~5-10 MB)
train / val_target / val_replay JSONL shards to Google Drive (or optional HF Hub).

Usage:
    # Local CPU dry-run:
    python -m src.data.prepare_shards --dry-run --output-dir /tmp/rumik_shards

    # Live Colab run writing straight to Google Drive:
    python -m src.data.prepare_shards \\
        --output-dir /content/drive/MyDrive/rumik-vllm-multilora/shards
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TypeVar

from src.common.config import ModelRegistryConfig, load_models_config
from src.common.logging import configure_logging
from src.data.ingest import (
    generate_synthetic_dry_run_streams,
    normalize_rasa_row,
    normalize_vaani_row,
    select_adapter_datasets,
    split_vaani_transcripts,
    stream_hf_dataset_rows,
)
from src.data.qc import QCAggregator, evaluate_sample_qc
from src.data.replay import (
    BaseReplayGeneratorProtocol,
    MockBaseReplayGenerator,
    ReplaySynthesisItem,
    VllmBaseReplayGenerator,
    compute_replay_sample_count,
)
from src.data.schemas import (
    AdapterShardStats,
    AudioSample,
    DataPipelineConfig,
    QCDecision,
    ShardPrepSummary,
    TokenizedTrainingRecord,
    load_data_config,
)
from src.data.tokenize_mimi import (
    LiveMimiEncoder,
    LivePromptTokenizer,
    MimiEncoderProtocol,
    MockMimiEncoder,
    MockPromptTokenizer,
    PromptTokenizerProtocol,
    codes_to_audio_tokens,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _write_jsonl(path: Path, records: Sequence[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")  # type: ignore[attr-defined]


def _split_train_val(items: Sequence[T], val_ratio: float, seed: int) -> tuple[list[T], list[T]]:
    """Deterministically split items into (train, val), keeping >=1 val item when len >= 2."""
    buf = list(items)
    random.Random(seed).shuffle(buf)
    if len(buf) < 2:
        return buf, []
    val_count = max(1, round(len(buf) * val_ratio))
    val_count = min(val_count, len(buf) - 1)
    return buf[val_count:], buf[:val_count]


def _save_rasa_cache(
    cache_path: Path,
    rasa_passed: Sequence[tuple[AudioSample, QCDecision]],
    encoded_audio_by_id: dict[str, list[int]],
) -> None:
    """Persist encoded Rasa samples so reruns skip HF streaming + Mimi encoding."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as handle:
        for sample, decision in rasa_passed:
            row = {
                "sample": sample.model_dump(),
                "decision": decision.model_dump(),
                "audio_token_ids": encoded_audio_by_id[sample.sample_id],
            }
            handle.write(json.dumps(row) + "\n")
    logger.info("Cached %d Mimi-encoded Rasa clips to %s", len(rasa_passed), cache_path)


def _load_rasa_cache(
    cache_path: Path,
) -> tuple[list[tuple[AudioSample, QCDecision]], dict[str, list[int]]]:
    """Load previously Mimi-encoded Rasa samples from disk/Drive cache."""
    rasa_passed: list[tuple[AudioSample, QCDecision]] = []
    encoded: dict[str, list[int]] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            sample = AudioSample.model_validate(row["sample"])
            decision = QCDecision.model_validate(row["decision"])
            rasa_passed.append((sample, decision))
            encoded[sample.sample_id] = [int(t) for t in row["audio_token_ids"]]
    logger.info("Loaded %d cached Mimi-encoded Rasa clips from %s", len(rasa_passed), cache_path)
    return rasa_passed, encoded


def _release_gpu_memory() -> None:
    """Free GPU memory before handing off from Mimi encoder to vLLM replay engine."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def upload_shards_to_hf_hub(output_dir: Path, repo_id: str, private: bool = True) -> None:
    """Optionally push compact pre-tokenized JSONL shards and manifest to Hugging Face Hub."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(output_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Ticket 07 pre-tokenized Mimi training shards",
    )
    logger.info("Uploaded pre-tokenized shards to HF Hub dataset '%s'", repo_id)


def run_prepare_shards(
    *,
    models_config: ModelRegistryConfig,
    data_config: DataPipelineConfig,
    output_dir: Path,
    dry_run: bool = False,
    hf_repo_id: str | None = None,
    hf_private: bool = True,
    mimi_encoder: MimiEncoderProtocol | None = None,
    prompt_tokenizer: PromptTokenizerProtocol | None = None,
    replay_generator: BaseReplayGeneratorProtocol | None = None,
) -> ShardPrepSummary:
    """Run streaming ingestion -> QC -> Mimi encode -> base Hinglish self-replay -> shard export."""
    prep_cfg = data_config.prep
    encoder: MimiEncoderProtocol = (
        mimi_encoder
        if mimi_encoder is not None
        else (
            MockMimiEncoder(prep_cfg)
            if dry_run
            else LiveMimiEncoder(
                models_config.base_model_id,
                prep_cfg,
                target_sample_rate=data_config.target_sample_rate,
            )
        )
    )
    tokenizer: PromptTokenizerProtocol = (
        prompt_tokenizer
        if prompt_tokenizer is not None
        else (
            MockPromptTokenizer(prep_cfg)
            if dry_run
            else LivePromptTokenizer(models_config.base_model_id)
        )
    )

    # 1. Stream Rasa + Vaani through Ticket 06 Audio QC, Mimi-encoding target clips on the fly.
    rasa_cache_path = output_dir / ".rasa_encoded_cache.jsonl"
    rasa_qc = QCAggregator("rasa")
    vaani_qc = QCAggregator("vaani")
    rasa_passed: list[tuple[AudioSample, QCDecision]] = []
    vaani_passed: list[tuple[AudioSample, QCDecision]] = []
    vaani_all_samples: list[AudioSample] = []
    encoded_audio_by_id: dict[str, list[int]] = {}

    if dry_run:
        rasa_iter: Iterable[tuple[AudioSample, list[float]]]
        vaani_iter: Iterable[tuple[AudioSample, list[float]]]
        rasa_iter, vaani_iter = generate_synthetic_dry_run_streams(seed=data_config.seed)
    else:
        rasa_cfg = models_config.datasets["rasa"]
        vaani_cfg = models_config.datasets["vaani"]
        rasa_iter = (
            normalize_rasa_row(r, idx) for idx, r in enumerate(stream_hf_dataset_rows(rasa_cfg))
        )
        # Skip decoding Vaani audio when streaming transcripts (no speaker_id in HF Vaani).
        vaani_iter = (
            normalize_vaani_row(r, idx)
            for idx, r in enumerate(stream_hf_dataset_rows(vaani_cfg, decode_audio=False))
        )

    if not dry_run and rasa_cache_path.exists():
        rasa_passed, encoded_audio_by_id = _load_rasa_cache(rasa_cache_path)
    else:
        target_gender = data_config.adapter_selection.target_gender.lower()
        rasa_cap_sec = data_config.adapter_selection.max_hours_per_adapter * 3600.0 * 2.0
        rasa_kept_sec = 0.0

        for sample, waveform in rasa_iter:
            if sample.gender and sample.gender.lower() != target_gender:
                continue
            decision = evaluate_sample_qc(sample, waveform, data_config.qc)
            rasa_qc.record(decision)
            if decision.passed:
                codes = encoder.encode_waveform(waveform, sample.sample_rate)
                audio_ids = codes_to_audio_tokens(
                    codes,
                    first_unit_id=prep_cfg.first_unit_id,
                    num_quantizers=prep_cfg.num_quantizers,
                    codebook_size=prep_cfg.codebook_size,
                    audio_end_token_id=prep_cfg.audio_end_token_id,
                    append_end_token=True,
                )
                encoded_audio_by_id[sample.sample_id] = audio_ids
                rasa_passed.append((sample, decision))
                rasa_kept_sec += decision.metrics.duration_sec
                if len(rasa_passed) % 250 == 0:
                    logger.info(
                        "Rasa progress: %d clips encoded (%.2fh / %.2fh target pool)",
                        len(rasa_passed),
                        rasa_kept_sec / 3600.0,
                        rasa_cap_sec / 3600.0,
                    )
                if not dry_run and rasa_kept_sec >= rasa_cap_sec:
                    break
        if not dry_run and rasa_passed:
            _save_rasa_cache(rasa_cache_path, rasa_passed, encoded_audio_by_id)

    vaani_transcript_cap = (
        data_config.vaani_replay_transcript_limit + data_config.vaani_holdout_transcript_limit
    )
    for sample, waveform in vaani_iter:
        vaani_all_samples.append(sample)
        if len(waveform) > 0:
            decision = evaluate_sample_qc(sample, waveform, data_config.qc)
            vaani_qc.record(decision)
            if decision.passed and sample.speaker_id:
                codes = encoder.encode_waveform(waveform, sample.sample_rate)
                encoded_audio_by_id[sample.sample_id] = codes_to_audio_tokens(
                    codes,
                    first_unit_id=prep_cfg.first_unit_id,
                    num_quantizers=prep_cfg.num_quantizers,
                    codebook_size=prep_cfg.codebook_size,
                    audio_end_token_id=prep_cfg.audio_end_token_id,
                    append_end_token=True,
                )
                vaani_passed.append((sample, decision))
        if not dry_run and len(vaani_all_samples) >= vaani_transcript_cap * 2:
            break

    # Release Mimi GPU VRAM cleanly before vLLM spins up for self-replay synthesis.
    if mimi_encoder is None and not dry_run:
        del encoder
        _release_gpu_memory()

    # 2. Select Adapter 1 & Adapter 2 target manifests + strictly disjoint Vaani replay/holdout.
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

    # 3. Synthesize Hinglish self-replay pool ONCE (shared cleanly across adapters).
    needed_replay = 0
    for sel in selections:
        ratio = prep_cfg.replay_ratios.get(sel.adapter_name, 0.15)
        needed_replay = max(needed_replay, compute_replay_sample_count(sel.sample_count, ratio))

    prompts_to_synthesize = replay_prompts[: min(needed_replay, len(replay_prompts))]
    generator: BaseReplayGeneratorProtocol = (
        replay_generator
        if replay_generator is not None
        else (
            MockBaseReplayGenerator(prep_cfg)
            if dry_run
            else VllmBaseReplayGenerator(
                base_model_id=models_config.base_model_id,
                prep_cfg=prep_cfg,
            )
        )
    )
    replay_pool: list[ReplaySynthesisItem] = generator.synthesize_batch(prompts_to_synthesize)

    # 4. Assemble train / val_target / val_replay shards for each adapter.
    output_dir.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, str] = {}
    adapter_stats: list[AdapterShardStats] = []

    for idx, sel in enumerate(selections):
        target_samples = adapter_manifests[sel.adapter_name]
        target_train_samples, target_val_samples = _split_train_val(
            target_samples, prep_cfg.val_ratio, seed=data_config.seed + idx
        )

        ratio = prep_cfg.replay_ratios.get(sel.adapter_name, 0.15)
        desired_replay = compute_replay_sample_count(len(target_samples), ratio)
        adapter_replay_items = replay_pool[: min(desired_replay, len(replay_pool))]
        replay_train_items, replay_val_items = _split_train_val(
            adapter_replay_items, prep_cfg.val_ratio, seed=data_config.seed + 100 + idx
        )

        train_records: list[TokenizedTrainingRecord] = []
        for s in target_train_samples:
            audio_ids = encoded_audio_by_id[s.sample_id]
            train_records.append(
                TokenizedTrainingRecord(
                    sample_id=s.sample_id,
                    adapter_name=sel.adapter_name,
                    split="train",
                    is_replay=False,
                    speaker_tag=sel.speaker_tag,
                    transcript=s.transcript,
                    duration_sec=s.duration_sec,
                    prompt_ids=tokenizer.encode_prompt(sel.speaker_tag, s.transcript),
                    audio_token_ids=audio_ids,
                )
            )
        for rep in replay_train_items:
            train_records.append(
                TokenizedTrainingRecord(
                    sample_id=rep.prompt_id,
                    adapter_name=sel.adapter_name,
                    split="train",
                    is_replay=True,
                    speaker_tag=rep.speaker_tag,
                    transcript=rep.transcript,
                    duration_sec=rep.duration_sec,
                    prompt_ids=tokenizer.encode_prompt(rep.speaker_tag, rep.transcript),
                    audio_token_ids=rep.audio_token_ids,
                )
            )
        random.Random(data_config.seed + 200 + idx).shuffle(train_records)

        val_target_records = [
            TokenizedTrainingRecord(
                sample_id=s.sample_id,
                adapter_name=sel.adapter_name,
                split="val_target",
                is_replay=False,
                speaker_tag=sel.speaker_tag,
                transcript=s.transcript,
                duration_sec=s.duration_sec,
                prompt_ids=tokenizer.encode_prompt(sel.speaker_tag, s.transcript),
                audio_token_ids=encoded_audio_by_id[s.sample_id],
            )
            for s in target_val_samples
        ]
        val_replay_records = [
            TokenizedTrainingRecord(
                sample_id=rep.prompt_id,
                adapter_name=sel.adapter_name,
                split="val_replay",
                is_replay=True,
                speaker_tag=rep.speaker_tag,
                transcript=rep.transcript,
                duration_sec=rep.duration_sec,
                prompt_ids=tokenizer.encode_prompt(rep.speaker_tag, rep.transcript),
                audio_token_ids=rep.audio_token_ids,
            )
            for rep in replay_val_items
        ]

        train_path = output_dir / f"{sel.adapter_name}_train.jsonl"
        val_target_path = output_dir / f"{sel.adapter_name}_val_target.jsonl"
        val_replay_path = output_dir / f"{sel.adapter_name}_val_replay.jsonl"
        _write_jsonl(train_path, train_records)
        _write_jsonl(val_target_path, val_target_records)
        _write_jsonl(val_replay_path, val_replay_records)

        output_files[f"{sel.adapter_name}:train"] = str(train_path)
        output_files[f"{sel.adapter_name}:val_target"] = str(val_target_path)
        output_files[f"{sel.adapter_name}:val_replay"] = str(val_replay_path)

        total_train = len(target_train_samples) + len(replay_train_items)
        achieved_ratio = len(replay_train_items) / total_train if total_train > 0 else 0.0
        total_audio_tokens = sum(len(r.audio_token_ids) for r in train_records)
        adapter_stats.append(
            AdapterShardStats(
                adapter_name=sel.adapter_name,
                speaker_tag=sel.speaker_tag,
                strategy=sel.strategy,
                train_target_count=len(target_train_samples),
                train_replay_count=len(replay_train_items),
                val_target_count=len(val_target_records),
                val_replay_count=len(val_replay_records),
                achieved_replay_ratio=round(achieved_ratio, 4),
                total_train_audio_tokens=total_audio_tokens,
            )
        )

    holdout_path = output_dir / "vaani_holdout_prompts.jsonl"
    _write_jsonl(holdout_path, holdout_prompts)
    output_files["vaani_holdout_prompts"] = str(holdout_path)

    summary = ShardPrepSummary(
        is_dry_run=dry_run,
        base_model_id=models_config.base_model_id,
        first_unit_id=prep_cfg.first_unit_id,
        last_unit_id=prep_cfg.last_unit_id,
        audio_end_token_id=prep_cfg.audio_end_token_id,
        num_quantizers=prep_cfg.num_quantizers,
        adapter_stats=adapter_stats,
        vaani_holdout_count=len(holdout_prompts),
        hf_hub_repo_id=hf_repo_id if (hf_repo_id and not dry_run) else None,
        output_files=output_files,
    )
    manifest_path = output_dir / "prep_manifest.json"
    manifest_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    output_files["prep_manifest"] = str(manifest_path)

    if hf_repo_id and not dry_run:
        upload_shards_to_hf_hub(output_dir, repo_id=hf_repo_id, private=hf_private)

    return summary


def format_prep_summary(summary: ShardPrepSummary) -> str:
    """Render a crisp terminal summary of prepared training/validation shards."""
    tag = "[DRY-RUN SYNTHETIC]" if summary.is_dry_run else "[LIVE GPU PREP]"
    lines = [
        "=" * 78,
        f"TICKET 07 MIMI PRE-TOKENIZATION & SELF-REPLAY SUMMARY  |  {tag}",
        "=" * 78,
        f"Base Model      : {summary.base_model_id}",
        (
            f"Audio Framing   : [{summary.first_unit_id}..{summary.last_unit_id}] "
            f"({summary.num_quantizers} quantizers), end={summary.audio_end_token_id}"
        ),
        "-" * 78,
    ]
    for st in summary.adapter_stats:
        lines.append(
            f"Adapter [{st.adapter_name}] (tag={st.speaker_tag}, {st.strategy}): "
            f"train={st.train_target_count} target + {st.train_replay_count} replay "
            f"({st.achieved_replay_ratio:.1%}), val_target={st.val_target_count}, "
            f"val_replay={st.val_replay_count}, train_audio_tokens={st.total_train_audio_tokens:,}"
        )
    lines.extend(
        [
            "-" * 78,
            f"Vaani Holdout   : {summary.vaani_holdout_count} prompts (strictly separated)",
            f"HF Hub Sync     : {summary.hf_hub_repo_id or 'local / Drive only'}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.prepare_shards",
        description="Stream Rasa+Vaani, generate Hinglish self-replay, and save Mimi shards.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=Path("configs/data.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dry_run_shards"),
        help="Output folder for JSONL shards (e.g. Google Drive path on Colab).",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=None,
        help="Optional override for max_hours_per_adapter.",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo ID to upload finished shards.",
    )
    parser.add_argument(
        "--hf-public",
        action="store_true",
        help="Create HF Hub shard repo as public instead of private.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run locally on CPU with mock Mimi encoder, mock tokenizer, and mock vLLM replay.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)

    models_config = load_models_config(args.models_config)
    data_config = load_data_config(args.data_config)
    if args.max_hours is not None:
        data_config.adapter_selection.max_hours_per_adapter = args.max_hours

    summary = run_prepare_shards(
        models_config=models_config,
        data_config=data_config,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        hf_repo_id=args.hf_repo_id,
        hf_private=not args.hf_public,
    )
    print(format_prep_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
