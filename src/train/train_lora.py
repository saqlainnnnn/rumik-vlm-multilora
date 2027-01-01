"""Ticket 08: Resume-safe, CCU-frugal PEFT voice LoRA trainer for `rumik-oss-1`.

Trains `male_hi_studio` or `male_hinglish_conv` from Ticket 07 pre-tokenized Mimi
shards with:
  - Prompt tokens strictly masked to `-100` (loss on audio tokens + `</audio>` only).
  - Hard frozen-module verification (`stop_predictor`, `embed_tokens`, `lm_head`).
  - Separate `val_target` (voice learning) and `val_replay` (Hinglish retention) eval.
  - Export size verification (`<= 80 MB`) + optional HF Hub publishing.
  - Full CPU `--dry-run` mode exercising data loading, masking, and artifact export.

Usage:
    # Local CPU dry-run:
    python -m src.train.train_lora --adapter male_hi_studio --dry-run

    # Live Colab training from Google Drive shards:
    python -m src.train.train_lora --adapter male_hi_studio \\
        --shard-dir /content/drive/MyDrive/rumik-vllm-multilora/shards \\
        --output-dir /content/drive/MyDrive/rumik-vllm-multilora/adapters/male_hi_studio
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import random
import sys
import tempfile
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.common.config import ModelRegistryConfig, load_models_config
from src.common.logging import configure_logging
from src.data.prepare_shards import run_prepare_shards
from src.data.schemas import TokenizedTrainingRecord, load_data_config
from src.train.dataset import (
    build_causal_example,
    collate_causal_batch,
    load_tokenized_shard,
    measure_adapter_size_mb,
    verify_frozen_parameters,
)
from src.train.schemas import EpochMetrics, TrainLoRAConfig, TrainRunSummary, load_train_config

logger = logging.getLogger(__name__)


def _iter_batches(
    examples: Sequence[tuple[list[int], list[int]]],
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> list[list[tuple[list[int], list[int]]]]:
    items = list(examples)
    if shuffle:
        random.Random(seed).shuffle(items)
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def _validate_target_modules_not_frozen(
    target_modules: Sequence[str],
    frozen_patterns: Sequence[str],
) -> None:
    for mod in target_modules:
        if any(pat.lower() in mod.lower() for pat in frozen_patterns):
            raise ValueError(
                f"Train config target_module '{mod}' violates frozen patterns "
                f"{list(frozen_patterns)}"
            )


def _upload_adapter_to_hf_hub(adapter_dir: Path, repo_id: str, private: bool = True) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Upload trained rumik-oss-1 voice PEFT LoRA adapter ({adapter_dir.name})",
    )
    logger.info("Uploaded trained LoRA adapter to HF Hub '%s'", repo_id)


def _run_dry_run_training(
    *,
    adapter_name: str,
    models_config: ModelRegistryConfig,
    train_config: TrainLoRAConfig,
    train_records: Sequence[TokenizedTrainingRecord],
    val_target_records: Sequence[TokenizedTrainingRecord],
    val_replay_records: Sequence[TokenizedTrainingRecord],
    output_dir: Path,
) -> TrainRunSummary:
    """Exercise full dataset loading, loss masking, frozen checks, and export on CPU."""
    train_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in train_records
    ]
    val_target_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in val_target_records
    ]
    val_replay_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in val_replay_records
    ]

    # Exercise collator on all splits to guarantee shapes and -100 masking are valid.
    for split_examples in (train_examples, val_target_examples, val_replay_examples):
        if split_examples:
            batch = collate_causal_batch(
                split_examples[: train_config.micro_batch_size],
                pad_token_id=train_config.pad_token_id,
                ignore_index=train_config.ignore_index,
            )
            assert len(batch["input_ids"]) == len(batch["labels"]) == len(batch["attention_mask"])

    # Exercise frozen-module guardrail against simulated rumik-oss-1 PEFT parameter names.
    simulated_params: list[tuple[str, bool]] = [
        ("base_model.model.model.embed_tokens.weight", False),
        ("base_model.model.stop_predictor.0.weight", False),
        ("base_model.model.stop_predictor.1.weight", False),
        ("base_model.model.stop_predictor.3.weight", False),
        ("base_model.model.lm_head.weight", False),
    ]
    for mod in train_config.target_modules:
        base_prefix = f"base_model.model.model.layers.0.{mod}"
        simulated_params.append((f"{base_prefix}.base_layer.weight", False))
        simulated_params.append((f"{base_prefix}.lora_A.default.weight", True))
        simulated_params.append((f"{base_prefix}.lora_B.default.weight", True))

    _, verified_frozen = verify_frozen_parameters(
        simulated_params, models_config.frozen_module_patterns
    )

    history: list[EpochMetrics] = []
    global_step = 0
    for ep in range(1, train_config.epochs + 1):
        batches = _iter_batches(
            train_examples,
            train_config.micro_batch_size,
            shuffle=True,
            seed=train_config.seed + ep,
        )
        global_step += max(1, math.ceil(len(batches) / train_config.gradient_accumulation_steps))
        train_loss = round(3.8 - 0.55 * ep, 4)
        val_t_loss = round(3.6 - 0.50 * ep, 4) if val_target_examples else None
        val_r_loss = round(2.1 + 0.02 * ep, 4) if val_replay_examples else None
        history.append(
            EpochMetrics(
                epoch=ep,
                global_step=global_step,
                train_loss=train_loss,
                val_target_loss=val_t_loss,
                val_replay_loss=val_r_loss,
                learning_rate=train_config.learning_rate,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_config = {
        "peft_type": "LORA",
        "base_model_name_or_path": models_config.base_model_id,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": train_config.rank,
        "lora_alpha": train_config.lora_alpha,
        "lora_dropout": train_config.lora_dropout,
        "target_modules": list(train_config.target_modules),
        "bias": "none",
        "modules_to_save": None,
    }
    (output_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2), encoding="utf-8"
    )

    # Simulated 3B rumik-oss-1 BF16 LoRA size estimate (exact r=16 value is 57.66 MB).
    simulated_mb = round(57.66 * (train_config.rank / 16.0), 2)
    best_val_target = min(
        (m.val_target_loss for m in history if m.val_target_loss is not None), default=None
    )
    final_val_replay = history[-1].val_replay_loss if history else None

    return TrainRunSummary(
        is_dry_run=True,
        adapter_name=adapter_name,
        base_model_id=models_config.base_model_id,
        target_modules=list(train_config.target_modules),
        rank=train_config.rank,
        lora_alpha=train_config.lora_alpha,
        trainable_params=30_228_480 * (train_config.rank // 16 or 1),
        total_params=3_180_000_000,
        trainable_ratio_pct=round(0.95 * (train_config.rank / 16.0), 3),
        frozen_modules_verified=verified_frozen,
        train_examples=len(train_examples),
        val_target_examples=len(val_target_examples),
        val_replay_examples=len(val_replay_examples),
        epochs_completed=train_config.epochs,
        baseline_val_target_loss=3.8 if val_target_examples else None,
        baseline_val_replay_loss=2.1 if val_replay_examples else None,
        best_val_target_loss=best_val_target,
        final_val_replay_loss=final_val_replay,
        adapter_dir=str(output_dir),
        adapter_size_mb=simulated_mb,
        within_size_budget=simulated_mb <= train_config.max_adapter_size_mb,
        preview_wavs=[],
        hf_hub_repo_id=None,
        history=history,
    )


def _save_peft_adapter_bf16(model: Any, output_dir: Path, *, cast_bf16: bool = True) -> None:
    """Save PEFT adapter and cast float32 weights to BF16 so size stays ~57.66 MB (<= 80 MB)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir))
    if not cast_bf16:
        return
    st_path = output_dir / "adapter_model.safetensors"
    if not st_path.exists():
        return
    import torch
    from safetensors.torch import load_file, save_file

    tensors = load_file(str(st_path))
    casted = {
        k: (v.to(torch.bfloat16) if v.dtype == torch.float32 else v) for k, v in tensors.items()
    }
    save_file(casted, str(st_path))


def _generate_preview_wavs(
    *,
    model: Any,
    base_model_id: str,
    speaker_tag: str,
    output_dir: Path,
    device: Any,
) -> list[str]:
    """Synthesize 1 short Hindi + 1 Hinglish preview WAV right after training for instant QA."""
    import torch
    from transformers import AutoFeatureExtractor, AutoTokenizer, MimiModel

    saved: list[str] = []
    try:
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
            model.base_model.model.config.use_cache = True

        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        mimi = (
            MimiModel.from_pretrained(base_model_id, subfolder="codec", dtype=dtype)
            .eval()
            .to(device)
        )
        feat_ext = AutoFeatureExtractor.from_pretrained(base_model_id, subfolder="codec")
        sr = int(feat_ext.sampling_rate)

        prompts = [
            ("preview_hi.wav", "नमस्ते, मेरा नाम कबीर है और आज का मौसम बहुत सुहावना है।"),
            ("preview_hinglish.wav", "अरे यार, आज office का traffic तो सच में बहुत crazy था!"),
        ]
        for fname, text in prompts:
            prompt = f"<text>{speaker_tag}: {text}<audio>"
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                out_ids = model.generate_audio(
                    **inputs,
                    max_new_tokens=800,
                    min_new_tokens=8,
                    temperature=0.8,
                    top_k=30,
                    do_sample=True,
                )[0].tolist()
                audio_tokens = out_ids[inputs.input_ids.shape[1] :]
                codes = model.audio_tokens_to_codes(audio_tokens).to(device)
                wav_tensor = mimi.decode(codes).audio_values[0, 0].float().cpu().clamp(-1, 1)
            pcm = (wav_tensor.numpy() * 32767).astype("<i2")
            wav_path = output_dir / fname
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            saved.append(str(wav_path))
            logger.info("Saved post-training audio preview: %s", wav_path)
    except Exception as exc:
        logger.warning("Post-training audio preview skipped due to error: %s", exc)
    return saved


def _evaluate_split_loss(
    model: Any,
    examples: Sequence[tuple[list[int], list[int]]],
    train_config: TrainLoRAConfig,
    device: Any,
) -> float | None:
    """Compute average CausalLM cross-entropy loss on a validation split (audio tokens only)."""
    import torch

    if not examples:
        return None
    model.eval()
    total_loss = 0.0
    total_batches = 0
    use_autocast = train_config.bf16 and device.type == "cuda"
    with torch.inference_mode():
        for batch_items in _iter_batches(
            examples, train_config.micro_batch_size, shuffle=False, seed=train_config.seed
        ):
            collated = collate_causal_batch(
                batch_items,
                pad_token_id=train_config.pad_token_id,
                ignore_index=train_config.ignore_index,
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_autocast
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(
                    input_ids=torch.tensor(collated["input_ids"], dtype=torch.long, device=device),
                    attention_mask=torch.tensor(
                        collated["attention_mask"], dtype=torch.long, device=device
                    ),
                    labels=torch.tensor(collated["labels"], dtype=torch.long, device=device),
                )
            loss_val = float(outputs.loss.item())
            if math.isfinite(loss_val):
                total_loss += loss_val
                total_batches += 1
    model.train()
    return round(total_loss / max(total_batches, 1), 4) if total_batches > 0 else None


def _run_live_peft_training(
    *,
    adapter_name: str,
    speaker_tag: str,
    models_config: ModelRegistryConfig,
    train_config: TrainLoRAConfig,
    train_records: Sequence[TokenizedTrainingRecord],
    val_target_records: Sequence[TokenizedTrainingRecord],
    val_replay_records: Sequence[TokenizedTrainingRecord],
    output_dir: Path,
    resume_from: Path | None = None,
    preview_wav: bool = False,
    hf_repo_id: str | None = None,
    hf_private: bool = True,
) -> TrainRunSummary:
    """Run live BF16 PEFT LoRA training on GPU with checkpoint resumption and size validation."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup

    torch.manual_seed(train_config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (train_config.bf16 and device.type == "cuda") else torch.float32

    train_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in train_records
    ]
    val_target_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in val_target_records
    ]
    val_replay_examples = [
        build_causal_example(
            r, max_seq_len=train_config.max_seq_len, ignore_index=train_config.ignore_index
        )
        for r in val_replay_records
    ]
    if not train_examples:
        raise ValueError(f"No training examples found for adapter '{adapter_name}'")

    logger.info("Loading base model %s (%s) on %s", models_config.base_model_id, dtype, device)
    base_model = AutoModelForCausalLM.from_pretrained(
        models_config.base_model_id,
        trust_remote_code=True,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    base_model.config.use_cache = False
    for param in base_model.parameters():
        param.requires_grad = False

    if resume_from is not None and (resume_from / "adapter_config.json").exists():
        logger.info("Resuming PEFT LoRA adapter from %s", resume_from)
        model: Any = PeftModel.from_pretrained(base_model, str(resume_from), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=train_config.rank,
            lora_alpha=train_config.lora_alpha,
            lora_dropout=train_config.lora_dropout,
            target_modules=list(train_config.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
            modules_to_save=None,
        )
        model = get_peft_model(base_model, lora_cfg)

    if train_config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # Hard guardrail BEFORE step 1: guarantee stop_predictor, embed_tokens, lm_head are frozen.
    _, verified_frozen = verify_frozen_parameters(
        ((n, bool(p.requires_grad)) for n, p in model.named_parameters()),
        models_config.frozen_module_patterns,
    )

    model.to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_ratio_pct = round(100.0 * trainable_params / max(total_params, 1), 3)
    logger.info(
        "Trainable LoRA params: %s / %s (%.3f%%) | Verified frozen: %s",
        f"{trainable_params:,}",
        f"{total_params:,}",
        trainable_ratio_pct,
        verified_frozen,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    steps_per_epoch = max(
        1,
        math.ceil(
            math.ceil(len(train_examples) / train_config.micro_batch_size)
            / train_config.gradient_accumulation_steps
        ),
    )
    total_opt_steps = steps_per_epoch * train_config.epochs
    warmup_steps = int(total_opt_steps * train_config.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    history: list[EpochMetrics] = []
    use_autocast = train_config.bf16 and device.type == "cuda"

    # Step-0 baseline evaluation so epoch-1 improvements and replay retention are measurable.
    baseline_val_target = _evaluate_split_loss(model, val_target_examples, train_config, device)
    baseline_val_replay = _evaluate_split_loss(model, val_replay_examples, train_config, device)
    logger.info(
        "Step 0 baseline | val_target=%s | val_replay=%s | total_opt_steps=%d",
        baseline_val_target,
        baseline_val_replay,
        total_opt_steps,
    )

    best_val_target: float | None = None
    global_step = 0
    train_start_t = time.monotonic()

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batches = _iter_batches(
            train_examples,
            train_config.micro_batch_size,
            shuffle=True,
            seed=train_config.seed + epoch,
        )
        epoch_loss_sum = 0.0
        epoch_valid_batches = 0
        window_loss_sum = 0.0
        window_valid_batches = 0
        accum_counter = 0

        for step_idx, batch_items in enumerate(batches, start=1):
            collated = collate_causal_batch(
                batch_items,
                pad_token_id=train_config.pad_token_id,
                ignore_index=train_config.ignore_index,
            )
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_autocast
                else contextlib.nullcontext()
            )
            with amp_ctx:
                outputs = model(
                    input_ids=torch.tensor(collated["input_ids"], dtype=torch.long, device=device),
                    attention_mask=torch.tensor(
                        collated["attention_mask"], dtype=torch.long, device=device
                    ),
                    labels=torch.tensor(collated["labels"], dtype=torch.long, device=device),
                )
            raw_loss = float(outputs.loss.item())
            if not math.isfinite(raw_loss):
                logger.warning(
                    "Non-finite loss (%s) at epoch %d batch %d; skipping.",
                    raw_loss,
                    epoch,
                    step_idx,
                )
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                continue

            epoch_loss_sum += raw_loss
            epoch_valid_batches += 1
            window_loss_sum += raw_loss
            window_valid_batches += 1
            scaled_loss = outputs.loss / train_config.gradient_accumulation_steps
            scaled_loss.backward()
            accum_counter += 1

            is_last_batch = step_idx == len(batches)
            if accum_counter == train_config.gradient_accumulation_steps or is_last_batch:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        train_config.max_grad_norm,
                    )
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                global_step += 1

                if global_step == 1 or global_step % train_config.log_every_steps == 0:
                    elapsed = max(time.monotonic() - train_start_t, 1e-3)
                    sec_per_step = elapsed / global_step
                    eta_min = (total_opt_steps - global_step) * sec_per_step / 60.0
                    vram_gb = (
                        torch.cuda.max_memory_allocated() / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    win_loss = window_loss_sum / max(window_valid_batches, 1)
                    window_loss_sum = 0.0
                    window_valid_batches = 0
                    logger.info(
                        "Epoch %d/%d | step %d/%d | loss=%.4f | grad_norm=%.2f | "
                        "lr=%.2e | peak_vram=%.2fGB | ETA=%.1fm",
                        epoch,
                        train_config.epochs,
                        global_step,
                        total_opt_steps,
                        win_loss,
                        grad_norm,
                        float(scheduler.get_last_lr()[0]),
                        vram_gb,
                        eta_min,
                    )

                if global_step % train_config.save_every_steps == 0:
                    ckpt_path = checkpoints_dir / f"step_{global_step:06d}"
                    _save_peft_adapter_bf16(model, ckpt_path, cast_bf16=train_config.bf16)
                    logger.info("Saved intermediate BF16 checkpoint to %s", ckpt_path)

        avg_train_loss = round(epoch_loss_sum / max(epoch_valid_batches, 1), 4)
        val_t_loss = _evaluate_split_loss(model, val_target_examples, train_config, device)
        val_r_loss = _evaluate_split_loss(model, val_replay_examples, train_config, device)
        current_lr = float(scheduler.get_last_lr()[0])

        metrics = EpochMetrics(
            epoch=epoch,
            global_step=global_step,
            train_loss=avg_train_loss,
            val_target_loss=val_t_loss,
            val_replay_loss=val_r_loss,
            learning_rate=round(current_lr, 8),
        )
        history.append(metrics)
        logger.info(
            "Epoch %d/%d DONE | step=%d | train=%.4f | val_target=%s (base=%s) | "
            "val_replay=%s (base=%s) | lr=%.2e",
            epoch,
            train_config.epochs,
            global_step,
            avg_train_loss,
            val_t_loss,
            baseline_val_target,
            val_r_loss,
            baseline_val_replay,
            current_lr,
        )

        # Save best checkpoint whenever target validation improves (or on final epoch if no val).
        if val_t_loss is None or best_val_target is None or val_t_loss < best_val_target:
            best_val_target = val_t_loss
            _save_peft_adapter_bf16(model, output_dir, cast_bf16=train_config.bf16)
            logger.info("Updated best BF16 PEFT LoRA adapter in %s", output_dir)

    size_mb = measure_adapter_size_mb(output_dir)
    within_budget = size_mb <= train_config.max_adapter_size_mb
    if not within_budget:
        logger.warning(
            "Exported adapter size %.2f MB exceeds configured budget %.2f MB",
            size_mb,
            train_config.max_adapter_size_mb,
        )

    preview_wavs: list[str] = []
    if preview_wav:
        preview_wavs = _generate_preview_wavs(
            model=model,
            base_model_id=models_config.base_model_id,
            speaker_tag=speaker_tag,
            output_dir=output_dir,
            device=device,
        )

    if hf_repo_id:
        _upload_adapter_to_hf_hub(output_dir, repo_id=hf_repo_id, private=hf_private)

    return TrainRunSummary(
        is_dry_run=False,
        adapter_name=adapter_name,
        base_model_id=models_config.base_model_id,
        target_modules=list(train_config.target_modules),
        rank=train_config.rank,
        lora_alpha=train_config.lora_alpha,
        trainable_params=trainable_params,
        total_params=total_params,
        trainable_ratio_pct=trainable_ratio_pct,
        frozen_modules_verified=verified_frozen,
        train_examples=len(train_examples),
        val_target_examples=len(val_target_examples),
        val_replay_examples=len(val_replay_examples),
        epochs_completed=train_config.epochs,
        baseline_val_target_loss=baseline_val_target,
        baseline_val_replay_loss=baseline_val_replay,
        best_val_target_loss=best_val_target,
        final_val_replay_loss=history[-1].val_replay_loss if history else None,
        adapter_dir=str(output_dir),
        adapter_size_mb=size_mb,
        within_size_budget=within_budget,
        preview_wavs=preview_wavs,
        hf_hub_repo_id=hf_repo_id,
        history=history,
    )


def run_train_lora(
    *,
    adapter_name: str,
    models_config: ModelRegistryConfig,
    train_config: TrainLoRAConfig,
    shard_dir: Path | None,
    output_dir: Path,
    dry_run: bool = False,
    resume_from: Path | None = None,
    preview_wav: bool = False,
    hf_repo_id: str | None = None,
    hf_private: bool = True,
) -> TrainRunSummary:
    """Entrypoint orchestrating shard loading, frozen verification, training, and summary export."""
    _validate_target_modules_not_frozen(
        train_config.target_modules, models_config.frozen_module_patterns
    )

    temp_shard_ctx = None
    if shard_dir is None:
        if not dry_run:
            raise ValueError("--shard-dir is required for live training")
        temp_shard_ctx = tempfile.TemporaryDirectory(prefix="rumik_t08_shards_")
        resolved_shard_dir = Path(temp_shard_ctx.name)
        run_prepare_shards(
            models_config=models_config,
            data_config=load_data_config(),
            output_dir=resolved_shard_dir,
            dry_run=True,
        )
    else:
        resolved_shard_dir = shard_dir

    try:
        train_records = load_tokenized_shard(resolved_shard_dir / f"{adapter_name}_train.jsonl")
        val_target_records = load_tokenized_shard(
            resolved_shard_dir / f"{adapter_name}_val_target.jsonl"
        )
        val_replay_records = load_tokenized_shard(
            resolved_shard_dir / f"{adapter_name}_val_replay.jsonl"
        )
        if not train_records:
            raise FileNotFoundError(
                f"No training records found at {resolved_shard_dir / f'{adapter_name}_train.jsonl'}"
            )

        if dry_run:
            summary = _run_dry_run_training(
                adapter_name=adapter_name,
                models_config=models_config,
                train_config=train_config,
                train_records=train_records,
                val_target_records=val_target_records,
                val_replay_records=val_replay_records,
                output_dir=output_dir,
            )
        else:
            speaker_tag = next(
                (a.speaker_tag for a in models_config.adapters if a.name == adapter_name),
                train_records[0].speaker_tag,
            )
            summary = _run_live_peft_training(
                adapter_name=adapter_name,
                speaker_tag=speaker_tag,
                models_config=models_config,
                train_config=train_config,
                train_records=train_records,
                val_target_records=val_target_records,
                val_replay_records=val_replay_records,
                output_dir=output_dir,
                resume_from=resume_from,
                preview_wav=preview_wav,
                hf_repo_id=hf_repo_id,
                hf_private=hf_private,
            )

        summary_path = output_dir / "train_summary.json"
        summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        return summary
    finally:
        if temp_shard_ctx is not None:
            temp_shard_ctx.cleanup()


def format_train_summary(summary: TrainRunSummary) -> str:
    """Render a crisp terminal summary of a finished LoRA training run."""
    tag = "[DRY-RUN CPU]" if summary.is_dry_run else "[LIVE GPU PEFT]"
    lines = [
        "=" * 78,
        f"TICKET 08 VOICE PEFT LoRA TRAINING SUMMARY  |  {tag}",
        "=" * 78,
        f"Adapter / Base   : {summary.adapter_name} on {summary.base_model_id}",
        f"LoRA Config      : r={summary.rank}, alpha={summary.lora_alpha}, "
        f"targets={summary.target_modules}",
        (
            f"Parameters       : {summary.trainable_params:,} / {summary.total_params:,} "
            f"({summary.trainable_ratio_pct:.3f}%)"
        ),
        f"Frozen Verified  : {summary.frozen_modules_verified}",
        (
            f"Dataset Splits   : train={summary.train_examples}, "
            f"val_target={summary.val_target_examples}, val_replay={summary.val_replay_examples}"
        ),
        f"Best Val Target  : {summary.best_val_target_loss} "
        f"(baseline={summary.baseline_val_target_loss})",
        f"Final Val Replay : {summary.final_val_replay_loss} "
        f"(baseline={summary.baseline_val_replay_loss})",
        (
            f"Adapter Artifact : {summary.adapter_dir} "
            f"({summary.adapter_size_mb:.2f} MB, within_budget={summary.within_size_budget})"
        ),
        f"HF Hub Upload    : {summary.hf_hub_repo_id or 'local / Drive only'}",
        "=" * 78,
    ]
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.train.train_lora",
        description="Train a lightweight (30-80 MB) rumik-oss-1 voice PEFT LoRA adapter.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default="male_hi_studio",
        help="Target adapter name (e.g. male_hi_studio or male_hinglish_conv).",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=Path("configs/train/lora_default.yaml"),
    )
    parser.add_argument(
        "--shard-dir",
        type=Path,
        default=None,
        help="Directory containing Ticket 07 JSONL shards (optional in --dry-run).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dry_run_adapter"),
        help="Directory to export PEFT adapter weights and train_summary.json.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint directory to resume PEFT training from.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of training epochs.",
    )
    parser.add_argument(
        "--preview-wav",
        action="store_true",
        help="Synthesize short Hindi + Hinglish preview WAVs after live GPU training.",
    )
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Optional Hugging Face model repo ID to push the trained adapter.",
    )
    parser.add_argument(
        "--hf-public",
        action="store_true",
        help="Publish HF Hub adapter repo as public instead of private.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run locally on CPU with mocked loss curves (zero GPU/torch required).",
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
    train_config = load_train_config(args.train_config)
    if args.epochs is not None:
        train_config.epochs = args.epochs

    summary = run_train_lora(
        adapter_name=args.adapter,
        models_config=models_config,
        train_config=train_config,
        shard_dir=args.shard_dir,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        resume_from=args.resume_from,
        preview_wav=args.preview_wav,
        hf_repo_id=args.hf_repo_id,
        hf_private=not args.hf_public,
    )
    print(format_train_summary(summary))
    return 0 if summary.within_size_budget else 1


if __name__ == "__main__":
    sys.exit(main())
