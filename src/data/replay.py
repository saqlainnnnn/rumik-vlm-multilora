"""Ticket 07: Base `rumik-oss-1` Hinglish self-replay generator (direct audio token IDs).

Uses our verified Phase 0b `RumikOSSForCausalLM` vLLM plugin in live GPU mode so
self-replay synthesis runs batched (~10x faster than 1-by-1 HF generate) and emits
exact Mimi codec token IDs directly without a decode->re-encode round-trip.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from src.data.schemas import PrepShardConfig, TranscriptPromptRecord
from src.data.tokenize_mimi import (
    codes_to_audio_tokens,
    format_rumik_prompt,
    sanitize_generated_audio_tokens,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplaySynthesisItem:
    """Single synthesized self-replay audio token sequence from base `rumik-oss-1`."""

    prompt_id: str
    speaker_tag: str
    transcript: str
    audio_token_ids: list[int]
    duration_sec: float


def compute_replay_sample_count(target_count: int, replay_ratio: float) -> int:
    """Compute replay sample count `R` such that `R / (target_count + R) ~= replay_ratio`."""
    if target_count <= 0 or replay_ratio <= 0.0:
        return 0
    if replay_ratio >= 0.9:
        raise ValueError(f"replay_ratio must be < 0.9, got {replay_ratio}")
    return max(1, round(target_count * replay_ratio / (1.0 - replay_ratio)))


class BaseReplayGeneratorProtocol(Protocol):
    """Interface for synthesizing base-voice Hinglish replay token sequences."""

    def synthesize_batch(
        self,
        prompts: Sequence[TranscriptPromptRecord],
    ) -> list[ReplaySynthesisItem]:
        """Generate aligned audio token IDs for each Vaani transcript prompt."""


class MockBaseReplayGenerator:
    """Deterministic CPU mock replay generator for `--dry-run` and unit testing."""

    def __init__(self, prep_cfg: PrepShardConfig) -> None:
        self._cfg = prep_cfg

    def synthesize_batch(
        self,
        prompts: Sequence[TranscriptPromptRecord],
    ) -> list[ReplaySynthesisItem]:
        speakers = self._cfg.base_replay_speakers or ["Ira"]
        results: list[ReplaySynthesisItem] = []

        for idx, rec in enumerate(prompts):
            speaker = speakers[idx % len(speakers)]
            # Estimate plausible frame count from transcript length (~1.6s to 4.0s).
            num_frames = max(
                self._cfg.min_audio_frames,
                min(50, 12 + len(rec.transcript) // 3),
            )
            seed_val = int.from_bytes(
                hashlib.blake2b(rec.prompt_id.encode(), digest_size=4).digest(),
                "little",
            )
            codes = [
                [(seed_val + t * 17 + q * 53) % self._cfg.codebook_size for t in range(num_frames)]
                for q in range(self._cfg.num_quantizers)
            ]
            audio_ids = codes_to_audio_tokens(
                codes,
                first_unit_id=self._cfg.first_unit_id,
                num_quantizers=self._cfg.num_quantizers,
                codebook_size=self._cfg.codebook_size,
                audio_end_token_id=self._cfg.audio_end_token_id,
                append_end_token=True,
            )
            duration = round(num_frames / self._cfg.frame_rate_hz, 4)
            results.append(
                ReplaySynthesisItem(
                    prompt_id=rec.prompt_id,
                    speaker_tag=speaker,
                    transcript=rec.transcript,
                    audio_token_ids=audio_ids,
                    duration_sec=duration,
                )
            )
        return results


class VllmBaseReplayGenerator:
    """Batched GPU self-replay generator powered by our verified Phase 0b vLLM plugin."""

    def __init__(
        self,
        *,
        base_model_id: str,
        prep_cfg: PrepShardConfig,
        gpu_memory_utilization: float = 0.80,
        max_model_len: int = 2560,
        temperature: float = 0.8,
        top_k: int = 30,
    ) -> None:
        from vllm import LLM, SamplingParams

        self._cfg = prep_cfg
        self._llm = LLM(
            model=base_model_id,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=True,
        )
        self._sampling_params = SamplingParams(
            temperature=temperature,
            top_k=top_k,
            max_tokens=prep_cfg.max_audio_tokens,
            stop_token_ids=[prep_cfg.audio_end_token_id],
        )

    def synthesize_batch(
        self,
        prompts: Sequence[TranscriptPromptRecord],
    ) -> list[ReplaySynthesisItem]:
        if not prompts:
            return []

        speakers = self._cfg.base_replay_speakers or ["Ira"]
        assigned_speakers = [speakers[i % len(speakers)] for i in range(len(prompts))]
        formatted = [
            format_rumik_prompt(spk, rec.transcript)
            for spk, rec in zip(assigned_speakers, prompts, strict=True)
        ]

        outputs = self._llm.generate(formatted, sampling_params=self._sampling_params)
        results: list[ReplaySynthesisItem] = []

        for rec, spk, out in zip(prompts, assigned_speakers, outputs, strict=True):
            if not out.outputs:
                continue
            raw_ids = list(out.outputs[0].token_ids)
            sanitized = sanitize_generated_audio_tokens(raw_ids, self._cfg)
            if sanitized is None:
                logger.warning("Dropped malformed/short replay output for %s", rec.prompt_id)
                continue
            num_frames = (len(sanitized) - 1) // self._cfg.num_quantizers
            duration = round(num_frames / self._cfg.frame_rate_hz, 4)
            results.append(
                ReplaySynthesisItem(
                    prompt_id=rec.prompt_id,
                    speaker_tag=spk,
                    transcript=rec.transcript,
                    audio_token_ids=sanitized,
                    duration_sec=duration,
                )
            )
        return results
