"""Ticket 05 (Phase 0b): Minimal SupportsLoRA out-of-tree vLLM plugin for rumik-oss-1.

Registers `RumikOSSForCausalLM` via `vllm.general_plugins` without patching vLLM core.
Subclasses vLLM's `CohereForCausalLM` (which already implements `SupportsLoRA` and
`packed_modules_mapping` for Cohere2) and adds:
  1. `stop_predictor` weight loading and per-row batched termination override.
  2. Audio-vocabulary logit masking restricted to `[first_unit_id..last_unit_id]`
     plus `audio_end_token_id` (`</audio>`).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

RUMIK_ARCH_NAME = "RumikOSSForCausalLM"
RUMIK_PLUGIN_TARGET = "src.serving.vllm_plugin:RumikOSSForCausalLM"
DEFAULT_STOP_THRESHOLD = 0.5
STOP_OVERRIDE_LOGIT = 100.0


class AudioVocabSpec(BaseModel):
    """Arithmetic audio-vocabulary boundaries and stop threshold read from hf_config."""

    first_unit_id: int = Field(..., ge=0)
    last_unit_id: int = Field(..., ge=0)
    audio_end_token_id: int = Field(..., ge=0)
    stop_threshold: float = Field(default=DEFAULT_STOP_THRESHOLD, ge=0.0, le=1.0)


def _get_config_field(hf_config: Any, key: str, default: Any = None) -> Any:
    if isinstance(hf_config, dict):
        return hf_config.get(key, default)
    return getattr(hf_config, key, default)


def extract_audio_vocab_spec(
    hf_config: Any,
    stop_threshold: float | None = None,
) -> AudioVocabSpec:
    """Extract verified audio token boundaries from RumikOSSConfig (never hardcoded)."""
    first_unit_id = _get_config_field(hf_config, "first_unit_id")
    last_unit_id = _get_config_field(hf_config, "last_unit_id")
    audio_end_token_id = _get_config_field(hf_config, "audio_end_token_id")

    if first_unit_id is None:
        raise ValueError("hf_config is missing required 'first_unit_id'")
    if audio_end_token_id is None:
        raise ValueError("hf_config is missing required 'audio_end_token_id'")

    first_id = int(first_unit_id)
    if last_unit_id is None:
        codebook_size = int(_get_config_field(hf_config, "codebook_size", 2048))
        num_quantizers = int(_get_config_field(hf_config, "num_quantizers", 8))
        last_id = first_id + codebook_size * num_quantizers - 1
    else:
        last_id = int(last_unit_id)

    if last_id < first_id:
        raise ValueError(
            f"Invalid audio vocab range: last_unit_id ({last_id}) < first ({first_id})"
        )

    resolved_threshold = stop_threshold
    if resolved_threshold is None:
        env_val = os.environ.get("RUMIK_STOP_THRESHOLD")
        resolved_threshold = float(env_val) if env_val is not None else DEFAULT_STOP_THRESHOLD

    return AudioVocabSpec(
        first_unit_id=first_id,
        last_unit_id=last_id,
        audio_end_token_id=int(audio_end_token_id),
        stop_threshold=resolved_threshold,
    )


def route_checkpoint_weights(
    weights: Iterable[tuple[str, Any]],
    stop_weight_sink: dict[str, Any],
) -> Iterator[tuple[str, Any]]:
    """Stream weights: capture `stop_predictor.*` into sink and yield backbone weights lazily."""
    for name, tensor in weights:
        if name.startswith("stop_predictor."):
            sub_name = name[len("stop_predictor.") :]
            stop_weight_sink[sub_name] = tensor
        else:
            yield name, tensor


def apply_audio_mask_and_stop_python(
    logits_rows: list[list[float]],
    stop_probs: list[float],
    spec: AudioVocabSpec,
    neg_inf: float = -1e9,
) -> list[list[float]]:
    """Pure-Python reference implementation of audio logit masking + stop_predictor override.

    Used for CPU-only unit testing without requiring torch/vllm installed locally.
    """
    if len(logits_rows) != len(stop_probs):
        raise ValueError("Batch length mismatch between logits_rows and stop_probs")

    masked_rows: list[list[float]] = []
    for row, stop_prob in zip(logits_rows, stop_probs, strict=True):
        vocab_len = len(row)
        if stop_prob > spec.stop_threshold:
            out_row = [neg_inf] * vocab_len
            if spec.audio_end_token_id < vocab_len:
                out_row[spec.audio_end_token_id] = STOP_OVERRIDE_LOGIT
            masked_rows.append(out_row)
            continue

        out_row = [
            val
            if (spec.first_unit_id <= idx <= spec.last_unit_id or idx == spec.audio_end_token_id)
            else neg_inf
            for idx, val in enumerate(row)
        ]
        masked_rows.append(out_row)
    return masked_rows


def resolve_tied_lm_head(embed_tokens: Any) -> Any:
    """Unwrap VocabParallelEmbeddingWithLoRA -> base_layer for vLLM LogitsProcessor.

    Works around a vLLM 0.23.0 bug in CohereForCausalLM.compute_logits where
    hasattr(embed_tokens, "weight") is True on VocabParallelEmbeddingWithLoRA,
    causing LogitsProcessor to fail looking up quant_method on the wrapper.
    """
    return getattr(embed_tokens, "base_layer", embed_tokens)


def register(registry: Any | None = None) -> None:
    """vLLM `vllm.general_plugins` entrypoint registering RumikOSSForCausalLM."""
    if registry is None:
        from vllm.model_executor.models.registry import ModelRegistry

        registry = ModelRegistry

    supported = set(registry.get_supported_archs())
    if RUMIK_ARCH_NAME not in supported:
        registry.register_model(RUMIK_ARCH_NAME, RUMIK_PLUGIN_TARGET)
        logger.info(
            "Registered %s -> %s in vLLM ModelRegistry", RUMIK_ARCH_NAME, RUMIK_PLUGIN_TARGET
        )


# Define the real vLLM model subclass only when torch + vllm are present (GPU runtime).
try:
    import torch
    from torch import nn
    from vllm.config import VllmConfig
    from vllm.model_executor.models.commandr import CohereForCausalLM

    _VLLM_RUNTIME_AVAILABLE = True
except ImportError:
    _VLLM_RUNTIME_AVAILABLE = False

if _VLLM_RUNTIME_AVAILABLE:

    class RumikOSSForCausalLM(CohereForCausalLM):  # type: ignore[misc]
        """vLLM-native RumikOSSForCausalLM inheriting SupportsLoRA from CohereForCausalLM."""

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__(vllm_config=vllm_config, prefix=prefix)
            hf_config = vllm_config.model_config.hf_config
            self.audio_vocab_spec = extract_audio_vocab_spec(hf_config)

            hidden = int(hf_config.hidden_size)
            self.stop_predictor = nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, max(64, hidden // 4)),
                nn.GELU(),
                nn.Linear(max(64, hidden // 4), 1),
            )
            self._allowed_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        def _get_allowed_vocab_mask(self, vocab_size: int, device: torch.device) -> torch.Tensor:
            """Lazily build boolean mask for valid Mimi codec IDs + audio_end_token_id."""
            key = (vocab_size, device)
            cached = self._allowed_mask_cache.get(key)
            if cached is not None:
                return cached

            mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
            spec = self.audio_vocab_spec
            start = min(spec.first_unit_id, vocab_size)
            end_exclusive = min(spec.last_unit_id + 1, vocab_size)
            if start < end_exclusive:
                mask[start:end_exclusive] = True
            if spec.audio_end_token_id < vocab_size:
                mask[spec.audio_end_token_id] = True

            self._allowed_mask_cache[key] = mask
            return mask

        def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
            """Mask logits to audio vocabulary and apply batched stop_predictor override."""
            lm_head = resolve_tied_lm_head(self.model.embed_tokens)
            logits: torch.Tensor | None = self.logits_processor(lm_head, hidden_states)
            if logits is None:
                return None

            neg_inf = torch.finfo(logits.dtype).min
            allowed_mask = self._get_allowed_vocab_mask(logits.shape[-1], logits.device)
            logits = logits.masked_fill(~allowed_mask, neg_inf)

            stop_dtype = self.stop_predictor[0].weight.dtype
            stop_hidden = hidden_states.to(dtype=stop_dtype)
            stop_probs = torch.sigmoid(self.stop_predictor(stop_hidden).squeeze(-1).float())
            should_stop = stop_probs > self.audio_vocab_spec.stop_threshold

            # Vectorized override avoids CPU-GPU synchronization and stays CUDA-graph safe.
            stop_row = torch.full_like(logits, neg_inf)
            end_id = self.audio_vocab_spec.audio_end_token_id
            if end_id < logits.shape[-1]:
                stop_row[:, end_id] = STOP_OVERRIDE_LOGIT
            return torch.where(should_stop.unsqueeze(-1), stop_row, logits)

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            """Load `stop_predictor.*` weights locally and delegate backbone weights to Cohere."""
            stop_params = dict(self.stop_predictor.named_parameters())
            loaded_stop: set[str] = set()

            def _stream_backbone() -> Iterator[tuple[str, torch.Tensor]]:
                for name, tensor in weights:
                    if name.startswith("stop_predictor."):
                        sub_name = name[len("stop_predictor.") :]
                        if sub_name in stop_params:
                            param = stop_params[sub_name]
                            with torch.no_grad():
                                param.data.copy_(tensor.to(device=param.device, dtype=param.dtype))
                            loaded_stop.add(name)
                    else:
                        yield name, tensor

            loaded_backbone: set[str] = super().load_weights(_stream_backbone())
            return loaded_backbone | loaded_stop
