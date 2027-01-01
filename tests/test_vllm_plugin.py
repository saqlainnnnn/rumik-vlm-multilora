"""CPU unit tests for Ticket 05: RumikOSSForCausalLM SupportsLoRA vLLM plugin."""

from __future__ import annotations

import importlib.metadata
from typing import Any

import pytest

from src.serving.vllm_plugin import (
    RUMIK_ARCH_NAME,
    RUMIK_PLUGIN_TARGET,
    STOP_OVERRIDE_LOGIT,
    apply_audio_mask_and_stop_python,
    extract_audio_vocab_spec,
    register,
    resolve_tied_lm_head,
    route_checkpoint_weights,
)


class _FakeModelRegistry:
    def __init__(self, initial: list[str] | None = None) -> None:
        self.registered: dict[str, str] = {name: "builtin" for name in (initial or [])}

    def get_supported_archs(self) -> list[str]:
        return list(self.registered.keys())

    def register_model(self, arch: str, target: str) -> None:
        self.registered[arch] = target


def test_register_plugin_is_idempotent() -> None:
    fake_registry = _FakeModelRegistry(initial=["Cohere2ForCausalLM"])
    register(registry=fake_registry)
    assert fake_registry.registered[RUMIK_ARCH_NAME] == RUMIK_PLUGIN_TARGET

    # Calling register() again must not overwrite or error.
    register(registry=fake_registry)
    assert fake_registry.registered[RUMIK_ARCH_NAME] == RUMIK_PLUGIN_TARGET


def test_extract_audio_vocab_spec_derives_last_unit_id_and_env_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = {
        "first_unit_id": 261008,
        "codebook_size": 2048,
        "num_quantizers": 8,
        "audio_end_token_id": 277394,
    }
    monkeypatch.setenv("RUMIK_STOP_THRESHOLD", "0.65")
    spec = extract_audio_vocab_spec(cfg)
    assert spec.first_unit_id == 261008
    assert spec.last_unit_id == 277391
    assert spec.audio_end_token_id == 277394
    assert spec.stop_threshold == pytest.approx(0.65)


def test_extract_audio_vocab_spec_requires_first_and_end_ids() -> None:
    with pytest.raises(ValueError, match="first_unit_id"):
        extract_audio_vocab_spec({"audio_end_token_id": 277394})
    with pytest.raises(ValueError, match="audio_end_token_id"):
        extract_audio_vocab_spec({"first_unit_id": 261008})


def test_route_checkpoint_weights_splits_stop_predictor_from_backbone() -> None:
    incoming: list[tuple[str, Any]] = [
        ("model.embed_tokens.weight", "t_embed"),
        ("model.layers.0.self_attn.q_proj.weight", "t_q"),
        ("stop_predictor.0.weight", "t_sp0_w"),
        ("stop_predictor.0.bias", "t_sp0_b"),
        ("stop_predictor.3.weight", "t_sp3_w"),
    ]
    stop_sink: dict[str, Any] = {}
    backbone = list(route_checkpoint_weights(incoming, stop_sink))

    assert backbone == [
        ("model.embed_tokens.weight", "t_embed"),
        ("model.layers.0.self_attn.q_proj.weight", "t_q"),
    ]
    assert stop_sink == {
        "0.weight": "t_sp0_w",
        "0.bias": "t_sp0_b",
        "3.weight": "t_sp3_w",
    }


def test_apply_audio_mask_and_stop_masks_non_audio_and_overrides_stopped_rows() -> None:
    spec = extract_audio_vocab_spec(
        {
            "first_unit_id": 4,
            "last_unit_id": 6,
            "audio_end_token_id": 8,
        },
        stop_threshold=0.5,
    )
    # 2-row batch, padded vocab size 10 (indices 0..9; valid audio=4,5,6 and end=8; 9 is padding)
    logits = [
        [10.0, 9.0, 8.0, 7.0, 1.5, 2.5, 3.5, 99.0, 0.5, 50.0],  # row 0: keep generating
        [10.0, 9.0, 8.0, 7.0, 1.5, 2.5, 3.5, 99.0, 0.5, 50.0],  # row 1: stop fires
    ]
    out = apply_audio_mask_and_stop_python(logits, stop_probs=[0.12, 0.87], spec=spec, neg_inf=-1e9)

    # Row 0: text (0..3), gap (7), and padded vocab (9) masked; audio (4..6) and end (8) preserved.
    assert out[0][0:4] == [-1e9, -1e9, -1e9, -1e9]
    assert out[0][4:7] == [1.5, 2.5, 3.5]
    assert out[0][7] == -1e9
    assert out[0][8] == 0.5
    assert out[0][9] == -1e9

    # Row 1: stop_predictor > 0.5 forces audio_end_token_id (8) to win cleanly.
    assert out[1][8] == STOP_OVERRIDE_LOGIT
    assert all(out[1][i] == -1e9 for i in range(10) if i != 8)


def test_vllm_general_plugins_entrypoint_is_registered() -> None:
    eps = {
        ep.name: ep.value
        for ep in importlib.metadata.entry_points(group="vllm.general_plugins")
    }
    assert eps.get("rumik_oss_vllm_plugin") == "src.serving.vllm_plugin:register"


def test_resolve_tied_lm_head_unwraps_lora_embedding_even_with_weight_property() -> None:
    class _BaseEmbed:
        weight = "base_w"
        quant_method = "unquantized"

    class _LoraWrappedEmbed:
        base_layer = _BaseEmbed()

        @property
        def weight(self) -> str:
            return self.base_layer.weight

    base = _BaseEmbed()
    wrapped = _LoraWrappedEmbed()
    assert resolve_tied_lm_head(base) is base
    assert resolve_tied_lm_head(wrapped) is wrapped.base_layer
