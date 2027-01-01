"""Ticket 03: Phase 0 vLLM Multi-LoRA compatibility probe & PASS/NEEDS_PLUGIN/FAIL gate.

Composes Ticket 02's checkpoint inspector with:
1. Tiny dummy random-init PEFT LoRA adapter generation (strictly excluding frozen modules).
2. Live vLLM ModelRegistry + SupportsLoRA + 1-call dummy LoRA inference probe.
3. Deterministic PASS / NEEDS_PLUGIN / FAIL gate verdict and JSON artifact export.

Usage:
    # Local CPU dry-run (zero GPU / network):
    python -m src.bench.check_vllm_compat --dry-run

    # Live GPU gate run (Colab / Jarvislabs):
    python -m src.bench.check_vllm_compat --models-config configs/models.yaml \\
        --output results/phase0_compat_report.json
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import sys
import tempfile
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.bench.inspect_checkpoint import CheckpointInspection, run_inspection
from src.common.config import ModelRegistryConfig, load_models_config
from src.common.logging import configure_logging

logger = logging.getLogger(__name__)

# Error signatures indicating missing vLLM model registration or SupportsLoRA implementation.
NEEDS_PLUGIN_SIGNATURES = (
    "are not supported",
    "not supported for now",
    "does not support lora",
    "supports_lora",
    "supportslora",
    "not registered",
    "unrecognized architecture",
    "packed_modules_mapping",
    "stop_predictor",
)


class GateVerdict(StrEnum):
    """Deterministic outcome of the Phase 0 vLLM Multi-LoRA compatibility gate."""

    PASS = "PASS"
    NEEDS_PLUGIN = "NEEDS_PLUGIN"
    FAIL = "FAIL"


class DummyAdapterInfo(BaseModel):
    """Metadata describing the temporary dummy PEFT LoRA adapter."""

    adapter_dir: str
    rank: int
    alpha: int
    target_modules: list[str]
    tensor_count: int
    weights_written: bool


class VllmProbeResult(BaseModel):
    """Outcome of probing vLLM registration, SupportsLoRA, and 1 dummy-LoRA inference call."""

    vllm_installed: bool = False
    vllm_version: str = "not-installed"
    registered_plugins: list[str] = Field(default_factory=list)
    architecture_registered: bool | None = None
    lora_interface_supported: bool | None = None
    inference_succeeded: bool = False
    generated_token_ids: list[int] = Field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None


class CompatGateReport(BaseModel):
    """Full Phase 0 compatibility gate report consumed by humans and downstream phases."""

    verdict: GateVerdict
    recommended_next_phase: str
    inspection: CheckpointInspection
    dummy_adapter: DummyAdapterInfo | None = None
    vllm_probe: VllmProbeResult
    notes: list[str] = Field(default_factory=list)


def create_dummy_lora_adapter(
    *,
    inspection: CheckpointInspection,
    output_dir: Path,
    frozen_patterns: Sequence[str],
    rank: int = 8,
    alpha: int = 16,
    write_safetensors: bool = True,
) -> DummyAdapterInfo:
    """Create a tiny valid PEFT LoRA adapter targeting only approved attention/MLP layers."""
    if not inspection.candidate_lora_target_modules:
        raise ValueError("Cannot create dummy LoRA adapter: no candidate target_modules found.")

    # Hard guardrail: frozen modules must never leak into PEFT target_modules.
    for mod in inspection.candidate_lora_target_modules:
        if any(pat.lower() in mod.lower() for pat in frozen_patterns):
            raise ValueError(
                f"Frozen module pattern violated by candidate target_module '{mod}'"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_config: dict[str, Any] = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": inspection.model_id,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": rank,
        "target_modules": list(inspection.candidate_lora_target_modules),
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "modules_to_save": None,
    }
    (output_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2),
        encoding="utf-8",
    )

    tensor_count = 0
    weights_written = False
    if write_safetensors:
        tensor_count = _write_dummy_safetensors(
            inspection=inspection,
            output_path=output_dir / "adapter_model.safetensors",
            rank=rank,
        )
        weights_written = tensor_count > 0

    return DummyAdapterInfo(
        adapter_dir=str(output_dir),
        rank=rank,
        alpha=alpha,
        target_modules=list(inspection.candidate_lora_target_modules),
        tensor_count=tensor_count,
        weights_written=weights_written,
    )


def _write_dummy_safetensors(
    *,
    inspection: CheckpointInspection,
    output_path: Path,
    rank: int,
) -> int:
    """Write small random-init lora_A and zero-init lora_B tensors matching inspected dims."""
    import torch
    from safetensors.torch import save_file

    hidden = inspection.hidden_size
    layers = inspection.num_hidden_layers
    heads = max(inspection.num_attention_heads, 1)
    kv_heads = max(inspection.num_key_value_heads, 1)
    head_dim = inspection.head_dim if inspection.head_dim else (hidden // heads)
    q_dim = head_dim * heads
    kv_dim = head_dim * kv_heads
    mlp_dim = inspection.intermediate_size or hidden * 4

    proj_specs: dict[str, tuple[str, int, int]] = {
        "q_proj": ("self_attn.q_proj", hidden, q_dim),
        "k_proj": ("self_attn.k_proj", hidden, kv_dim),
        "v_proj": ("self_attn.v_proj", hidden, kv_dim),
        "o_proj": ("self_attn.o_proj", q_dim, hidden),
        "gate_proj": ("mlp.gate_proj", hidden, mlp_dim),
        "up_proj": ("mlp.up_proj", hidden, mlp_dim),
        "down_proj": ("mlp.down_proj", mlp_dim, hidden),
    }

    dtype = torch.bfloat16 if "bfloat16" in inspection.torch_dtype else torch.float16
    generator = torch.Generator(device="cpu").manual_seed(42)
    tensors: dict[str, Any] = {}

    for layer_idx in range(layers):
        for mod in inspection.candidate_lora_target_modules:
            if mod not in proj_specs:
                continue
            subpath, in_dim, out_dim = proj_specs[mod]
            prefix = f"base_model.model.model.layers.{layer_idx}.{subpath}"
            tensors[f"{prefix}.lora_A.weight"] = (
                torch.randn((rank, in_dim), generator=generator, dtype=torch.float32) * 0.01
            ).to(dtype)
            tensors[f"{prefix}.lora_B.weight"] = torch.zeros((out_dim, rank), dtype=dtype)

    save_file(tensors, str(output_path))
    return len(tensors)


def _resolve_vllm_model_cls(registry: Any, architectures: Sequence[str]) -> type[Any] | None:
    """Resolve a registered vLLM model class cleanly across vLLM versions."""
    for arch in architectures:
        try:
            cls = registry._try_load_model_cls(arch)
            if cls is not None:
                return cls  # type: ignore[no-any-return]
        except Exception:
            pass
    try:
        cls, _ = registry.resolve_model_cls(architectures)
        return cls  # type: ignore[no-any-return]
    except Exception:
        return None


def list_vllm_general_plugins() -> list[str]:
    """Return installed vllm.general_plugins entrypoint names."""
    try:
        eps = importlib.metadata.entry_points(group="vllm.general_plugins")
        return sorted(ep.name for ep in eps)
    except Exception:
        return []


def classify_gate_verdict(
    *,
    inspection: CheckpointInspection,
    probe: VllmProbeResult,
) -> tuple[GateVerdict, str]:
    """Classify inspection + vLLM probe result into PASS, NEEDS_PLUGIN, or FAIL."""
    if not inspection.candidate_lora_target_modules:
        return (
            GateVerdict.FAIL,
            "Fix checkpoint inspection: zero candidate attention/MLP LoRA targets found.",
        )

    if probe.inference_succeeded:
        return (
            GateVerdict.PASS,
            "Skip Phase 0b and proceed directly to Phase 1 (Data Pipeline & LoRA Training).",
        )

    if probe.architecture_registered is False or probe.lora_interface_supported is False:
        return (
            GateVerdict.NEEDS_PLUGIN,
            "Execute Phase 0b (Ticket 05): build minimal SupportsLoRA vLLM plugin before training.",
        )

    combined_err = f"{probe.error_type or ''} {probe.error_message or ''}".lower()
    if any(sig in combined_err for sig in NEEDS_PLUGIN_SIGNATURES):
        return (
            GateVerdict.NEEDS_PLUGIN,
            "Execute Phase 0b (Ticket 05): build minimal SupportsLoRA vLLM plugin before training.",
        )

    return (
        GateVerdict.FAIL,
        "Resolve vLLM environment or runtime error before proceeding.",
    )


def probe_vllm_lora_live(
    *,
    inspection: CheckpointInspection,
    adapter_info: DummyAdapterInfo,
    gpu_memory_utilization: float = 0.80,
    max_model_len: int = 1024,
    trust_remote_code: bool = True,
) -> VllmProbeResult:
    """Probe live vLLM registration, SupportsLoRA, and 1 dummy-LoRA inference call."""
    plugins = list_vllm_general_plugins()
    try:
        import vllm
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        from vllm.model_executor.models.registry import ModelRegistry
    except ImportError as exc:
        return VllmProbeResult(
            vllm_installed=False,
            vllm_version="not-installed",
            registered_plugins=plugins,
            error_type=type(exc).__name__,
            error_message=f"vLLM is not installed: {exc}",
        )

    vllm_version = getattr(vllm, "__version__", "unknown")
    arch_registered: bool | None = None
    lora_supported: bool | None = None

    try:
        try:
            from vllm.plugins import load_general_plugins

            load_general_plugins()
        except Exception:
            pass

        supported_archs = set(ModelRegistry.get_supported_archs())
        arch_registered = any(arch in supported_archs for arch in inspection.architectures)
        if not arch_registered:
            return VllmProbeResult(
                vllm_installed=True,
                vllm_version=vllm_version,
                registered_plugins=plugins,
                architecture_registered=False,
                lora_interface_supported=False,
                inference_succeeded=False,
                error_type="UnsupportedArchitecture",
                error_message=(
                    f"Model architectures {inspection.architectures} are not supported "
                    f"in vLLM {vllm_version} (loaded plugins: {plugins})."
                ),
            )

        # Check SupportsLoRA on the registered class across vLLM 0.6..0.23+ APIs.
        try:
            from vllm.model_executor.models.interfaces import supports_lora

            model_cls = _resolve_vllm_model_cls(ModelRegistry, inspection.architectures)
            if model_cls is not None:
                lora_supported = bool(supports_lora(model_cls))
                if not lora_supported:
                    return VllmProbeResult(
                        vllm_installed=True,
                        vllm_version=vllm_version,
                        registered_plugins=plugins,
                        architecture_registered=True,
                        lora_interface_supported=False,
                        inference_succeeded=False,
                        error_type="UnsupportedLoRA",
                        error_message=(
                            f"Resolved vLLM class {model_cls.__name__} does not implement "
                            "SupportsLoRA."
                        ),
                    )
        except Exception as exc:
            logger.debug("Could not pre-check supports_lora interface: %s", exc)

        # enforce_eager=True skips CUDA graph capture so the Phase 0 gate finishes quickly.
        llm = LLM(
            model=inspection.model_id,
            dtype="bfloat16" if "bfloat16" in inspection.torch_dtype else "auto",
            enable_lora=True,
            max_loras=1,
            max_lora_rank=adapter_info.rank,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            enforce_eager=True,
            trust_remote_code=trust_remote_code,
        )
        stop_ids: list[int] | None = None
        raw_end_id = inspection.audio_related_config.get("audio_end_token_id")
        if isinstance(raw_end_id, int):
            stop_ids = [raw_end_id]

        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=16,
            stop_token_ids=stop_ids,
        )
        lora_request = LoRARequest(
            lora_name="phase0_dummy_gate",
            lora_int_id=1,
            lora_path=adapter_info.adapter_dir,
        )
        outputs = llm.generate(
            ["<text>Ira: Namaste, Phase 0 LoRA probe.<audio>"],
            sampling_params=sampling_params,
            lora_request=lora_request,
        )
        token_ids = list(outputs[0].outputs[0].token_ids) if outputs and outputs[0].outputs else []
        return VllmProbeResult(
            vllm_installed=True,
            vllm_version=vllm_version,
            registered_plugins=plugins,
            architecture_registered=True,
            lora_interface_supported=True,
            inference_succeeded=True,
            generated_token_ids=token_ids,
        )
    except Exception as exc:
        return VllmProbeResult(
            vllm_installed=True,
            vllm_version=vllm_version,
            registered_plugins=plugins,
            architecture_registered=arch_registered,
            lora_interface_supported=lora_supported,
            inference_succeeded=False,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )


def build_mock_vllm_probe(mock_verdict: str) -> VllmProbeResult:
    """Create a deterministic mocked VllmProbeResult for CPU --dry-run testing."""
    normalized = mock_verdict.lower()
    if normalized == "pass":
        return VllmProbeResult(
            vllm_installed=True,
            vllm_version="0.0.0-dry-run",
            registered_plugins=["dry_run_mock_plugin"],
            architecture_registered=True,
            lora_interface_supported=True,
            inference_succeeded=True,
            generated_token_ids=[512, 513, 514, 515],
        )
    if normalized == "needs_plugin":
        return VllmProbeResult(
            vllm_installed=True,
            vllm_version="0.0.0-dry-run",
            registered_plugins=[],
            architecture_registered=False,
            lora_interface_supported=False,
            inference_succeeded=False,
            error_type="UnsupportedArchitecture",
            error_message="Model architectures ['SyntheticSpeechCausalLM'] are not supported.",
        )
    return VllmProbeResult(
        vllm_installed=False,
        vllm_version="not-installed",
        registered_plugins=[],
        inference_succeeded=False,
        error_type="RuntimeError",
        error_message="Simulated dry-run hard failure.",
    )


def run_compat_gate(
    *,
    models_config: ModelRegistryConfig,
    model_id_override: str | None = None,
    revision: str | None = None,
    dry_run: bool = False,
    mock_verdict: str = "pass",
    gpu_memory_utilization: float = 0.80,
    max_model_len: int = 1024,
    adapter_work_dir: Path | None = None,
) -> CompatGateReport:
    """Run Ticket 02 inspection + Ticket 03 dummy-LoRA vLLM compatibility gate."""
    notes: list[str] = []
    inspection = run_inspection(
        models_config=models_config,
        model_id_override=model_id_override,
        dry_run=dry_run,
        revision=revision,
    )
    if dry_run:
        notes.append(
            "DRY-RUN MODE: Checkpoint metadata and vLLM probe were mocked on CPU; "
            "run without --dry-run on a GPU runtime to verify real rumik-oss-1."
        )

    temp_ctx = (
        tempfile.TemporaryDirectory(prefix="rumik_phase0_lora_")
        if adapter_work_dir is None
        else None
    )
    try:
        adapter_dir = (
            adapter_work_dir if adapter_work_dir is not None else Path(temp_ctx.name)  # type: ignore[union-attr]
        )
        dummy_adapter = create_dummy_lora_adapter(
            inspection=inspection,
            output_dir=adapter_dir,
            frozen_patterns=models_config.frozen_module_patterns,
            rank=8,
            alpha=16,
            write_safetensors=not dry_run,
        )

        if dry_run:
            probe = build_mock_vllm_probe(mock_verdict)
        else:
            probe = probe_vllm_lora_live(
                inspection=inspection,
                adapter_info=dummy_adapter,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
            )

        verdict, next_phase = classify_gate_verdict(inspection=inspection, probe=probe)
        return CompatGateReport(
            verdict=verdict,
            recommended_next_phase=next_phase,
            inspection=inspection,
            dummy_adapter=dummy_adapter,
            vllm_probe=probe,
            notes=notes,
        )
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def format_gate_report(report: CompatGateReport) -> str:
    """Render a crisp, copy-pasteable Phase 0 gate report for terminal / Colab logs."""
    insp = report.inspection
    probe = report.vllm_probe
    mode_tag = "[DRY-RUN SYNTHETIC FIXTURE]" if insp.is_dry_run_fixture else "[LIVE CHECKPOINT]"
    lines = [
        "=" * 78,
        f"PHASE 0 COMPATIBILITY GATE REPORT  |  VERDICT: {report.verdict.value}",
        "=" * 78,
        f"Model ID             : {insp.model_id} {mode_tag}",
        f"Architectures        : {insp.architectures}",
        f"Model Type / Dtype   : {insp.model_type} / {insp.torch_dtype}",
        (
            f"Dimensions           : layers={insp.num_hidden_layers}, hidden={insp.hidden_size}, "
            f"heads={insp.num_attention_heads}, kv_heads={insp.num_key_value_heads}, "
            f"head_dim={insp.head_dim}, intermediate={insp.intermediate_size}"
        ),
        f"Vocab Size           : {insp.vocab_size}",
        f"Custom Python Files  : {insp.repo_python_files or 'none'}",
        f"Special Delimiters   : {json.dumps(insp.special_tokens, sort_keys=True)}",
    ]
    if insp.audio_token_range is not None:
        atr = insp.audio_token_range
        lines.append(
            f"Audio Token Range    : [{atr.min_token_id}..{atr.max_token_id}] "
            f"({atr.token_count} tokens, {atr.pattern_description})"
        )
    else:
        lines.append("Audio Token Range    : not detected in tokenizer metadata")

    lines.extend(
        [
            "-" * 78,
            f"Target Modules (LoRA): {insp.candidate_lora_target_modules}",
            f"Frozen Excluded      : {insp.excluded_frozen_modules}",
            f"Other Modules        : {insp.other_modules}",
            f"Est. LoRA Size (MB)  : {insp.estimated_lora_size_mb}",
            "-" * 78,
            f"vLLM Version         : {probe.vllm_version}",
            f"vLLM Plugins         : {probe.registered_plugins}",
            f"Arch Registered      : {probe.architecture_registered}",
            f"SupportsLoRA         : {probe.lora_interface_supported}",
            f"Dummy LoRA Inference : {'OK' if probe.inference_succeeded else 'FAILED'}",
        ]
    )
    if probe.generated_token_ids:
        lines.append(f"Generated Token IDs  : {probe.generated_token_ids}")
    if probe.error_message:
        lines.append(f"Probe Error          : [{probe.error_type}] {probe.error_message}")
    lines.extend(
        [
            "-" * 78,
            f"Next Step            : {report.recommended_next_phase}",
        ]
    )
    for note in report.notes:
        lines.append(f"Note                 : {note}")
    lines.append("=" * 78)
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Phase 0 compatibility gate."""
    parser = argparse.ArgumentParser(
        prog="python -m src.bench.check_vllm_compat",
        description="Inspect rumik-oss-1 and verify vLLM --enable-lora compatibility.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to models registry YAML (default: configs/models.yaml).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional Hugging Face model ID override.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional Hugging Face branch/tag/commit revision.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run locally on CPU with synthetic checkpoint fixtures and mocked vLLM probe.",
    )
    parser.add_argument(
        "--mock-verdict",
        choices=("pass", "needs_plugin", "fail"),
        default="pass",
        help="Simulated vLLM probe outcome under --dry-run (default: pass).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.80,
        help="vLLM GPU memory utilization fraction for the live probe (default: 0.80).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=1024,
        help="vLLM max_model_len for the lightweight probe (default: 1024).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the machine-readable JSON gate report.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 on PASS/NEEDS_PLUGIN (actionable gate) or 1 on hard FAIL."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    models_config = load_models_config(args.models_config)
    report = run_compat_gate(
        models_config=models_config,
        model_id_override=args.model_id,
        revision=args.revision,
        dry_run=args.dry_run,
        mock_verdict=args.mock_verdict,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )

    print(format_gate_report(report))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved Phase 0 gate report to %s", args.output)

    return 0 if report.verdict in (GateVerdict.PASS, GateVerdict.NEEDS_PLUGIN) else 1


if __name__ == "__main__":
    sys.exit(main())
