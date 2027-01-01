"""CPU unit tests for Ticket 03: vLLM Multi-LoRA compatibility probe & gate report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.bench.check_vllm_compat import (
    GateVerdict,
    VllmProbeResult,
    classify_gate_verdict,
    create_dummy_lora_adapter,
    main,
)
from src.bench.inspect_checkpoint import build_dry_run_inspection, parse_checkpoint_metadata

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_create_dummy_lora_adapter_writes_valid_peft_config(tmp_path: Path) -> None:
    frozen = ["stop_predictor", "embed_tokens", "lm_head"]
    inspection = build_dry_run_inspection("rumik-ai/rumik-oss-1", frozen)
    info = create_dummy_lora_adapter(
        inspection=inspection,
        output_dir=tmp_path / "dummy_adapter",
        frozen_patterns=frozen,
        rank=8,
        alpha=16,
        write_safetensors=False,
    )
    cfg_path = Path(info.adapter_dir) / "adapter_config.json"
    assert cfg_path.exists()
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert data["peft_type"] == "LORA"
    assert data["r"] == 8
    assert data["lora_alpha"] == 16
    assert data["modules_to_save"] is None
    assert data["target_modules"] == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert "stop_predictor" not in data["target_modules"]
    assert "embed_tokens" not in data["target_modules"]
    assert "lm_head" not in data["target_modules"]


def test_create_dummy_lora_adapter_blocks_frozen_module_leak(tmp_path: Path) -> None:
    inspection = parse_checkpoint_metadata(
        model_id="test/model",
        config={"architectures": ["TestLM"], "hidden_size": 64, "num_hidden_layers": 1},
        weight_names=["model.layers.0.self_attn.q_proj.weight"],
        frozen_patterns=["stop_predictor"],
    )
    inspection.candidate_lora_target_modules.append("stop_predictor")
    with pytest.raises(ValueError, match="Frozen module pattern violated"):
        create_dummy_lora_adapter(
            inspection=inspection,
            output_dir=tmp_path / "bad_adapter",
            frozen_patterns=["stop_predictor"],
            write_safetensors=False,
        )


def test_classify_gate_verdict_handles_pass_needs_plugin_and_fail() -> None:
    inspection = build_dry_run_inspection("rumik-ai/rumik-oss-1", ["stop_predictor"])

    verdict_pass, _ = classify_gate_verdict(
        inspection=inspection,
        probe=VllmProbeResult(
            vllm_installed=True,
            architecture_registered=True,
            lora_interface_supported=True,
            inference_succeeded=True,
        ),
    )
    assert verdict_pass == GateVerdict.PASS

    verdict_plugin_arch, _ = classify_gate_verdict(
        inspection=inspection,
        probe=VllmProbeResult(
            vllm_installed=True,
            architecture_registered=False,
            lora_interface_supported=False,
            inference_succeeded=False,
            error_type="UnsupportedArchitecture",
            error_message="Model architectures ['RumikOSSForCausalLM'] are not supported.",
        ),
    )
    assert verdict_plugin_arch == GateVerdict.NEEDS_PLUGIN

    verdict_plugin_lora, _ = classify_gate_verdict(
        inspection=inspection,
        probe=VllmProbeResult(
            vllm_installed=True,
            architecture_registered=True,
            lora_interface_supported=False,
            inference_succeeded=False,
            error_type="UnsupportedLoRA",
            error_message="Class does not implement SupportsLoRA.",
        ),
    )
    assert verdict_plugin_lora == GateVerdict.NEEDS_PLUGIN

    verdict_fail, _ = classify_gate_verdict(
        inspection=inspection,
        probe=VllmProbeResult(
            vllm_installed=False,
            inference_succeeded=False,
            error_type="ImportError",
            error_message="vLLM not installed",
        ),
    )
    assert verdict_fail == GateVerdict.FAIL


def test_cli_dry_run_pass_and_json_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_path = tmp_path / "phase0_compat_report.json"
    exit_code = main(
        [
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--dry-run",
            "--mock-verdict",
            "pass",
            "--output",
            str(out_path),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "VERDICT: PASS" in stdout
    assert out_path.exists()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "PASS"
    assert payload["dummy_adapter"]["rank"] == 8
    assert payload["inspection"]["is_dry_run_fixture"] is True


def test_cli_dry_run_exit_codes_for_needs_plugin_and_fail() -> None:
    needs_code = main(
        [
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--dry-run",
            "--mock-verdict",
            "needs_plugin",
        ]
    )
    assert needs_code == 0

    fail_code = main(
        [
            "--models-config",
            str(REPO_ROOT / "configs" / "models.yaml"),
            "--dry-run",
            "--mock-verdict",
            "fail",
        ]
    )
    assert fail_code == 1
