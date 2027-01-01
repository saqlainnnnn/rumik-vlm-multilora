"""Ticket 02: Zero-weight-download Hugging Face checkpoint inspector for rumik-oss-1.

Extracts exact architecture class, transformer dimensions, vocab & audio-codebook
token ranges, special delimiters, repo custom-code files, candidate LoRA linear
modules, and excluded frozen modules directly from lightweight HF metadata files.

Usage:
    # Local CPU dry-run (synthetic fixture, zero network):
    python -m src.bench.inspect_checkpoint --dry-run

    # Live Hugging Face metadata inspection (zero 6.7 GB weight download):
    python -m src.bench.inspect_checkpoint --models-config configs/models.yaml \\
        --output results/phase0_inspection.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import struct
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from src.common.config import ModelRegistryConfig, load_models_config
from src.common.logging import configure_logging

logger = logging.getLogger(__name__)

# Canonical transformer projection leaf names eligible for vLLM SGMV LoRA targeting.
KNOWN_TRANSFORMER_LINEAR_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "gate_up_proj",
)
KNOWN_TRANSFORMER_LINEAR_SET = frozenset(KNOWN_TRANSFORMER_LINEAR_LEAVES)

AUDIO_CONFIG_KEYWORDS = (
    "audio",
    "mimi",
    "codec",
    "codebook",
    "quantizer",
    "stop",
    "voice",
    "speaker",
    "speech",
    "frame",
)

CODEC_TOKEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("angle-bracket code_quantizer (<<code>_<quantizer>>)", re.compile(r"^<\d+_\d+>$")),
    ("code_quantizer (<code>_<quantizer>)", re.compile(r"^\d+_\d+$")),
    ("bracketed audio token (<|audio_N|>)", re.compile(r"^<\|?audio[_-]\d+\|?>$", re.I)),
    (
        "codec unit token (<codec_N>/<mimi_N>)",
        re.compile(r"^<\|?(?:codec|mimi|snac)[^<>]*\d+\|?>$", re.I),
    ),
)

# Max safetensors JSON header size to fetch over HTTP Range (16 MB safety cap).
MAX_SAFETENSORS_HEADER_BYTES = 16 * 1024 * 1024


class AudioTokenRange(BaseModel):
    """Detected discrete audio-codec token ID range inside a tokenizer vocabulary."""

    pattern_description: str
    min_token_id: int | None = None
    max_token_id: int | None = None
    token_count: int = 0
    sample_tokens: list[str] = Field(default_factory=list)


class CheckpointInspection(BaseModel):
    """Ground-truth metadata extracted from a checkpoint (or dry-run synthetic fixture)."""

    model_id: str
    is_dry_run_fixture: bool = False
    architectures: list[str] = Field(default_factory=list)
    model_type: str = ""
    torch_dtype: str = ""
    vocab_size: int = 0
    hidden_size: int = 0
    num_hidden_layers: int = 0
    num_attention_heads: int = 0
    num_key_value_heads: int = 0
    head_dim: int | None = None
    intermediate_size: int = 0
    tie_word_embeddings: bool | None = None
    has_custom_code_files: bool = False
    repo_python_files: list[str] = Field(default_factory=list)
    audio_related_config: dict[str, Any] = Field(default_factory=dict)
    special_tokens: dict[str, int | str] = Field(default_factory=dict)
    audio_token_range: AudioTokenRange | None = None
    chat_template_present: bool = False
    weight_source: str = ""
    candidate_lora_target_modules: list[str] = Field(default_factory=list)
    excluded_frozen_modules: list[str] = Field(default_factory=list)
    other_modules: list[str] = Field(default_factory=list)
    estimated_lora_size_mb: dict[str, float] = Field(default_factory=dict)


def estimate_lora_size_mb(
    *,
    num_hidden_layers: int,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    target_modules: Sequence[str],
    rank: int,
    head_dim: int | None = None,
    bytes_per_param: int = 2,
) -> float:
    """Estimate PEFT LoRA adapter size in MB (BF16 = 2 bytes/param) from config dims."""
    if num_hidden_layers <= 0 or hidden_size <= 0 or rank <= 0:
        return 0.0

    resolved_head_dim = head_dim if head_dim and head_dim > 0 else (
        hidden_size // max(num_attention_heads, 1)
    )
    q_dim = resolved_head_dim * max(num_attention_heads, 1)
    kv_dim = resolved_head_dim * max(num_key_value_heads, 1)
    mlp_dim = intermediate_size if intermediate_size > 0 else hidden_size * 4

    dim_map: dict[str, tuple[int, int]] = {
        "q_proj": (hidden_size, q_dim),
        "k_proj": (hidden_size, kv_dim),
        "v_proj": (hidden_size, kv_dim),
        "o_proj": (q_dim, hidden_size),
        "qkv_proj": (hidden_size, q_dim + 2 * kv_dim),
        "gate_proj": (hidden_size, mlp_dim),
        "up_proj": (hidden_size, mlp_dim),
        "down_proj": (mlp_dim, hidden_size),
        "gate_up_proj": (hidden_size, 2 * mlp_dim),
    }

    params_per_layer = 0
    for mod in target_modules:
        in_dim, out_dim = dim_map.get(mod, (hidden_size, hidden_size))
        params_per_layer += rank * (in_dim + out_dim)

    total_bytes = num_hidden_layers * params_per_layer * bytes_per_param
    return round(total_bytes / (1024 * 1024), 2)


def _summarize_frozen(module_path: str, frozen_patterns: Sequence[str]) -> str:
    """Collapse nested frozen paths (e.g., stop_predictor.0 -> stop_predictor)."""
    lowered = module_path.lower()
    for pat in frozen_patterns:
        if pat.lower() in lowered:
            return pat
    return module_path


def _normalize_other_module(module_path: str) -> str:
    """Collapse layer indices in non-LoRA modules (e.g., layers.0.norm -> layers.*.norm)."""
    return re.sub(r"\.\d+\.", ".*.", module_path)


def partition_checkpoint_modules(
    weight_names: Sequence[str],
    frozen_patterns: Sequence[str],
) -> tuple[list[str], list[str], list[str]]:
    """Partition parameter tensor names into candidate LoRA targets, frozen, and other modules.

    Returns:
        (candidate_lora_target_modules, excluded_frozen_modules, other_modules)
    """
    candidates: set[str] = set()
    excluded: set[str] = set()
    other: set[str] = set()

    for raw_name in weight_names:
        if raw_name.endswith(".weight"):
            module_path = raw_name[: -len(".weight")]
        elif raw_name.endswith(".bias"):
            # Track biases via their parent module if no weight exists, skip duplicates.
            continue
        else:
            module_path = raw_name

        leaf = module_path.rsplit(".", maxsplit=1)[-1]
        lowered_path = module_path.lower()

        if any(pat.lower() in lowered_path for pat in frozen_patterns):
            excluded.add(_summarize_frozen(module_path, frozen_patterns))
            continue

        is_in_block = "layers." in lowered_path or "blocks." in lowered_path
        is_linear_like = "proj" in leaf or "linear" in leaf or "fc" in leaf
        if leaf in KNOWN_TRANSFORMER_LINEAR_SET or (is_linear_like and is_in_block):
            candidates.add(leaf)
        else:
            other.add(_normalize_other_module(module_path))

    ordered_candidates = [m for m in KNOWN_TRANSFORMER_LINEAR_LEAVES if m in candidates] + sorted(
        candidates - KNOWN_TRANSFORMER_LINEAR_SET
    )
    return ordered_candidates, sorted(excluded), sorted(other)


def detect_audio_token_range(vocab: dict[str, int]) -> AudioTokenRange | None:
    """Scan a token->id vocabulary mapping for discrete audio-codec tokens."""
    if not vocab:
        return None

    for description, regex in CODEC_TOKEN_PATTERNS:
        matched: list[tuple[int, str]] = [
            (tok_id, tok) for tok, tok_id in vocab.items() if regex.match(tok)
        ]
        if len(matched) >= 64:
            matched.sort(key=lambda item: item[0])
            samples = [tok for _, tok in matched[:3]] + [tok for _, tok in matched[-3:]]
            return AudioTokenRange(
                pattern_description=description,
                min_token_id=matched[0][0],
                max_token_id=matched[-1][0],
                token_count=len(matched),
                sample_tokens=samples,
            )
    return None


def _is_codec_unit_token(token: str) -> bool:
    return any(regex.match(token) for _, regex in CODEC_TOKEN_PATTERNS)


def extract_special_tokens(
    tokenizer_config: dict[str, Any] | None,
    tokenizer_json: dict[str, Any] | None,
    special_tokens_map: dict[str, Any] | None = None,
) -> dict[str, int | str]:
    """Collect special and angle-bracketed delimiter tokens (excluding codec unit tokens)."""
    by_id: dict[str, int] = {}
    symbolic: dict[str, str] = {}

    if tokenizer_json and isinstance(tokenizer_json.get("added_tokens"), list):
        for entry in tokenizer_json["added_tokens"]:
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            tok_id = entry.get("id")
            is_special = bool(entry.get("special", False))
            if (
                isinstance(content, str)
                and isinstance(tok_id, int)
                and not _is_codec_unit_token(content)
                and (is_special or (content.startswith("<") and content.endswith(">")))
            ):
                by_id[content] = tok_id

    if tokenizer_config and isinstance(tokenizer_config.get("added_tokens_decoder"), dict):
        for str_id, entry in tokenizer_config["added_tokens_decoder"].items():
            if not isinstance(entry, dict):
                continue
            content = entry.get("content")
            if (
                isinstance(content, str)
                and str_id.isdigit()
                and not _is_codec_unit_token(content)
                and (entry.get("special") or (content.startswith("<") and content.endswith(">")))
            ):
                by_id.setdefault(content, int(str_id))

    if special_tokens_map:
        for role, val in special_tokens_map.items():
            if isinstance(val, str) and val not in by_id:
                symbolic[role] = val
            elif isinstance(val, dict) and isinstance(val.get("content"), str):
                token_str = val["content"]
                if token_str not in by_id:
                    symbolic[role] = token_str

    ordered: dict[str, int | str] = dict(sorted(by_id.items(), key=lambda kv: kv[1]))
    for role in sorted(symbolic):
        ordered[f"role:{role}"] = symbolic[role]
    return ordered


def _extract_vocab_from_tokenizer_json(tokenizer_json: dict[str, Any] | None) -> dict[str, int]:
    """Combine base vocab + added_tokens from a HF tokenizer.json dict."""
    if not tokenizer_json:
        return {}
    vocab: dict[str, int] = {}
    model_section = tokenizer_json.get("model")
    if isinstance(model_section, dict) and isinstance(model_section.get("vocab"), dict):
        for tok, tok_id in model_section["vocab"].items():
            if isinstance(tok, str) and isinstance(tok_id, int):
                vocab[tok] = tok_id
    added = tokenizer_json.get("added_tokens")
    if isinstance(added, list):
        for item in added:
            if (
                isinstance(item, dict)
                and isinstance(item.get("content"), str)
                and isinstance(item.get("id"), int)
            ):
                vocab[item["content"]] = item["id"]
    return vocab


def parse_safetensors_header_bytes(header_bytes: bytes) -> list[str]:
    """Parse tensor names from the raw JSON portion of a safetensors header."""
    raw = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Malformed safetensors header: expected JSON object.")
    return sorted(k for k in raw if k != "__metadata__")


def read_safetensors_keys_from_file(path: Path) -> list[str]:
    """Read tensor names from a local .safetensors file by reading only its JSON header."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Unexpected safetensors header length {header_len} in {path}")
        header_bytes = handle.read(header_len)
    return parse_safetensors_header_bytes(header_bytes)


def fetch_safetensors_keys_via_range(url: str, hf_token: str | None = None) -> list[str]:
    """Read tensor names from a remote single-file .safetensors via HTTP Range requests."""
    headers: dict[str, str] = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    req_len = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-7"})
    with urllib.request.urlopen(req_len, timeout=30) as resp:
        prefix = resp.read(8)
    if len(prefix) != 8:
        raise ValueError(f"Failed to read 8-byte safetensors header prefix from {url}")
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"Unexpected remote safetensors header length: {header_len}")

    end_byte = 8 + header_len - 1
    req_hdr = urllib.request.Request(url, headers={**headers, "Range": f"bytes=8-{end_byte}"})
    with urllib.request.urlopen(req_hdr, timeout=30) as resp:
        header_bytes = resp.read(header_len)
    return parse_safetensors_header_bytes(header_bytes)


def parse_checkpoint_metadata(
    *,
    model_id: str,
    config: dict[str, Any],
    weight_names: Sequence[str],
    frozen_patterns: Sequence[str],
    tokenizer_vocab: dict[str, int] | None = None,
    tokenizer_config: dict[str, Any] | None = None,
    tokenizer_json: dict[str, Any] | None = None,
    special_tokens_map: dict[str, Any] | None = None,
    repo_files: Sequence[str] = (),
    weight_source: str = "index",
    is_dry_run_fixture: bool = False,
) -> CheckpointInspection:
    """Build a CheckpointInspection purely from parsed JSON metadata and tensor names."""
    if not isinstance(config, dict) or not config:
        raise ValueError(f"Malformed or empty config.json for {model_id}")

    architectures_raw = config.get("architectures", [])
    architectures = (
        [str(a) for a in architectures_raw] if isinstance(architectures_raw, list) else []
    )

    audio_related = {
        key: val
        for key, val in config.items()
        if any(kw in key.lower() for kw in AUDIO_CONFIG_KEYWORDS)
    }

    candidates, excluded, other = partition_checkpoint_modules(
        weight_names=weight_names,
        frozen_patterns=frozen_patterns,
    )

    hidden_size = int(config.get("hidden_size", 0) or 0)
    num_hidden_layers = int(config.get("num_hidden_layers", 0) or 0)
    num_attention_heads = int(config.get("num_attention_heads", 0) or 0)
    num_key_value_heads = int(config.get("num_key_value_heads", num_attention_heads) or 0)
    raw_head_dim = config.get("head_dim")
    head_dim = int(raw_head_dim) if isinstance(raw_head_dim, int) and raw_head_dim > 0 else None
    intermediate_size = int(config.get("intermediate_size", 0) or 0)

    estimated_sizes = {
        "r16_bf16": estimate_lora_size_mb(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            target_modules=candidates,
            rank=16,
            head_dim=head_dim,
        ),
        "r32_bf16": estimate_lora_size_mb(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            target_modules=candidates,
            rank=32,
            head_dim=head_dim,
        ),
    }

    py_files = sorted(f for f in repo_files if f.endswith(".py"))
    chat_template_present = bool(tokenizer_config and tokenizer_config.get("chat_template"))
    vocab_map = (
        tokenizer_vocab
        if tokenizer_vocab is not None
        else _extract_vocab_from_tokenizer_json(tokenizer_json)
    )

    return CheckpointInspection(
        model_id=model_id,
        is_dry_run_fixture=is_dry_run_fixture,
        architectures=architectures,
        model_type=str(config.get("model_type", "")),
        torch_dtype=str(config.get("torch_dtype", "")),
        vocab_size=int(config.get("vocab_size", 0) or 0),
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        tie_word_embeddings=config.get("tie_word_embeddings"),
        has_custom_code_files=bool(py_files),
        repo_python_files=py_files,
        audio_related_config=audio_related,
        special_tokens=extract_special_tokens(
            tokenizer_config=tokenizer_config,
            tokenizer_json=tokenizer_json,
            special_tokens_map=special_tokens_map,
        ),
        audio_token_range=detect_audio_token_range(vocab_map),
        chat_template_present=chat_template_present,
        weight_source=weight_source,
        candidate_lora_target_modules=candidates,
        excluded_frozen_modules=excluded,
        other_modules=other,
        estimated_lora_size_mb=estimated_sizes,
    )


def inspect_checkpoint_live(
    model_id: str,
    frozen_patterns: Sequence[str],
    revision: str | None = None,
) -> CheckpointInspection:
    """Inspect a live Hugging Face checkpoint without downloading full weight shards."""
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is required for live checkpoint inspection. "
            "Install with: uv pip install -e '.[compat]'"
        ) from exc

    api = HfApi()
    repo_files = list(api.list_repo_files(repo_id=model_id, revision=revision))

    def _download_json(filename: str) -> dict[str, Any] | None:
        if filename not in repo_files:
            return None
        local_path = Path(hf_hub_download(repo_id=model_id, filename=filename, revision=revision))
        with local_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {filename} for {model_id}")
        return data

    config = _download_json("config.json")
    if config is None:
        raise FileNotFoundError(f"config.json not found in Hugging Face repo '{model_id}'")

    tokenizer_config = _download_json("tokenizer_config.json")
    tokenizer_json = _download_json("tokenizer.json")
    special_tokens_map = _download_json("special_tokens_map.json")

    weight_names: list[str] = []
    weight_source = "none"
    safetensors_index = _download_json("model.safetensors.index.json")
    if safetensors_index and isinstance(safetensors_index.get("weight_map"), dict):
        weight_names = list(safetensors_index["weight_map"].keys())
        weight_source = "model.safetensors.index.json"
    elif "model.safetensors" in repo_files:
        url = hf_hub_url(repo_id=model_id, filename="model.safetensors", revision=revision)
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        weight_names = fetch_safetensors_keys_via_range(url, hf_token=hf_token)
        weight_source = "model.safetensors (HTTP Range header)"

    return parse_checkpoint_metadata(
        model_id=model_id,
        config=config,
        weight_names=weight_names,
        frozen_patterns=frozen_patterns,
        tokenizer_config=tokenizer_config,
        tokenizer_json=tokenizer_json,
        special_tokens_map=special_tokens_map,
        repo_files=repo_files,
        weight_source=weight_source,
        is_dry_run_fixture=False,
    )


def build_dry_run_inspection(
    model_id: str,
    frozen_patterns: Sequence[str],
) -> CheckpointInspection:
    """Return an explicitly marked synthetic fixture for CPU --dry-run testing."""
    synthetic_config: dict[str, Any] = {
        "architectures": ["SyntheticSpeechCausalLM"],
        "model_type": "synthetic_speech_lm",
        "torch_dtype": "bfloat16",
        "vocab_size": 1024,
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 512,
        "tie_word_embeddings": True,
        "audio_num_codebooks": 8,
    }
    synthetic_weights = [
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
        "model.layers.1.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.self_attn.v_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.gate_proj.weight",
        "model.layers.1.mlp.up_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.norm.weight",
        "stop_predictor.0.weight",
        "stop_predictor.1.weight",
        "stop_predictor.3.weight",
        "lm_head.weight",
    ]
    synthetic_vocab = {
        f"{code}_{q}": 512 + idx
        for idx, (code, q) in enumerate((c, q) for c in range(16) for q in range(8))
    }
    synthetic_tokenizer_json: dict[str, Any] = {
        "model": {"vocab": synthetic_vocab},
        "added_tokens": [
            {"id": 1020, "content": "<text>", "special": True},
            {"id": 1021, "content": "<audio>", "special": True},
            {"id": 1022, "content": "</audio>", "special": True},
        ],
    }
    return parse_checkpoint_metadata(
        model_id=model_id,
        config=synthetic_config,
        weight_names=synthetic_weights,
        frozen_patterns=frozen_patterns,
        tokenizer_json=synthetic_tokenizer_json,
        repo_files=["config.json", "tokenizer.json", "model.safetensors.index.json"],
        weight_source="synthetic dry-run fixture",
        is_dry_run_fixture=True,
    )


def format_inspection_report(inspection: CheckpointInspection) -> str:
    """Format a CheckpointInspection as a clean, copy-pasteable terminal report."""
    mode_tag = "[DRY-RUN SYNTHETIC FIXTURE]" if inspection.is_dry_run_fixture else "[LIVE HF META]"
    lines = [
        "=" * 78,
        f"CHECKPOINT INSPECTION REPORT  |  {mode_tag}",
        "=" * 78,
        f"Model ID             : {inspection.model_id}",
        f"Architectures        : {inspection.architectures}",
        f"Model Type / Dtype   : {inspection.model_type} / {inspection.torch_dtype}",
        (
            f"Dimensions           : layers={inspection.num_hidden_layers}, "
            f"hidden={inspection.hidden_size}, heads={inspection.num_attention_heads}, "
            f"kv_heads={inspection.num_key_value_heads}, "
            f"intermediate={inspection.intermediate_size}"
        ),
        f"Vocab Size           : {inspection.vocab_size}",
        f"Weight Metadata Src  : {inspection.weight_source}",
        f"Custom Python Files  : {inspection.repo_python_files or 'none'}",
        f"Chat Template        : {'present' if inspection.chat_template_present else 'absent'}",
        f"Audio Config Keys    : {json.dumps(inspection.audio_related_config, sort_keys=True)}",
        f"Special Delimiters   : {json.dumps(inspection.special_tokens, sort_keys=True)}",
    ]
    if inspection.audio_token_range is not None:
        atr = inspection.audio_token_range
        lines.append(
            f"Audio Token Range    : [{atr.min_token_id}..{atr.max_token_id}] "
            f"({atr.token_count} tokens, {atr.pattern_description}, samples={atr.sample_tokens})"
        )
    else:
        lines.append("Audio Token Range    : not detected in tokenizer metadata")

    lines.extend(
        [
            "-" * 78,
            f"Candidate LoRA Targets : {inspection.candidate_lora_target_modules}",
            f"Excluded Frozen Modules: {inspection.excluded_frozen_modules}",
            f"Other Modules          : {inspection.other_modules}",
            f"Estimated LoRA Size MB : {inspection.estimated_lora_size_mb}",
            "=" * 78,
        ]
    )
    return "\n".join(lines)


def run_inspection(
    *,
    models_config: ModelRegistryConfig,
    model_id_override: str | None = None,
    dry_run: bool = False,
    revision: str | None = None,
) -> CheckpointInspection:
    """Execute live or dry-run checkpoint inspection."""
    target_model_id = model_id_override or models_config.base_model_id
    if dry_run:
        return build_dry_run_inspection(
            model_id=target_model_id,
            frozen_patterns=models_config.frozen_module_patterns,
        )
    return inspect_checkpoint_live(
        model_id=target_model_id,
        frozen_patterns=models_config.frozen_module_patterns,
        revision=revision,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for checkpoint inspection."""
    parser = argparse.ArgumentParser(
        prog="python -m src.bench.inspect_checkpoint",
        description="Inspect rumik-oss-1 Hugging Face metadata without downloading model weights.",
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
        help="Run locally on CPU with a clearly labeled synthetic fixture (zero network).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the inspection report as JSON.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging verbosity (default: INFO).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Ticket 02 checkpoint inspection."""
    args = parse_args(argv)
    configure_logging(args.log_level)

    models_config = load_models_config(args.models_config)
    inspection = run_inspection(
        models_config=models_config,
        model_id_override=args.model_id,
        dry_run=args.dry_run,
        revision=args.revision,
    )

    print(format_inspection_report(inspection))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(inspection.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Saved checkpoint inspection JSON to %s", args.output)

    return 0 if inspection.candidate_lora_target_modules else 1


if __name__ == "__main__":
    sys.exit(main())
