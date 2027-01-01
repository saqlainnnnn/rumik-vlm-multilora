"""Ticket 07: Exact rumik-oss-1 Mimi codec token framing + CPU/GPU encoders.

Implements the exact code-major, quantizer-minor arithmetic verified in Phase 0
(`configuration_rumik_oss.py` & `modeling_rumik_oss.py`):

    token_id = first_unit_id + code * num_quantizers + q
    code, q  = divmod(token_id - first_unit_id, num_quantizers)

Where `first_unit_id = 261008`, `last_unit_id = 277391`, `num_quantizers = 8`,
`codebook_size = 2048`, `audio_end_token_id = 277394` (`</audio>`).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from typing import Protocol

from src.data.schemas import PrepShardConfig

logger = logging.getLogger(__name__)

TEXT_START_TOKEN_ID = 277392


def format_rumik_prompt(speaker_tag: str, transcript: str) -> str:
    """Format the verified official `rumik-oss-1` prompt string from `server.py`."""
    cleaned = " ".join(transcript.split())
    return f"<text>{speaker_tag}: {cleaned}<audio>"


def codes_to_audio_tokens(
    codes: Sequence[Sequence[int]],
    *,
    first_unit_id: int = 261008,
    num_quantizers: int = 8,
    codebook_size: int = 2048,
    audio_end_token_id: int = 277394,
    append_end_token: bool = True,
) -> list[int]:
    """Flatten `[num_quantizers, num_frames]` Mimi codes into `rumik-oss-1` audio token IDs."""
    if len(codes) != num_quantizers:
        raise ValueError(f"Expected {num_quantizers} quantizer rows, got {len(codes)}")
    num_frames = len(codes[0]) if codes else 0
    if num_frames == 0:
        raise ValueError("Cannot tokenize empty codec matrix (0 frames)")
    if any(len(row) != num_frames for row in codes):
        raise ValueError("Inconsistent frame counts across quantizer rows")

    tokens: list[int] = []
    for frame_idx in range(num_frames):
        for q in range(num_quantizers):
            code = int(codes[q][frame_idx])
            if not 0 <= code < codebook_size:
                raise ValueError(f"Codec code {code} out of bounds [0, {codebook_size})")
            tokens.append(first_unit_id + code * num_quantizers + q)

    if append_end_token:
        tokens.append(audio_end_token_id)
    return tokens


def audio_tokens_to_codes(
    token_ids: Sequence[int],
    *,
    first_unit_id: int = 261008,
    last_unit_id: int = 277391,
    num_quantizers: int = 8,
    audio_end_token_id: int = 277394,
) -> list[list[int]]:
    """Decode `rumik-oss-1` audio token IDs back into `[num_quantizers, num_frames]` codes.

    Matches `modeling_rumik_oss.py`'s resyncing round-robin parser verbatim:
    a stray token drops the partial frame and resyncs on the next `q == 0` frame,
    and `</audio>` terminates parsing cleanly.
    """
    frames: list[list[int]] = []
    frame: list[int] = []
    for raw_tid in token_ids:
        tid = int(raw_tid)
        if tid == audio_end_token_id:
            break
        if not first_unit_id <= tid <= last_unit_id:
            frame = []
            continue
        code, q = divmod(tid - first_unit_id, num_quantizers)
        if q == len(frame):
            frame.append(code)
            if len(frame) == num_quantizers:
                frames.append(frame)
                frame = []
        else:
            frame = [code] if q == 0 else []

    if not frames:
        raise ValueError(
            f"No complete {num_quantizers}-quantizer codec frame in {len(token_ids)} tokens"
        )

    return [[frames[t][q] for t in range(len(frames))] for q in range(num_quantizers)]


def sanitize_generated_audio_tokens(
    token_ids: Sequence[int],
    prep_cfg: PrepShardConfig,
) -> list[int] | None:
    """Validate and realign raw audio tokens into complete 8-quantizer frames + `</audio>`."""
    try:
        codes = audio_tokens_to_codes(
            token_ids,
            first_unit_id=prep_cfg.first_unit_id,
            last_unit_id=prep_cfg.last_unit_id,
            num_quantizers=prep_cfg.num_quantizers,
            audio_end_token_id=prep_cfg.audio_end_token_id,
        )
    except ValueError:
        return None

    num_frames = len(codes[0])
    if num_frames < prep_cfg.min_audio_frames:
        return None

    max_frames = max(1, (prep_cfg.max_audio_tokens - 1) // prep_cfg.num_quantizers)
    if num_frames > max_frames:
        codes = [row[:max_frames] for row in codes]

    return codes_to_audio_tokens(
        codes,
        first_unit_id=prep_cfg.first_unit_id,
        num_quantizers=prep_cfg.num_quantizers,
        codebook_size=prep_cfg.codebook_size,
        audio_end_token_id=prep_cfg.audio_end_token_id,
        append_end_token=True,
    )


class MimiEncoderProtocol(Protocol):
    """Interface for encoding raw audio waveforms into `[num_quantizers, num_frames]` codes."""

    def encode_waveform(self, waveform: Sequence[float], sample_rate: int) -> list[list[int]]:
        """Encode mono audio samples to discrete Mimi codebook indices."""


class PromptTokenizerProtocol(Protocol):
    """Interface for converting formatted `<text>Speaker: ...<audio>` prompts to token IDs."""

    def encode_prompt(self, speaker_tag: str, transcript: str) -> list[int]:
        """Encode speaker + transcript into model prompt token IDs."""


class MockMimiEncoder:
    """Deterministic CPU mock Mimi encoder for `--dry-run` and unit testing."""

    def __init__(self, prep_cfg: PrepShardConfig) -> None:
        self._cfg = prep_cfg

    def encode_waveform(self, waveform: Sequence[float], sample_rate: int) -> list[list[int]]:
        duration = len(waveform) / float(max(sample_rate, 1))
        num_frames = max(self._cfg.min_audio_frames, round(duration * self._cfg.frame_rate_hz))
        max_frames = max(1, (self._cfg.max_audio_tokens - 1) // self._cfg.num_quantizers)
        num_frames = min(num_frames, max_frames)

        # Deterministic hash seed derived from waveform length + endpoints.
        sig = f"{len(waveform)}:{sample_rate}:{waveform[0] if waveform else 0.0:.4f}"
        seed_val = int.from_bytes(hashlib.blake2b(sig.encode(), digest_size=4).digest(), "little")

        codes: list[list[int]] = []
        for q in range(self._cfg.num_quantizers):
            row = [
                (seed_val + t * 31 + q * 97) % self._cfg.codebook_size for t in range(num_frames)
            ]
            codes.append(row)
        return codes


class MockPromptTokenizer:
    """Deterministic CPU mock prompt tokenizer preserving exact `<text>`/`<audio>` boundary IDs."""

    def __init__(self, prep_cfg: PrepShardConfig) -> None:
        self._audio_start_id = prep_cfg.audio_start_token_id

    def encode_prompt(self, speaker_tag: str, transcript: str) -> list[int]:
        body = f"{speaker_tag}: {' '.join(transcript.split())}".encode()
        body_ids = [100 + b for b in body[:128]]
        return [TEXT_START_TOKEN_ID, *body_ids, self._audio_start_id]


class LiveMimiEncoder:
    """GPU/CPU Mimi encoder loading the exact frozen `codec/` shipped inside `rumik-oss-1`."""

    def __init__(
        self,
        model_id: str,
        prep_cfg: PrepShardConfig,
        target_sample_rate: int = 24000,
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import MimiModel

        self._torch = torch
        self._cfg = prep_cfg
        self._target_sr = target_sample_rate
        self._device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._mimi = (
            MimiModel.from_pretrained(model_id, subfolder="codec", dtype=dtype)
            .eval()
            .to(self._device)
        )

    def encode_waveform(self, waveform: Sequence[float], sample_rate: int) -> list[list[int]]:
        import numpy as np

        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 else -1)
        if sample_rate != self._target_sr:
            import librosa

            arr = librosa.resample(arr, orig_sr=sample_rate, target_sr=self._target_sr)

        tensor = self._torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(
            device=self._device, dtype=self._mimi.dtype
        )
        with self._torch.inference_mode():
            enc = self._mimi.encode(tensor, num_quantizers=self._cfg.num_quantizers)
            codes_t = enc.audio_codes[0, : self._cfg.num_quantizers, :].cpu().tolist()
        return [[int(c) for c in row] for row in codes_t]


class LivePromptTokenizer:
    """Live Hugging Face tokenizer for `rumik-ai/rumik-oss-1`."""

    def __init__(self, model_id: str) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    def encode_prompt(self, speaker_tag: str, transcript: str) -> list[int]:
        prompt = format_rumik_prompt(speaker_tag, transcript)
        encoded = self._tokenizer(prompt, add_special_tokens=False)
        return [int(tid) for tid in encoded["input_ids"]]
