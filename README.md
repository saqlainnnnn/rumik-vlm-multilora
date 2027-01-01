# `rumik-vllm-multilora`

Production-grade **Multi-LoRA Voice Inference & Benchmarking** for [`rumik-ai/rumik-oss-1`](https://huggingface.co/rumik-ai/rumik-oss-1).

Instead of hosting a separate **~6.7 GB checkpoint per voice**, this repository trains lightweight (**30–80 MB**) Hindi/Hinglish male voice PEFT LoRA adapters and serves them alongside base `rumik-oss-1` on a **single GPU** using **vLLM (`--enable-lora`)** and a **decoupled streaming Mimi audio decoder** — benchmarked head-to-head against the full-weight `Silver` male voice checkpoint.

## Key Capabilities

- **Single-GPU Multi-Tenant Voice Serving:** Base `rumik-oss-1` (*Ira, Aisha, Siya, Zoya*) + hot-swappable male voice LoRAs (`male_hi_studio`, `male_hinglish_conv`) over an OpenAI-compatible streaming `POST /v1/audio/speech` API.
- **Decoupled Streaming Mimi Decoder:** Isolated `mimi-worker` with stateful per-stream decoding (`--device cuda|cpu|mock`) so waveform synthesis never blocks vLLM scheduling.
- **Anti-Forgetting Data Pipeline:** Studio Hindi speech (`ai4bharat/Rasa`) + real-world Hinglish self-replay & evaluation prompts (`ARTPARK-IISc/Vaani`) behind an automated Audio QC Gate.
- **Full Inference & Unit-Economics Benchmarking:** Concurrency sweeps (`1 → 32` streams) measuring **TTFT, TTFA, per-stream & aggregate decode `tok/s`, RTF, jitter, VRAM, KV-cache %, warm vs. cold LoRA swap latency, voice quality (WER/CER, MOS, speaker similarity), and USD per 1,000 audio minutes**.
- **CPU-First Local Engineering:** Every module in `src/` is typed, CLI-driven, and testable locally on CPU via `pytest` and `--dry-run`. Notebooks in `notebooks/` are thin Colab launchers only.

## Architecture & Roadmap

See the full locked blueprint in **[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md)**.

| Phase | Milestone | Status |
| :--- | :--- | :--- |
| **Phase 0** | Repo Scaffold, Checkpoint Inspector & vLLM `--enable-lora` Compatibility Gate | Next |
| **Phase 0b** | *(Conditional)* Minimal `SupportsLoRA` vLLM Plugin if Phase 0 returns `NEEDS_PLUGIN` | Gated |
| **Phase 1** | Rasa + Vaani Ingestion, Audio QC Gate, Hinglish Self-Replay & PEFT LoRA Training | Gated |
| **Phase 2–4** | Multi-LoRA Serving Stack, Prometheus/Grafana, Load & `Silver` Eval, Jarvislabs Runbook | Planned after Phase 1 |

## Local Development Philosophy

- **Python 3.11+** with lean optional extras in `pyproject.toml` (`[dev]`, `[train]`, `[serve]`, `[bench]`).
- **Zero fabricated model internals:** Exact architecture, vocab/codebook offsets, and LoRA targets are verified directly against live checkpoints in Phase 0.
- **GPU compute discipline:** Validate every pipeline locally with `--dry-run` and `pytest` before launching Colab or Jarvislabs runs.
