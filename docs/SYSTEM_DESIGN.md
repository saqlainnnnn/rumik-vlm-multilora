# System Design — `rumik-vllm-multilora`

**Status:** Locked (Baseline v1.0 — subject to live checkpoint findings from Phase 0 Gate)  
**Target Model:** `rumik-ai/rumik-oss-1` (3B multilingual Indic TTS)  
**Baseline Comparison:** `Sanyam0605/rumik-oss-1-male` ("Silver" zero-gradient full-weight male checkpoint)

---

## 1. Executive Summary & Core Thesis

Serving multiple custom voices with full-weight checkpoints requires **~6.7 GB of GPU VRAM per voice** (plus isolated KV-cache pools or full-model swaps). **`rumik-vllm-multilora`** demonstrates an open-source, production-grade alternative:

1. **Train** two lightweight (**30–80 MB**) Hindi/Hinglish male voice PEFT LoRA adapters (`male_hi_studio` and `male_hinglish_conv`) on `rumik-oss-1` using `ai4bharat/Rasa` + `ARTPARK-IISc/Vaani` + self-distilled Hinglish replay data.
2. **Serve** base `rumik-oss-1` (built-in voices: *Ira, Aisha, Siya, Zoya*) plus hot-swappable voice LoRAs on a **single GPU** using **vLLM (`--enable-lora`)** paired with a **decoupled, stateful streaming Mimi audio decoder** and Prometheus + Grafana observability.
3. **Benchmark & Compare** multi-tenant concurrency (`C ∈ {1, 4, 8, 16, 32}`) across TTFT, TTFA, per-stream & aggregate decode `tok/s`, RTF, inter-chunk jitter, VRAM, KV-cache saturation, LoRA swap overhead, automated voice quality, and **USD per 1,000 audio minutes** — head-to-head against running separate full-weight checkpoints (`base + Silver`).

---

## 2. Verified Ecosystem Baseline (vs. Phase 0 Gate Verification)

Initial research established the public architecture landscape; **Phase 0 will inspect the live Hugging Face checkpoint directly before any training or serving code hardcodes model internals**:

- **`rumik-ai/rumik-oss-1`:** 3B autoregressive speech LM derived from `CohereLabs/tiny-aya-fire` (`Cohere2ForCausalLM` / `RumikOSSForCausalLM`), predicting flattened 8-codebook Kyutai Mimi audio tokens reconstructed to 24 kHz audio by a frozen Mimi decoder. Includes an expanded vocabulary (~277k tokens including Mimi unit tokens and `<text>`, `<audio>`, `</audio>` delimiters) and a custom ~1M-parameter **`stop_predictor` head** (`LayerNorm → Linear → GELU → Linear`) plus audio-vocab logit masking.
- **vLLM Plugin Surface:** Community out-of-tree vLLM plugins exist for `RumikOSSForCausalLM`, but LoRA compatibility (`SupportsLoRA`) under `--enable-lora` is **unverified until Phase 0**.
- **`Sanyam0605/rumik-oss-1-male` (`Silver`):** Full-weight (~6.7 GB) zero-gradient male voice derivative used as our multi-checkpoint serving and quality baseline.
- **`ai4bharat/Rasa`:** Gated studio-quality 48 kHz expressive Hindi TTS dataset (~23.8h Hindi Male, ~27.1h Hindi Female).
- **`ARTPARK-IISc/Vaani`:** Large-scale spontaneous, multi-speaker, multi-district real-world Indian speech corpus with authentic Hinglish and regional phrasing (variable field acoustics).

---

## 3. Functional Requirements (FR)

### FR-1: Model Inspection & vLLM Compatibility Gate (Phase 0 / 0b)
- Inspect live `rumik-oss-1` `config.json`, tokenizer/vocab layout, audio-codebook token boundaries, delimiters, speaker prompt template, and linear module names directly from the checkpoint.
- Instantiate a tiny random-initialized PEFT adapter targeting attention + MLP linear layers (with `stop_predictor`, `embed_tokens`, and `lm_head` frozen) and verify a live vLLM `--enable-lora` inference pass.
- Emit a deterministic `PASS / NEEDS_PLUGIN / FAIL` report and exact verified `target_modules`.
- **Conditional Phase 0b:** If Phase 0 reports `NEEDS_PLUGIN`, implement and verify a minimal out-of-tree vLLM plugin (`Cohere2ForCausalLM` + `SupportsLoRA` + `stop_predictor` + audio-vocab logit masking) *before* spending any training compute.

### FR-2: Multi-Source Data Pipeline, Audio QC & Self-Replay
- Config-driven ingestion for `ai4bharat/Rasa`, `ARTPARK-IISc/Vaani`, base self-replay synthesis, and synthetic CPU dry-run samples into a canonical typed record schema.
- Automated **Audio QC Gate**: sample rate/mono normalization, duration bounds, SNR/DNSMOS quality scoring, clipping detection, and single-speaker duration thresholding.
- **Anti-forgetting Self-Replay (15–25%):** Sample real Hinglish/Hindi conversational transcripts from Vaani, synthesize clean reference audio using base `rumik-oss-1`, and mix into training so male LoRAs retain Hinglish code-switching, English loanwords, and inline vocalization tags.
- **Pre-committed Adapter 2 Fallback:** Evaluate Vaani male speakers against studio QC + minimum duration (≥1–2h); if none qualify, deterministically build `male_hinglish_conv` from Rasa Male conversational/expressive subsets + Vaani-transcript Hinglish conditioning so Adapter 2 stays studio-clean.
- Hold out a stratified Vaani Hindi/Hinglish transcript split strictly for Phase 3 evaluation.
- Cache pre-tokenized Mimi codec shards to **Hugging Face Hub** (with Colab Google Drive local scratch) to avoid wasting GPU compute re-encoding audio.

### FR-3: Multi-Voice PEFT LoRA Training
- Train two distinct male adapters (`male_hi_studio` and `male_hinglish_conv`) using dedicated speaker conditioning tags per adapter.
- Constrain LoRA rank (`r=16–32`, `alpha=2*r`) strictly to verified attention and MLP projections (**30–80 MB** artifact size).
- **Freeze `stop_predictor`, `embed_tokens`, and `lm_head`** during training to guarantee clean vLLM multi-LoRA SGMV batching and preserve stopping calibration.
- Support resume-safe checkpointing, separate target-speaker vs. Hinglish-replay validation metrics, and automated HF Hub upload via CLI under `src/train/`.

### FR-4: Multi-LoRA Serving & Decoupled Streaming Audio Synthesis
- **vLLM Engine:** Single-GPU OpenAI-compatible server driven by GPU hardware profiles (`configs/hw/*.yaml`), supporting both static `--lora-modules` (steady-state multi-tenant serving) and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True` (cold hot-swap benchmarking).
- **Voice Gateway (FastAPI / Async):**
  - OpenAI-compatible `POST /v1/audio/speech` returning chunked HTTP audio streams (`24 kHz 16-bit PCM` default; optional `WAV`/`Opus`) with configurable `chunk_frames`.
  - `GET /v1/voices` mapping `voice_id → base | lora_adapter`.
  - Streaming `AudioTokenStreamParser` extracting aligned Mimi codebook frames from live vLLM SSE token streams.
  - Bounded async queues and explicit HTTP 429 overload shedding.
- **Decoupled `mimi-worker`:**
  - Separate process/container communicating over local IPC/HTTP with `--device cuda|cpu|mock`, defaulting to a micro-batched CUDA worker (~300–500 MB reserved outside vLLM's `--gpu-memory-utilization`).
  - **Stateful per-stream decoder cache (`session_id` + TTL eviction)** for click-free streaming at 2–4 frame chunks, falling back cleanly to overlap-add windowing if Mimi's streaming API cannot batch heterogeneous states.

### FR-5: Multi-Tenant Load Testing, Quality Eval & `Silver` Comparison
- **4-Matrix Concurrency Suite** across `C ∈ {1, 4, 8, 16, 32}` streams + `chunk_frames` Pareto sweep:
  1. Base-only baseline (0 LoRAs)
  2. Uniform multi-LoRA (base + `male_hi_studio` + `male_hinglish_conv`)
  3. Skewed Zipfian multi-tenant (80% hot / 20% cold + synthetic dummy adapters up to `N=8–16` stressing `max_loras` eviction & warm SGMV vs. cold runtime LoRA swap latency)
  4. Head-to-head vs. `Silver` (`2 × 6.7 GB` checkpoints vs. `1 × base + LoRA`)
- **Systems & Economic Metrics:** TTFT, TTFA, inter-chunk jitter, per-stream & aggregate decode `tok/s`, RTF, peak VRAM, KV-cache saturation %, LoRA swap overhead, error/429 rate, and **USD per 1,000 audio minutes** parameterized by GPU hourly pricing.
- **3-Pillar Automated Quality & Retention Eval** (on held-out Vaani Hinglish + Hindi prompts):
  1. Intelligibility: Whisper / Indic ASR WER & CER
  2. Naturalness: UTMOS / DNSMOS predicted MOS
  3. Identity & Retention: Speaker embedding cosine similarity (target identity + base-voice retention) + side-by-side `.wav` comparison gallery.

### FR-6: Observability, Packaging & Operations
- Prometheus + Grafana stack scraping vLLM `/metrics`, Gateway TTFT/TTFA/jitter histograms, `mimi-worker` decode latency/queue depth, and GPU VRAM via NVML/DCGM exporter.
- `infra/docker-compose.yml` for full single-host orchestration.
- `infra/jarvislabs_bootstrap.sh` with **dual-mode execution**: Docker Compose when available, plus a **bare-metal process-supervisor fallback** for container-backed Jarvislabs VMs without Docker-in-Docker.
- GitHub Actions CI (`ruff`, `mypy`, CPU `pytest`, `--dry-run` checks) and `docs/RUNBOOK.md`.

---

## 4. Non-Functional Requirements (NFR)

| Category | Target / Engineering Contract |
| :--- | :--- |
| **Real-Time Streaming** | Target `RTF < 1.0` per stream under sustainable concurrency; report p50 / p95 / p99 for TTFT, TTFA, and inter-chunk jitter. |
| **VRAM Efficiency** | Base weights loaded once; LoRA adapters strictly **30–80 MB**; bounded KV-cache and Mimi queues prevent OOM crashes under burst load. |
| **Process Isolation** | Mimi waveform decoding must never share the Python event loop/GIL with the Gateway or block vLLM token scheduling. |
| **100% CPU DevEx** | Every module in `src/` passes `pytest` on a memory-constrained CPU machine via mocks and `--dry-run` flags; zero logic in `notebooks/`. |
| **Dependency Hygiene** | Python 3.11+, `pyproject.toml` + `uv` (pip-compatible on Colab/Jarvislabs), strict optional extras: `[dev]`, `[train]`, `[serve]`, `[bench]`. |
| **GPU Portability** | No hardcoded VRAM/GPU assumptions; engine parameters live in `configs/hw/*.yaml` (L4 24 GB, RTX 4090, A100 40/80 GB, H100). |
| **Reproducibility** | Every benchmark writes a self-contained bundle (resolved config, git SHA, hardware telemetry, raw per-request JSONL, summary JSON). |

---

## 5. System Architecture

```text
  OFFLINE PLANE (Colab / Jarvislabs)                                   ARTIFACT STORE (HF Hub + Drive scratch)
  ──────────────────────────────────                                   ───────────────────────────────────────
  ai4bharat/Rasa ──────┐                                               ┌─ Pre-tokenized Mimi Shards + Holdout
  ARTPARK-IISc/Vaani ──┼─▶ [src/data: QC Gate + 15-25% Self-Replay] ───┤
  Base rumik-oss-1 ────┘          │                                    └─ PEFT LoRAs (30-80 MB, stop_predictor frozen)
                                  ▼                                          ├── male_hi_studio/
                           [src/train: PEFT LoRA r=16-32] ───────────────────┴── male_hinglish_conv/

  ONLINE SERVING & OBSERVABILITY PLANE (Single GPU — Docker Compose or Bare-Metal Jarvislabs)
  ───────────────────────────────────────────────────────────────────────────────────────────
  Clients / Load Gen (C = 1..32)
        │  POST /v1/audio/speech (chunked 24kHz PCM/WAV/Opus)
        ▼
  ┌───────────────────────────┐   OpenAI SSE    ┌───────────────────────────────────────┐
  │ Voice Gateway (FastAPI)   │────────────────▶│ vLLM Engine (--enable-lora)           │
  │ - voice_id -> base | lora │◀──audio tokens──│ - RumikOSSForCausalLM (+ our plugin   │
  │ - AudioTokenStreamParser  │                 │   if needed: SupportsLoRA +           │
  │ - TTFT / TTFA / jitter    │                 │   stop_predictor + audio logit mask)  │
  └────────────┬──────────────┘                 └───────────────────┬───────────────────┘
               │ bounded chunk queue (2-4 frames, session_id)       │ /metrics
               ▼                                                    ▼
  ┌───────────────────────────┐  /metrics       ┌───────────────────────────────────────┐
  │ Decoupled mimi-worker     │────────────────▶│ Prometheus ──▶ Grafana Dashboards     │
  │ - Separate CUDA process   │                 │  (+ NVML GPU VRAM / KV-cache / RTF)   │
  │ - Stateful session cache  │                 └───────────────────────────────────────┘
  │ - --device cuda|cpu|mock  │
  └────────────┬──────────────┘
               └──▶ PCM audio chunks back to Gateway ──▶ Client stream
```

---

## 6. Locked Architectural Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Positioning** | Production reference stack + flagship benchmark report | Balances real serving engineering with reproducible publication-grade benchmarks. |
| **vLLM Plugin** | Own minimal `SupportsLoRA` plugin if Phase 0 fails native/community LoRA | Protects against upstream gaps while preserving `stop_predictor` and audio logit masking. |
| **Trainable Scope** | LoRA on attention + MLP only; freeze `stop_predictor`, `embed_tokens`, `lm_head` | Guarantees clean vLLM SGMV batching, keeps adapters 30–80 MB, preserves stopping calibration. |
| **Adapter Lineup** | 2 male LoRAs (`male_hi_studio`, `male_hinglish_conv`) + 4 base voices | Demonstrates true multi-LoRA switching alongside base female voices. |
| **Vaani Strategy** | Multi-role: self-replay transcripts + holdout eval + QC-gated audio w/ fallback | Captures authentic Hinglish diversity without letting field noise corrupt TTS acoustics. |
| **Mimi Isolation** | Dedicated `mimi-worker` process/container (`cuda|cpu|mock`), stateful session cache | Prevents GIL/event-loop blocking and boundary clicks at 2–4 frame chunks. |
| **Streaming API** | OpenAI-compatible chunked HTTP `POST /v1/audio/speech` + `/v1/voices` | Standard client ergonomics and crisp TTFA / inter-chunk jitter instrumentation. |
| **LoRA Loading** | Static `--lora-modules` + runtime hot-swap benchmark mode | Cleanly separates warm SGMV batching overhead from cold adapter load latency. |
| **Artifact Store** | Hugging Face Hub primary + Colab Google Drive local scratch | Keeps 1-command Jarvislabs bootstrap free of Drive auth complexity and saves Colab CCUs. |
| **Jarvislabs Ops** | Dual-mode bootstrap (Docker Compose + bare-metal supervisor fallback) | Handles container-backed Jarvislabs GPU instances where nested Docker is unavailable. |

---

## 7. Failure Modes & Mitigations

1. **Community vLLM plugin lacks `SupportsLoRA`:** Caught immediately by Phase 0 Gate; triggers conditional Phase 0b before any training compute is spent.
2. **Vaani field recordings fail studio SNR/DNSMOS bar:** Audio QC Gate automatically invokes the pre-committed fallback (Rasa Male conversational/expressive subset + Vaani-transcript Hinglish conditioning).
3. **Mimi streaming API cannot batch heterogeneous per-stream states:** `mimi-worker` abstracts decoder execution behind a clean interface with overlap-add windowing as a drop-in fallback.
4. **VRAM / Queue Saturation at `C=32`:** vLLM's `--gpu-memory-utilization` reserves fixed headroom for `mimi-worker`; bounded queues between Gateway and `mimi-worker` shed excess load with HTTP 429 instead of crashing.
5. **No Docker-in-Docker on Jarvislabs VM:** `jarvislabs_bootstrap.sh` detects Docker availability and falls back seamlessly to a bare-metal multi-process supervisor.

---

## 8. Planned Repository Layout

```text
rumik-vllm-multilora/
├── pyproject.toml                   # Python 3.11+, uv-compatible, [dev|train|serve|bench]
├── .github/workflows/ci.yml         # CPU-only ruff + mypy + pytest + --dry-run checks
├── configs/
│   ├── models.yaml                  # Base, Silver, Rasa, Vaani IDs (1-line overridable)
│   ├── hw/                          # GPU profiles (l4_24gb, a100_40gb, a100_80gb, etc.)
│   ├── train/                       # LoRA & replay configs
│   ├── serve/                       # vLLM, Gateway, Mimi worker configs
│   └── bench/                       # Load-test & quality eval configs
├── src/
│   ├── common/                      # Typed schemas, logging, dry-run helpers
│   ├── data/                        # Rasa/Vaani loaders, Audio QC gate, self-replay, Mimi encoder
│   ├── train/                       # PEFT LoRA trainer (frozen stop_predictor/embeds), HF upload
│   ├── serving/                     # vLLM plugin/launcher, token parser, mimi_worker, gateway
│   └── bench/                       # Phase 0 gate, 4-matrix load tester, quality eval, cost model
├── infra/                           # docker-compose, Prometheus, Grafana, jarvislabs_bootstrap.sh
├── notebooks/                       # Thin Colab launchers ONLY (zero business logic)
├── tests/                           # 100% CPU-runnable pytest suite
├── results/                         # Tracked summary JSON/charts (raw runs gitignored)
└── docs/
    ├── SYSTEM_DESIGN.md             # This blueprint
    └── RUNBOOK.md                   # Ops, hot-swap, KV-cache & OOM tuning guide (Phase 4)
```

---

## 9. Gated Phase Plan

- **Phase 0 — Scaffold & vLLM Compatibility Gate** *(Tickets 01–04)*: Repo bootstrap, CPU CI, live checkpoint inspector, vLLM `--enable-lora` dummy-adapter probe, thin Colab gate notebook. **Hard Gate:** paste live Colab output before moving on.
- **Phase 0b — Conditional vLLM LoRA Plugin** *(Ticket 05, only if Phase 0 reports `NEEDS_PLUGIN`)*: Minimal `SupportsLoRA` plugin verified green on Colab before spending training CCUs.
- **Phase 1 — Data Pipeline, Audio QC, Self-Replay & LoRA Training** *(Tickets 06–08)*: Unified Rasa/Vaani ingestion + QC gate, self-replay + HF-cached Mimi shards, PEFT LoRA training for `male_hi_studio` & `male_hinglish_conv`.
- **Phases 2–4 — Serving Stack, Load/Quality Benchmarking & Jarvislabs Packaging**: Ticketed and refined immediately after Phase 1 based on live model & adapter findings.
