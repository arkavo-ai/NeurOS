# NeurOS

**A self-evolving, RAM-native edge AI operating system for Raspberry Pi 5.**

**Hugging Face:** [`huggingface.co/Arkavo`](https://huggingface.co/Arkavo) → [**NeurOS (Raspberry Pi 5) Collection**](https://huggingface.co/collections/Arkavo/neuros-raspberry-pi-5-6b3475e3d587dcc5107f998a) ([`Arkavo/neuros-gen-0`](https://huggingface.co/Arkavo/neuros-gen-0) · [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) · [`Arkavo/neuros-inspector`](https://huggingface.co/spaces/Arkavo/neuros-inspector))

NeurOS replaces shell scripts, Python runtimes, and desktop bloat with a kernel-verified, token-level tool fabric. Instead of asking a local LLM to write slow text code onto a microSD card, NeurOS streams compact machine op-tokens straight into RAM, verifies them fail-closed in the Linux kernel, and executes them as native ARM64 hardware reflexes—then improves every week via a community RLVR training loop on Hugging Face H200s.

> **What NeurOS is *not*:** NeurOS is **not** a desktop Ubuntu/Debian remix with a local chatbot wired into `bash`, and it is **not** an app wrapper around Ollama. There is no desktop environment, no interactive shell, no Python interpreter, and no writable root filesystem during normal operation.

---

## Why NeurOS Exists

Running agentic workflows on a Raspberry Pi 5 today hits three walls:

1. **Token & I/O latency:** Generating 150 tokens of Python or JSON tool code on a memory-bandwidth-bound Pi burns 10–20 seconds and wears out flash storage.
2. **Ambient authority:** Giving a local 1B–4B model access to `bash` or raw GPIO/network sockets turns prompt injection into physical hardware risk.
3. **Static models:** Your Pi's local model never learns from the edge cases it fails on.

NeurOS solves all three by turning tool synthesis into an **OS primitive**:

* **Neuralese-to-RAM Execution:** The model emits compact op-tokens (`8–20` tokens per tool) directly into a pre-allocated RAM buffer—no UTF-8 parsing, no temp files, no subprocesses. The zero-parser, deterministic state-machine logit-masking pattern is already implemented in open Rust code in [`arkavo-ai/torg`](https://github.com/arkavo-ai/torg) (`torg-mask` and `Builder::valid_next_tokens()`).
* **Kernel-Enforced Safety (Fail-Closed):** Op-tokens lower directly into Linux eBPF bytecode, pass the kernel's static verifier (proving termination, register typing, and bounds), and JIT-compile to read-only-executable (`ROX`) ARM64 instructions. Allowed GPIO pins, I2C addresses, and LAN CIDRs are **boot-locked** in the signed hardware manifest.
* **1:1 Auditable Shadow Traces:** Even though the model synthesizes compact op-tokens, every verified tool deterministically decompiles into a human-readable execution trace for live inspection and logging.
* **Sub-Millisecond Sleep-Mode Reflexes:** Once a tool is pinned in RAM, the LLM can sleep while the kernel runs the compiled hardware reflex in microseconds—waking PID 1 only on real sensor anomalies.

---

## Architecture (Split-Plane, Zero Disk Writes)

```text
┌───────────────────────────────────────────────────────────────────────┐
│  Raspberry Pi 5 (+ Optional AI HAT+ 2)                                │
│                                                                       │
│  [PID 1: Rust Neural Supervisor]   ◄──►  [AI HAT+ 2 / Hailo-10H NPU]  │
│   • Runs from immutable initramfs         • Dedicated 8 GB LPDDR4X    │
│   • Logit-masked op-token sampler         • ~320 ms TTFT, ~7 W peak   │
│   • Local PII scrubber & Parquet outbox   • VLM / Vision / LoRA .hef  │
│                │                                                      │
│                │ zero-copy mmap ring (/dev/neuro0)                    │
│                ▼                                                      │
│  [Ring 0: Linux 6.18 LTS Kernel Tool Fabric]                          │
│   • Boot-locked Hardware Pack capability gate (GPIO/I2C/MQTT/CIDR)    │
│   • Static eBPF verifier + ARM64 ROX JIT + deterministic fuel meter   │
│   • RAM-only pinned tool registry (/sys/fs/neuro)                     │
│   • Deterministic safe-state hardware teardown + volatile_zero        │
└───────────────────────────────────────────────────────────────────────┘
```

---

## Supported Hardware & Modes

| Target | Configuration | Best For |
| :--- | :--- | :--- |
| **Raspberry Pi 5 + AI HAT+ 2** *(Primary)* | 4 KB page Linux 6.18 LTS, `pcie_aspm=off`, HailoRT 5.5.0. Runs **Split-Brain** (VLM/vision on HAT + fast logit-masked op-token synthesis on Pi CPU) or **Pure HAT** (LoRA `.hef`). | Autonomous camera/sensor reflexes with ~7 W efficiency and zero host-RAM contention. |
| **Raspberry Pi 5 (4 / 8 / 16 GB)** | CPU-only ARM NEON `llama.cpp` runtime locked in RAM. | Zero-HAT sensor monitoring, MQTT bridges, and GPIO automation. |
| **Desktop / CI Virtual HAL (`--hal virtual`)** | `docker run --rm ghcr.io/arkavo-ai/neuros:latest` running the canonical Rust verifier, `torg-mask` FSM, and virtual Pi 5 hardware fixtures. | Testing Hardware Packs, reproducing failures, and running offline trace replay without a Pi. |

---

## Quick Start

### 1. Run Now (Virtual HAL Container — No Pi Required)

`neuros` is one canonical binary with a pluggable hardware backend (`--hal virtual` by default on desktop/CI/H200, `--hal pi5` on Raspberry Pi 5 hardware):

```bash
# Run all starter Hardware Pack fixtures through the fail-closed static verifier
docker run --rm ghcr.io/arkavo-ai/neuros:latest --hal virtual run --all

# Inspect boot-locked Hardware Packs or watch zero-parser logit masking (torg-mask FSM)
docker run --rm ghcr.io/arkavo-ai/neuros:latest list-packs
docker run --rm ghcr.io/arkavo-ai/neuros:latest --hal virtual mask-demo --pack env-i2c-v1
```

Or build from source with Rust:

```bash
cargo test --workspace
cargo run -p neuros -- --hal virtual run --all
```

### 2. Raspberry Pi 5 Flash *(Gen-0 Image Pending First Release)*

Once the first Gen-0 `.img.xz` release asset lands on [GitHub Releases](https://github.com/arkavo-ai/NeurOS/releases), one-URL flashing via **Raspberry Pi Imager 2.0.6+** will be served via GitHub Pages (Repository JSON V4):

1. Open **Raspberry Pi Imager 2.0.6+**.
2. Go to **App Options → Content Repository → Use custom URL** and paste *(pending first Gen-0 image release)*:
   ```text
   https://arkavo-ai.github.io/NeurOS/os_list.json
   ```
3. Select **Raspberry Pi 5** and pick either **NeurOS Gen-0 (Pi 5 + AI HAT+ 2)** or **NeurOS Gen-0 (Pi 5 CPU-Only)**.
4. Use Imager's built-in customization screen to set Wi-Fi and drop in your chosen **Hardware Pack** (`env-i2c-v1`, `lan-mqtt-v1`, or `hat2-vision-v1`) via `NoCloud` `cloud-init`.
5. Boot the Pi. Watch live 1:1 decompiled shadow traces over UART or the local read-only status dashboard.

---

## The Weekly H200 Community RLVR Flywheel

NeurOS improves automatically through **Reinforcement Learning with Verifiable Rewards (RLVR)** rather than human chat ratings:

1. **Stump the OS on your Pi:** Run your local Hardware Pack. When Gen-N fails a task or burns excessive fuel, opt in to upload the locally scrubbed Parquet trace to your personal Hugging Face dataset (`<user>/neuros-traces`) and register it via Hub PR on [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) (or via the scoped ingestion pipeline).
2. **Offline Deterministic Replay:** Every community upload is treated as untrusted. Our ingestion pipeline stages raw batches privately, strips self-reported flags, caps per-contributor weight, filters prompt-poisoning clusters, and replays every token stream inside an isolated NeurOS verifier container before publishing curated Parquet releases to [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces).
3. **Weekend Dual-H200 Async GRPO Run:** Verified failures + synthetic edge-case fixtures + a 35% golden anchor mix train `Gen N+1` (`Arkavo/neuros-gen-1`, ...) on Hugging Face Jobs (2× H200), directly rewarded by verifier pass rate, task accuracy, token compactness, and fuel efficiency.
4. **ISA Co-Evolution:** Recurring 4-to-6-op bytecode motifs discovered across community Pis are proposed as new fused Ring-0 kernel primitives (subject to human security review).
5. **Signed A/B Rollout:** Every release publishes a public `Gen N` vs. `Gen N+1` evaluation card, locks weights to `isa_hash`, and stages into your Pi's inactive A/B boot slot with hardware watchdog rollback.

---

## Privacy & Security Guarantees

* **Opt-in only, scrubbed on-device:** Traces contain abstracted capability slots (`mqtt:topic0`, `i2c:slot0`), schema bounds, raw op-tokens, and fuel counts—never Wi-Fi credentials, private IPs, raw payloads, or camera frames.
* **Zero ambient execution:** Unverified tokens never execute; unauthorized pin or subnet references fail closed before JIT compilation.
* **Explicit memory cleanup:** Ephemeral tool scratchpads are zeroized on exit, and faulted hardware tools reset owned GPIO/PWM pins to safe defaults.

---

## Community & Links

* **Hugging Face Org & Pinned Collection:** [`huggingface.co/Arkavo`](https://huggingface.co/Arkavo) → [**NeurOS (Raspberry Pi 5)**](https://huggingface.co/collections/Arkavo/neuros-raspberry-pi-5-6b3475e3d587dcc5107f998a)
* **Models, Curated Traces & Live Inspector:** [`Arkavo/neuros-gen-0`](https://huggingface.co/Arkavo/neuros-gen-0) · [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) · [`Arkavo/neuros-inspector`](https://huggingface.co/spaces/Arkavo/neuros-inspector)
* **Zero-Parser Logit Masking (Inspectable Rust Code):** [`arkavo-ai/torg`](https://github.com/arkavo-ai/torg) (`torg-mask` / `valid_next_tokens()`)
* **Architecture, Hardware Pack Specs & RFCs:** [`./docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md), [`./docs/nisa-spec.md`](./docs/nisa-spec.md), and `./packs/`
* **Contribute a Hardware Pack or Challenge Fixture:** See [`CONTRIBUTING.md`](./CONTRIBUTING.md)
* **License:** [`MIT`](./LICENSE-MIT) / [`Apache-2.0`](./LICENSE-APACHE) (userspace & verifier), GPL-2.0 (kernel module)
