# NeurOS Architecture & Engineering Specification (`v0.1` — Locked)

* **Repository:** [`github.com/arkavo-ai/NeurOS`](https://github.com/arkavo-ai/NeurOS)
* **Container Image:** `ghcr.io/arkavo-ai/neuros:latest`
* **Hugging Face Org:** [`https://huggingface.co/Arkavo`](https://huggingface.co/Arkavo) *(Pinned Collection: NeurOS (Raspberry Pi 5))*
* **Target Hardware:** Raspberry Pi 5 (`pi5-64bit`) + optional Raspberry Pi AI HAT+ 2 (Hailo-10H)
* **License:** `MIT OR Apache-2.0` (userspace, verifier, tooling) / `GPL-2.0` (Linux kernel module)

---

## 1. Core Architectural Invariants

Every component in `arkavo-ai/NeurOS` must enforce five non-negotiable invariants:

* **Sealed Generation Coupling (`Gen-N`):** The Linux kernel, PID 1 supervisor, `nisa` verifier, `torg-mask` FSM tables, tokenizer, and model weights (`.gguf` and/or `.hef`) are built, signed, verified, and deployed as one indivisible Generation. Cross-generation mixing (e.g., Kernel Gen-2 running Weights Gen-3) is physically impossible at mount time.
* **Fail-Closed by Construction:** Boot integrity (`dm-verity`), hardware capability checks (GPIO/I2C/PWM/MQTT/CIDR), `gen_digest` matching, and community trace ingestion all fail closed. Unverified op-tokens never execute.
* **Zero Disk Writes During Operation:** Normal execution runs exclusively from immutable storage (`initramfs` + read-only EROFS) and pre-allocated RAM arenas. No desktop environment, no interactive shell (`/bin/sh`), no Python interpreter, and no writable rootfs.
* **One Canonical Binary (`neuros`):** The exact same Rust verifier, capability gate, fuel meter, and shadow decompiler run everywhere via a pluggable HAL:
  * `neuros --hal virtual` — Desktop development, CI, offline trace replay, and H200 RLVR reward scoring.
  * `neuros --hal pi5` — Production PID 1 on Raspberry Pi 5 bound to `/dev/neuro0`.
* **1:1 Deterministic Auditability:** Every compact `nisa` op-token stream deterministically decompiles into a human-readable shadow trace containing only abstract capability slots and numeric bounds—never raw payloads, hostnames, credentials, or camera frames.

---

## 2. System Topology & Hardware Bring-Up

LLM inference stays strictly out of Ring 0 to preserve kernel preemption and avoid FP/NEON context-switch panics. NeurOS uses a split-plane design communicating over a zero-copy `mmap` ring buffer:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  Raspberry Pi 5 (+ Optional AI HAT+ 2)                                  │
│                                                                         │
│  [PID 1: neuros (--hal pi5)]         ◄──►  [AI HAT+ 2 / Hailo-10H NPU]  │
│   • Loaded from dm-verity EROFS             • Dedicated 8 GB LPDDR4X    │
│   • llama.cpp NEON + torg-mask FSM          • HailoRT 5.5.0 (libhailort)│
│   • Local PII scrubber + Parquet outbox     • VLM / Vision / LoRA .hef  │
│                 │                                                       │
│                 │ zero-copy mmap ring (/dev/neuro0)                     │
│                 ▼                                                       │
│  [Ring 0: Linux 6.18 LTS Kernel Tool Fabric]                            │
│   • Boot-locked Hardware Pack capability gate                           │
│   • Static eBPF verifier + ARM64 ROX JIT + deterministic fuel meter     │
│   • RAM-only pinned tool registry (/sys/fs/neuro)                       │
│   • Safe-state GPIO/PWM teardown + volatile_zero scratchpad cleanup     │
└─────────────────────────────────────────────────────────────────────────┘
```

### Mandatory Pi 5 & AI HAT+ 2 Kernel Constraints

* **Kernel Version & Page Size:** Linux 6.18 LTS configured for **4 KB** memory pages. Omit `kernel_2712.img` (16 KB pages) from boot slots and ship `kernel8.img` so the Pi 5 EEPROM bootloader always boots the 4 KB kernel required to avoid `hailo1x_pci` descriptor hangs.
* **Kernel Config Flags:** `CONFIG_BPF_JIT_ALWAYS_ON=y`, `CONFIG_EROFS_FS=y`, `CONFIG_DM_VERITY=y`, `CONFIG_SECURITY_LOCKDOWN_LSM=y`, `CONFIG_RUST=y`.
* **PCIe / HailoRT Rules:** Build HailoRT 5.5.0 (`hailo1x_pci.ko`, firmware, and C++ `libhailort`) against exact target kernel headers. Pass `pcie_aspm=off` in `cmdline.txt` (prevents `-110` vDMA link-drop timeouts) and `options hailo1x_pci force_desc_page_size=4096`.
* **Execution Modes:**
  * **Split-Brain *(Primary for AI HAT+ 2)*:** VLM/vision perception runs on the Hailo-10H (~320 ms TTFT, ~7 W peak); a compact 0.8B–1.2B `Q4_K_M` GGUF model runs on the Pi 5 CPU with `torg-mask` logit masking for zero-syntax-error op-token synthesis (sidestepping HailoRT's lack of a per-token logit callback).
  * **CPU-Only:** Single `Q4_K_M` GGUF model (0.8B–4B depending on Pi 5 RAM) running under `llama.cpp` NEON + `torg-mask`.
  * **Pure HAT *(Future Milestone)*:** Catalog LoRA adapter compiled offline via x86 Hailo DFC 5.x into `.hef` once the `nisa` opcode table stabilizes.

---

## 3. Symmetric A/B Storage & Sealed Generation Layout

To eliminate version skew and support power-loss-safe upgrades, each A/B slot holds a complete, self-contained Generation (boot + EROFS payload). Minimum supported storage is 16 GB (microSD or NVMe).

| Partition | Label | Filesystem | Size | Mount Options | Contents |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `P1` | `boot-meta` | FAT32 | 32 MB | `ro` (except OTA commit) | `autoboot.txt`, NoCloud `user-data` / `network-config` |
| `P2` | `slot-a-boot` | FAT32 | 128 MB | `ro` | Slot A `config.txt`, `cmdline.txt`, `kernel8.img`, DTB, `initramfs` |
| `P3` | `slot-a-gen` | Uncompressed EROFS + `dm-verity` | 6 GB | `ro` (kernel-verified) | Slot A `neuros`, `torg-mask` tables, `nisa` manifest, `.gguf`, `.hef` |
| `P4` | `slot-b-boot` | FAT32 | 128 MB | unmounted (staging) | Slot B boot artifacts for `Gen-N+1` |
| `P5` | `slot-b-gen` | Uncompressed EROFS + `dm-verity` | 6 GB | unmounted (staging) | Slot B sealed payload for `Gen-N+1` |
| `P6` | `state` | ext4 | 128 MB | `rw,noexec,nosuid,nodev` | Selected `pack_id`, device key, Wi-Fi creds, opt-in HF token |

### Why Uncompressed EROFS + `dm-verity`

* **Zero-copy weight loading:** Uncompressed EROFS allows `llama.cpp` to `mmap` `.gguf` files directly from the Linux page cache without CPU decompression overhead or duplicate RAM copies.
* **Cryptographic boot binding:** The `dm-verity` Merkle root hash of `slot-x-gen` (`P3` or `P5`) is hard-baked into the paired `slot-x-boot` (`P2` or `P4`) `initramfs` / `cmdline.txt`. The kernel verifies every 4 KB read and refuses to mount any payload whose Merkle root does not match.

### Pi 5 Bootloader Configuration (`P1:/autoboot.txt`)

```ini
[all]
tryboot_a_b=1
boot_partition=2

[tryboot]
boot_partition=4
```

---

## 4. Install, Provisioning & Unified Atomic OTA

### Initial Installation

* **Imager Catalog URL:** [`https://arkavo-ai.github.io/NeurOS/os_list.json`](https://arkavo-ai.github.io/NeurOS/os_list.json) (Repository JSON V4, `"devices": ["pi5-64bit"]`, `"init_format": "cloudinit-rpi"`). Do not publish placeholder `extract_sha256` values; CI generates `os_list.json` only after stamping a real `.img.xz` GitHub Release asset.
* **Thin Bootstrapper *(Default)*:** A ~150–250 MB `.img.xz` flashes a minimal bootstrapper into Slot A (`P2`). On first boot, it reads NoCloud Wi-Fi + Hardware Pack settings from `P1`, detects `/dev/hailo0` (`pi5-hat2` vs `pi5-cpu`), streams the latest signed `Gen-N` into Slot B (`P4` + `P5`), verifies signatures and hashes, and executes `reboot "0 tryboot"`.
* **Offline Bundled Image *(Optional)*:** Same 6-partition layout with `Gen-N` pre-stamped into Slot A (`P2` + `P3`) for air-gapped deployments.

### Unified Atomic Upgrade Flow (Every Weekly Generation)

1. Running `Gen-N` (Slot A) checks `Arkavo/neuros-gen-latest` for a newer `generation.json` matching its target (`pi5-cpu` or `pi5-hat2`).
2. `neuros` verifies the manifest signature, downloads `boot.img` into `P4` and `gen.erofs` (plus verity hash tree) into `P5`, and verifies `SHA-256` + `verity_root_hash` against the signed manifest.
3. `neuros` triggers `reboot "0 tryboot"`.
4. Slot B (`P4`) boots, mounts `P5` via `dm-verity`, loads weights into RAM / AI HAT+ 2, and executes the active Hardware Pack's deterministic canary suite.
5. **Commit or Auto-Rollback:** On canary pass, `neuros` atomically updates `P1:/autoboot.txt` (`boot_partition=4`, `[tryboot] boot_partition=2`). On kernel panic, PCIe DMA hang, or canary failure, the hardware watchdog reboots the Pi; the Pi 5 bootloader clears `tryboot` automatically and falls straight back to intact `Gen-N` in Slot A.
6. **Future Wire Optimization:** Adding content-addressed chunk sync (Hugging Face Xet / `desync` / RAUC) changes only the download transport into `P5`; the 6-partition layout and `dm-verity` verification remain untouched.

---

## 5. Generation Manifest & Signing Contract (`generation.json`)

Every release under `Arkavo/neuros-gen-N` ships a canonical `generation.json` binding code, kernel, ISA, and weights:

```json
{
  "schema_version": 1,
  "gen_id": "gen-001",
  "target": "pi5-hat2",
  "created_at": "2027-01-05T00:00:00Z",
  "git_commit": "a9db621...",
  "kernel_release": "6.18.4-neuros-4k",
  "isa_hash": "sha256:7f91c2...",
  "gen_digest": "sha256:3c8b19...",
  "artifacts": {
    "boot_img": {
      "path": "pi5-hat2/slot-boot.img",
      "bytes": 134217728,
      "sha256": "..."
    },
    "erofs_img": {
      "path": "pi5-hat2/slot-gen.erofs",
      "bytes": 2415919104,
      "sha256": "...",
      "verity_root_hash": "..."
    },
    "models": [
      { "role": "nisa_synth", "format": "gguf", "file": "neuros-gen-001-q4_k_m.gguf", "sha256": "..." },
      { "role": "hat_perception", "format": "hef", "file": "hat2-vlm-hailo10h.hef", "sha256": "..." }
    ]
  },
  "signature": {
    "algorithm": "ml-dsa-44",
    "key_id": "arkavo-neuros-release-2026",
    "digest_alg": "sha256",
    "sig_b64": "...",
    "tlog_entry": "https://activity.arkavo.org/neuros/gen-001"
  }
}
```

* `gen_digest` is the SHA-256 of the canonicalized manifest body (excluding `signature`) and serves as the primary lineage key in all telemetry traces.
* **Verification:** Devices verify the release signature against pinned release public keys baked into the trusted boot slot (supporting `ml-dsa-44` with optional transparency-log inclusion verification via `arkavo-org/activity`) before writing to an inactive slot.

---

## 6. `nisa` Execution Fabric & Hardware Packs

### 32-Bit Packed Instruction Word (`docs/nisa-spec.md`)

```text
 31      24 23    18 17    12 11     6 5      0
+----------+--------+--------+--------+--------+
|  opcode  |  dst   | src_a  | src_b  |  imm6  |
+----------+--------+--------+--------+--------+
   8 bits    6 bits   6 bits   6 bits   6 bits
```

* **Constrained Generation:** PID 1 integrates `arkavo-ai/torg` (`torg-mask` / `Builder::valid_next_tokens()`) directly into the `llama.cpp` sampler callback. Sampled token IDs map 1:1 to `u32` `nisa` words with zero UTF-8 parsing.
* **Static Verification Rules:**
  * Registers strictly bounded to `R0..R15`.
  * Total control flow only: bounded forward branches and fixed-bound `LOOP_TAKE imm6` (no unbounded loops, no recursion).
  * Every I/O opcode (`I2C_READ`, `PWM_SET`, `GPIO_WRITE`, `MQTT_SUB`, `MQTT_PUB`, `HAT_DETECT`) references an abstract capability slot (`0..15`), never a raw pin, address, or IP. Unbound slots reject with `ERR_CAP_DENIED`.
  * Total execution bounded by `budget.max_fuel`, `budget.heap_bytes`, and `budget.wall_ms`.
* **Runtime Cleanup:** Ephemeral scratchpads are wiped with `volatile_zero` on exit; any faulted actuator tool triggers deterministic safe-state reset (`safe_default_duty`, `safe_default_level`) in Ring 0.
* **Starter Hardware Packs (`packs/`):**
  * `packs/env-i2c-v1` — I2C (`0x76`/`0x77`/`0x44`) + PWM fan pin (`safe_default_duty = 35`).
  * `packs/lan-mqtt-v1` — LAN-only MQTT sub/pub scoped to RFC1918 CIDRs and `neuros/` prefixes.
  * `packs/hat2-vision-v1` — Hailo-10H detector (`emit_raw_frames = false`) + GPIO pins (`safe_default_level = 0`).

---

## 7. Community RLVR Flywheel & Hugging Face Pipeline

### Provisioned Hub Assets ([`https://huggingface.co/Arkavo`](https://huggingface.co/Arkavo))

| Asset | Handle | Visibility | Role |
| :--- | :--- | :--- | :--- |
| Pinned Collection | `NeurOS (Raspberry Pi 5)` | Public | Top-of-org landing index (Space → Model → Dataset) |
| Inspector Space | `Arkavo/neuros-inspector` | Public (`cpu-basic`, Gradio) | Live shadow-trace browser, Gen-N progress bar, efficiency leaderboard |
| Model Releases | `Arkavo/neuros-gen-N` | Public | Sealed Generation manifests, GGUF, `.hef`, and eval cards |
| Curated Dataset | `Arkavo/neuros-traces` | Public | Weekly replayed Parquet splits (`gen-000`, `gen-001`, ...) |
| Staging Bucket | `hf://buckets/Arkavo/neuros-traces-staging` | Private | Raw Xet-deduplicated incoming batches |
| Training Bucket | `hf://buckets/Arkavo/neuros-h200-runs` | Private | H200 checkpoints, replay logs, mined bytecode motifs |

> **Admin checklist:** Place all five `neuros-*` assets and the Collection inside a dedicated `neuros` Resource Group in `Arkavo` org settings with a monthly compute spend cap. Never add external contributors as `Arkavo` org members.

### Locked `v0.1` Trace Parquet Schema

Scrubbed on-device prior to upload; raw payloads, IPs, SSIDs, and camera frames are prohibited:

| Column | Arrow Type | Rule |
| :--- | :--- | :--- |
| `episode_id` | `string` (UUIDv7) | Deduplicated on ingest |
| `gen_digest` | `string` | Exact Generation lineage (`sha256:...`) |
| `isa_hash` | `string` | Active opcode table digest |
| `hardware_pack` | `string` | Pack ID enum (`env-i2c-v1`, `lan-mqtt-v1`, `hat2-vision-v1`) |
| `goal_tag` | `string` | Sanitized intent slug / prompt |
| `caps_granted` | `list<string>` | Abstracted capability classes (`i2c:slot0`, `pwm:slot1`) |
| `state_schema` | `string` | JSON schema + numeric bounds/samples |
| `op_tokens` | `list<uint32>` | Raw `nisa` instruction words |
| `shadow_trace` | `string` | 1:1 deterministic decompilation |
| `verifier_code` | `string` | `OK`, `ERR_CAP_DENIED`, `ERR_INVALID_REG`, `ERR_FUEL`, etc. |
| `fuel_used` | `uint32` | Deterministic instruction count |
| `user_outcome` | `int8` | `+1` / `-1` / `0` (advisory only; discarded during replay) |

### Anti-Poisoning Ingestion Gate & H200 Async GRPO Loop

* **Untrusted Replay:** Pull candidate traces from community PRs (`<user>/neuros-traces`) and `neuros-traces-staging`. Discard `user_outcome` and `verifier_code`, strip PII again defensively, cap per-contributor episode weight per generation, filter repetitive prompt-poisoning clusters, and replay every `op_tokens` stream through `neuros --hal virtual` in an offline container.
* **RLVR Training (`hf jobs run --flavor h200x2`):** Split 2× H200 into GPU 0 (`vLLM` rollouts) and GPU 1 (`TRL` async GRPO + PyO3 `neuros` verifier reward hook). Maintain a 30–40% golden synthetic anchor mix to prevent model collapse.
* **Composite Reward Function:**

  $$R = R_{\text{verify}} + R_{\text{task}} - \mathbf{1}[R_{\text{task}} = 1.0]\cdot(\alpha \cdot |\text{op\_tokens}| + \beta \cdot \text{fuel\_used})$$

  * $R_{\text{verify}}$: `-2.0` on `ERR_CAP_DENIED`, `-1.0` on other verifier errors, `+0.2` on clean pass.
  * $R_{\text{task}}$: `+1.0` only when passing both nominal and fault-injected fixtures.
  * Token/fuel penalties ($-\alpha$, $-\beta$) apply only when $R_{\text{task}} = 1.0$.
* **ISA Co-Evolution:** Mine frequent 4–6 op passing motifs after each generation. Proposed new fused Ring-0 primitives open as PRs requiring automated formal checks and human maintainer sign-off before bumping `isa_hash`.
* **Release Gate:** Zero capability bypasses on the held-out adversarial suite before sealing `Gen-N+1` EROFS + `generation.json`.

---

## 8. Repository Structure & Mandatory CI Gates

```text
NeurOS/
├── Cargo.toml                  # Workspace / canonical `neuros` crate (MIT OR Apache-2.0)
├── Cargo.lock
├── Dockerfile                  # Builds ghcr.io/arkavo-ai/neuros:latest (--locked)
├── LICENSE-MIT
├── LICENSE-APACHE
├── CONTRIBUTING.md
├── docs/
│   ├── ARCHITECTURE.md         # This specification
│   └── nisa-spec.md            # Packed 32-bit ISA & shadow decompiler spec
├── packs/
│   ├── env-i2c-v1/             # Hardware Pack manifests & fixtures
│   ├── lan-mqtt-v1/
│   └── hat2-vision-v1/
├── crates/                     # Verifier, virtual HAL, shadow decompiler, PyO3 reward bindings
├── kernel/                     # GPL-2.0 neuro.ko (mmap ring, kfuncs, cap gate) [M2]
├── image/                      # Buildroot/rpi-image-gen 6-partition A/B + EROFS scripts [M2]
├── rlvr/                       # Ingestion gate, Parquet schema check, H200 GRPO job scripts [M3]
└── .github/workflows/
    └── publish-neuros.yml      # Offline test, strict clippy gate & GHCR image publish
```

Mandatory Rust CI Checks (all PRs must pass before merge):

```bash
cargo test --offline
cargo clippy --locked -- -D warnings
```

---

## 9. Immediate Engineering Backlog

* **M0 — Close Public Repo Gaps & Make the Inspector Live *(Now)***
  * Commit `LICENSE-MIT`, `LICENSE-APACHE`, `CONTRIBUTING.md`, `docs/ARCHITECTURE.md`, `docs/nisa-spec.md`, `packs/`, `Cargo.toml`, `crates/`, `Dockerfile`, and `.github/workflows/publish-neuros.yml`.
  * Update `README.md` to reference `ghcr.io/arkavo-ai/neuros:latest` and mark [`https://arkavo-ai.github.io/NeurOS/os_list.json`](https://arkavo-ai.github.io/NeurOS/os_list.json) as pending the first Gen-0 release.
  * Flip GHCR package `arkavo-ai/neuros` visibility to Public after first workflow push.
  * Seed `Arkavo/neuros-traces` with 50 deterministic `v0.1` Parquet episodes and wire `Arkavo/neuros-inspector` (Gradio + DuckDB) to display live shadow traces, Gen-1 progress, and token/fuel leaderboards.
* **M1 — Virtual Execution, `torg-mask` Integration & PyO3 Verifier**
  * Parse Hardware Pack manifests dynamically in `neuros` and implement deterministic virtual hardware fixtures (nominal + fault injection) for all 3 starter packs.
  * Wire `arkavo-ai/torg` (`torg-mask` / `valid_next_tokens()`) to map `nisa` opcodes cleanly onto a stock Gen-0 GGUF model.
  * Expose `verify_and_score()` via PyO3 for H200 TRL async GRPO rollouts.
* **M2 — Pi 5 Sealed Generation Image (Gen-0)**
  * Build Linux 6.18 LTS (4 KB `kernel8.img`, `pcie_aspm=off`, `hailo1x_pci.ko` 5.5.0, `CONFIG_EROFS_FS`, `CONFIG_DM_VERITY`, `CONFIG_BPF_JIT_ALWAYS_ON`).
  * Implement `nisa`-to-eBPF lowering + `neuro.ko` capability gate and `tryboot` A/B updater.
  * Stamp the 6-partition thin bootstrapper `.img.xz`, sign `generation.json`, and publish [`https://arkavo-ai.github.io/NeurOS/os_list.json`](https://arkavo-ai.github.io/NeurOS/os_list.json) via GitHub Pages.
* **M3 — First Community H200 RLVR Generation (`Gen-0 → Gen-1`)**
  * Stand up the offline anti-poisoning replay script (`neuros-traces-staging` → `neuros-traces`).
  * Execute the first `h200x2` async GRPO run on Hugging Face Jobs, publish the `Gen-0` vs. `Gen-1` scorecard on `Arkavo/neuros-inspector`, and ship the first atomic A/B Generation upgrade to live Pis.
