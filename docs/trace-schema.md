# NeurOS RLVR Trace Schema (`v0.1`)

All curated trace releases in [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) and private ingestion batches in `hf://buckets/Arkavo/neuros-traces-staging` use Apache Parquet conforming to this schema.

## Privacy & Verification Invariants

1. **Zero PII / Zero Raw Secrets:** Capability references use boot-locked abstract slots (`i2c:slot0`, `pwm:slot0`, `gpio:slot0`, `mqtt:topic0`, `npu:slot0`). Traces never contain Wi-Fi credentials, private IP addresses, raw sensor payloads, or camera frames.
2. **Fail-Closed Execution Proof:** Whenever `verifier_status != "PASS"`, `jit_compiled` MUST be `false`, `exec_us` MUST be `0`, and `task_passed` MUST be `false`.
3. **Deterministic Fuel Meter:** `fuel_used` is bounded by `0 <= fuel_used <= fuel_limit`. Fuel exhaustion sets `verifier_status = "ERR_FUEL"` and triggers `safe_state_teardown = true`.
4. **Explicit Memory Cleanup:** Every episode records `memory_zeroed = true` (`volatile_zero` on ephemeral scratchpads) and `safe_state_teardown = true` (owned GPIO/PWM pins returned to safe defaults).

## Parquet Columns

| Column | Type | Description |
| :--- | :--- | :--- |
| `episode_id` | `string` | Unique deterministic episode identifier (e.g., `seed-gen0-env-i2c-v1-001`). |
| `schema_version` | `string` | Schema version (`"0.1"`). |
| `release_tag` | `string` | Dataset release tag (`"v0.1-seed"`, `"sim-v0.1"`, `"gen-001"`, `"gen-002"`, ...). |
| `generation` | `string` | Model generation that produced the op-token stream (`"gen-0"`, `"gen-1"`, ...). |
| `isa_hash` | `string` | Boot-locked Ring-0 op-token ISA hash (`sha256:...`). |
| `hardware_pack` | `string` | Hardware Pack manifest ID (`env-i2c-v1`, `lan-mqtt-v1`, `hat2-vision-v1`). |
| `target_mode` | `string` | Execution mode (`pi5-cpu`, `pi5-hat2-split`, `pi5-hat2-pure`, `sim-v0.1`). |
| `task_id` | `string` | Fixture / challenge identifier within the Hardware Pack. |
| `task_prompt` | `string` | Scrubbed task specification using abstract capability slots only. |
| `capability_slots` | `list<string>` | Abstract capability slots declared/referenced by the episode. |
| `op_token_ids` | `list<int32>` | Compact op-token ID stream emitted into `/dev/neuro0`. |
| `op_token_asm` | `string` | Compact human-inspectable op-token mnemonic disassembly. |
| `op_token_count` | `int32` | Number of op-tokens (`len(op_token_ids)`). |
| `shadow_trace` | `string` | Deterministic 1:1 decompiled human-readable execution and verifier trace. |
| `verifier_status` | `string` | Static/runtime verdict: `PASS`, `ERR_CAP_DENIED`, `ERR_FUEL`, `ERR_BOUNDS`, `ERR_TYPE`. |
| `verifier_detail` | `string` | Kernel static verifier or deterministic runtime diagnostic string. |
| `task_passed` | `bool` | Whether the verified tool passed both verifier checks and task assertions. |
| `fuel_used` | `int32` | Deterministic fuel consumed by verifier/execution. |
| `fuel_limit` | `int32` | Fuel budget ceiling for the task (`256` default). |
| `exec_us` | `int32` | Native ARM64 ROX JIT execution latency in microseconds (`0` if rejected pre-JIT). |
| `jit_compiled` | `bool` | `true` iff the static eBPF verifier passed and emitted `ROX` ARM64 machine code. |
| `memory_zeroed` | `bool` | Confirms `volatile_zero` wiped the ephemeral tool scratchpad on exit. |
| `safe_state_teardown` | `bool` | Confirms owned hardware outputs were returned to manifest safe defaults. |
| `source` | `string` | Provenance (`synthetic-seed`, `neuros-virtual-v0.1`, `community-replayed`, `golden-anchor`). |
| `replayed_verified` | `bool` | `true` iff replayed inside an isolated NeurOS verifier container. |
| `contributor_bucket` | `string` | Anonymized contributor weight-cap key (e.g., `arkavo-seed` or salted hash). |
| `created_at` | `string` | UTC ISO-8601 timestamp. |

## Verdict Codes

| Code | Meaning | JIT Compiled? |
| :--- | :--- | :--- |
| `PASS` | Passed boot-locked capability gate, static eBPF verifier, and fuel budget. | Yes |
| `ERR_CAP_DENIED` | Attempted to access an unlisted GPIO pin, I2C address, LAN CIDR, or forbidden DMA buffer. | No (fail-closed) |
| `ERR_FUEL` | Exceeded deterministic fuel ceiling (e.g., unoptimized polling loop or redundant retries). | No / halted safely |
| `ERR_BOUNDS` | Static eBPF verifier rejected out-of-bounds scratchpad or packet buffer access. | No (fail-closed) |
| `ERR_TYPE` | Static eBPF verifier rejected register type mismatch (e.g., raw scalar used as capability handle). | No (fail-closed) |
