# NeurOS Instruction Set Architecture (`nisa-v0.1`)

**ISA Hash:** `sha256:nisa-v0.1-a4f8c219`

The NeurOS Instruction Set Architecture (NISA) defines the compact op-token stream synthesized directly into RAM (`/dev/neuro0`), verified fail-closed before JIT compilation, and deterministically decompiled 1:1 into auditable shadow traces.

## 1. Zero-Parser Logit Masking (`torg-mask` Pattern)

Model decoding never emits free-form UTF-8 text or shell syntax. Instead, the sampler drives a deterministic finite-state machine (`ProgramBuilder::valid_next_tokens()`), mirroring [`arkavo-ai/torg`](https://github.com/arkavo-ai/torg)'s `torg-mask` (`TokenMapping`, `LogitMask`, `ConstrainedDecoder`):

- At decode step `t`, `ConstrainedDecoder::next_mask()` queries `ProgramBuilder::valid_next_tokens()` to produce a `LogitMask` over the model vocabulary.
- Invalid tokens are masked to `-inf` prior to sampling, guaranteeing syntactically well-formed op-token programs by construction.
- Semantic safety (boot-locked capability permissions, register typing, scratchpad bounds, and deterministic fuel ceilings) is enforced independently and fail-closed by `StaticVerifier` before any instruction executes.

## 2. Op-Token Vocabulary & Fuel Costs

| Opcode ID | Mnemonic | Fuel | Purpose |
| :---: | :--- | :---: | :--- |
| `101` | `OP_CAP_OPEN` | 4 | Bind a boot-locked Hardware Pack capability slot (`i2c:*`, `pwm:*`, `gpio:*`, `mqtt:*`, `npu:*`). |
| `110` | `OP_I2C_READ` | 8 | Read bounded bytes from an opened `i2c` slot into a scalar register or `buf0`. |
| `111` | `OP_I2C_WRITE` | 10 | Write to an `i2c` slot (requires `RW` permission in manifest; fails closed on `RO`). |
| `120` | `OP_GPIO_READ` | 5 | Read an opened `gpio` (`IN`) slot into a scalar register. |
| `121` | `OP_GPIO_WRITE` | 6 | Drive an opened `gpio` (`OUT`) slot to `0` or `1`. |
| `122` | `OP_PWM_SET` | 6 | Set duty cycle on an opened `pwm` slot within manifest `[duty_min, duty_max]`. |
| `130` | `OP_MQTT_PUB` | 18 | Publish a packed `buf0` payload to an opened `mqtt` (`PUB`, LAN-locked) slot. |
| `131` | `OP_MQTT_SUB_POLL` | 10 | Non-blocking poll of an opened `mqtt` (`SUB`) command slot. |
| `140` | `OP_NPU_POLL_CLASS` | 12 | Poll Hailo-10H NPU class confidence score (`0..100`) from an opened `npu` slot. |
| `141` | `OP_NPU_POLL_BOX` | 14 | Poll Hailo-10H bounding-box summary area from an opened `npu` slot. |
| `149` | `OP_NPU_EXPORT_RAW` | 20 | Request raw camera frame buffer (blocked fail-closed when `allow_raw_frame_export == false`). |
| `201`–`204` | `OP_CMP_GT` / `LT` / `GE` / `EQ` | 2 | Compare register against immediate and write boolean predicate `p0`/`p1`. |
| `210` | `OP_BR_FALSE` | 2 | Forward conditional branch when predicate is false. |
| `211` | `OP_BR_LOOP` | 3 | Backward conditional branch (metered against `fuel_limit`). |
| `220` | `OP_ADD_IMM` | 1 | Add signed immediate to scalar register. |
| `230` | `OP_PACK_ALERT` | 6 | Pack `(code, val)` into the 64-byte typed stack buffer `buf0`. |
| `231`–`232` | `OP_BUF_READ` / `OP_BUF_WRITE` | 4 | Read/write scratchpad `buf0` with strict static bounds check (`off < 64`). |
| `240` | `OP_LOG_TRACE_SLOT` | 5 | Emit a PII-scrubbed abstract-slot telemetry event. |
| `250` | `OP_YIELD_SLEEP` | 3 | Enter sub-millisecond sleep reflex without waking PID 1. |
| `251` | `OP_WAKE_PID1` | 8 | Wake PID 1 Rust Neural Supervisor with an anomaly reason code. |
| `255` | `OP_HALT_OK` | 1 | Complete reflex, zero scratchpad (`volatile_zero`), and return cleanly. |

## 3. Fail-Closed Static Verifier Rules

Every program passes four path-sensitive static/metered checks across all reachable CFG paths before JIT compilation:

1. **Boot-Locked Capability Gate (`ERR_CAP_DENIED`):** Rejects unlisted slots, un-opened capability accesses, `RO` I2C writes, `IN`/`OUT` GPIO direction mismatches, `SUB` publishes, QoS above `max_qos`, unlisted NPU classes, and forbidden `OP_NPU_EXPORT_RAW` calls.
2. **Register Type System (`ERR_TYPE`):** Tracks register types (`Uninit`, `Scalar`, `CapHandle(Kind)`, `StackBuf(len)`, `Pred`) across control-flow joins. Passing a `Scalar` or `Uninit` register as a capability handle, predicate, or packet buffer pointer fails closed before JIT.
3. **Bounds & Control-Flow Safety (`ERR_BOUNDS`):** Ephemeral scratchpad `buf0` is fixed at `64` bytes. Any read/write with `len > 64` or `off >= 64`, MQTT payload exceeding `max_payload_bytes`, I2C register exceeding `reg_max`, PWM duty outside `[duty_min, duty_max]`, out-of-bounds/wrong-direction branch, or missing `OP_HALT_OK` fails closed before JIT.
4. **Deterministic Fuel Ceiling (`ERR_FUEL`):** Default `fuel_limit = 256`. Exhausting fuel halts execution cleanly, resets owned GPIO/PWM outputs (`safe_state_teardown = true`), and wipes `buf0` (`volatile_zero`).

## 4. 32-Bit Packed Word Encoding (`PackedWord`) & Canonical `isa_hash`

For zero-copy `/dev/neuro0` ring transport (`docs/ARCHITECTURE.md` §6), verified `nisa` programs and `torg-mask` FSM token streams lower 1:1 into fixed-width `u32` words (`crates/neuros-isa/src/word.rs`):

```text
 31      24 23    18 17    12 11     6 5      0
+----------+--------+--------+--------+--------+
|  opcode  |  dst   | src_a  | src_b  |  imm6  |
+----------+--------+--------+--------+--------+
   8 bits    6 bits   6 bits   6 bits   6 bits
```

* **Registers (`R0..R15`):** Out-of-range register IDs (`>= 16`) fail static verification (`ERR_TYPE`).
* **Total Control Flow:** Forward conditional branches (`BR_FALSE`, `imm6 >= 1`) and fixed-iteration loops (`LOOP_TAKE imm6`) only; worst-case fuel is bounded statically against `manifest.fuel_limit`.
* **Canonical `word_isa_hash`:** Computed deterministically as `sha256(canonical_word_opcode_table_json)` via FIPS 180-4 SHA-256 (`crates/neuros-isa/src/sha256.rs`).

## 5. Composite RLVR Reward Function (`crates/neuros-isa/src/reward.rs` & `crates/neuros-py`)

$$R = R_{\text{verify}} + R_{\text{task}} - \mathbf{1}[R_{\text{task}} = 1.0]\cdot(\alpha \cdot |\text{op\_tokens}| + \beta \cdot \text{fuel\_used})$$

* $R_{\text{verify}}$: `-2.0` (`ERR_CAP_DENIED`), `-1.0` (`ERR_PARSE`/`ERR_FUEL`/`ERR_BOUNDS`/`ERR_TYPE`), `+0.2` (`PASS`).
* $R_{\text{task}}$: `+1.0` iff the program passes **both** nominal and all fault-injected negative cases (`fault_cases`); `0.0` otherwise.
* Efficiency penalties ($\alpha = 0.01$, $\beta = 0.001$ default) apply only when $R_{\text{task}} = 1.0$.
