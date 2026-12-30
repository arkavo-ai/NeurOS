//! Zero-parser, deterministic state-machine logit masking mirroring `arkavo-ai/torg` (`torg-mask`).
//!
//! At every decode step, `ProgramBuilder::valid_next_tokens()` computes the exact subset of
//! syntactically and manifest-legal op-tokens. `ConstrainedDecoder::next_mask()` projects that
//! set onto a `LogitMask` over the LLM vocabulary so invalid tokens are masked to `-inf` prior
//! to sampling—eliminating UTF-8 text parsing completely.

use crate::isa::{parse_program_asm, OpCode, Program};
use crate::manifest::{CapabilitySpec, HardwarePackManifest};
use crate::word::{lower_program_to_words, PackedWord};
use std::collections::{BTreeSet, HashMap};
use thiserror::Error;

pub const MAX_MAPPED_SLOTS: u16 = 64;
pub const MAX_OPERAND_BUCKETS: u16 = 16;

/// Compact FSM token stream emitted directly into `/dev/neuro0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum FsmToken {
    Op(OpCode),
    /// Manifest capability slot index (`0..N` in canonical manifest order, up to 64).
    SlotIndex(u16),
    /// Compact immediate / register operand bucket (`0..15`).
    Operand(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuilderState {
    ExpectOp,
    ExpectSlotIndex,
    ExpectOperand,
    Finished,
}

#[derive(Debug, Clone, Default)]
struct OpenedPermissions {
    i2c_read: bool,
    i2c_write: bool,
    gpio_in: bool,
    gpio_out: bool,
    pwm: bool,
    mqtt_pub: bool,
    mqtt_sub: bool,
    npu: bool,
    npu_raw_export: bool,
}

/// Deterministic state machine tracking legal next NeurOS op-tokens for a boot-locked pack.
#[derive(Debug, Clone)]
pub struct ProgramBuilder {
    state: BuilderState,
    allowed_slots: Vec<(String, CapabilitySpec)>,
    perms: OpenedPermissions,
    has_scalar: bool,
    has_pred: bool,
    has_packed_buf: bool,
    pending_op: Option<OpCode>,
    tokens: Vec<FsmToken>,
    max_tokens: usize,
}

impl ProgramBuilder {
    pub fn for_manifest(manifest: &HardwarePackManifest) -> Self {
        let allowed_slots = manifest
            .capabilities
            .iter()
            .take(MAX_MAPPED_SLOTS as usize)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Self {
            state: BuilderState::ExpectOp,
            allowed_slots,
            perms: OpenedPermissions::default(),
            has_scalar: false,
            has_pred: false,
            has_packed_buf: false,
            pending_op: None,
            tokens: Vec::new(),
            max_tokens: 32,
        }
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens.max(1);
        self
    }

    /// Returns the exact set of valid next tokens (mirrors `torg_core::Builder::valid_next_tokens`).
    pub fn valid_next_tokens(&self) -> Vec<FsmToken> {
        if self.state == BuilderState::Finished {
            return Vec::new();
        }
        // Every non-Halt op takes 2 tokens (Op + SlotIndex/Operand) plus 1 final OP_HALT_OK.
        // Force OP_HALT_OK whenever fewer than 3 token slots remain so len() never exceeds max_tokens.
        if self.state == BuilderState::ExpectOp && self.tokens.len() + 3 > self.max_tokens {
            return vec![FsmToken::Op(OpCode::HaltOk)];
        }

        match self.state {
            BuilderState::Finished => Vec::new(),
            BuilderState::ExpectSlotIndex => (0..self.allowed_slots.len())
                .map(|i| FsmToken::SlotIndex(i as u16))
                .collect(),
            BuilderState::ExpectOperand => {
                (0..MAX_OPERAND_BUCKETS).map(FsmToken::Operand).collect()
            }
            BuilderState::ExpectOp => {
                let mut valid = Vec::new();
                if !self.allowed_slots.is_empty() {
                    valid.push(FsmToken::Op(OpCode::CapOpen));
                }
                if self.perms.i2c_read {
                    valid.push(FsmToken::Op(OpCode::I2cRead));
                }
                if self.perms.i2c_write {
                    valid.push(FsmToken::Op(OpCode::I2cWrite));
                }
                if self.perms.gpio_in {
                    valid.push(FsmToken::Op(OpCode::GpioRead));
                }
                if self.perms.gpio_out {
                    valid.push(FsmToken::Op(OpCode::GpioWrite));
                }
                if self.perms.pwm {
                    valid.push(FsmToken::Op(OpCode::PwmSet));
                }
                if self.perms.mqtt_sub {
                    valid.push(FsmToken::Op(OpCode::MqttSubPoll));
                }
                if self.perms.mqtt_pub && self.has_packed_buf {
                    valid.push(FsmToken::Op(OpCode::MqttPub));
                }
                if self.perms.npu {
                    valid.push(FsmToken::Op(OpCode::NpuPollClass));
                    valid.push(FsmToken::Op(OpCode::NpuPollBox));
                    if self.perms.npu_raw_export {
                        valid.push(FsmToken::Op(OpCode::NpuExportRaw));
                    }
                }
                if self.has_scalar {
                    valid.push(FsmToken::Op(OpCode::CmpGt));
                    valid.push(FsmToken::Op(OpCode::CmpLt));
                    valid.push(FsmToken::Op(OpCode::CmpGe));
                    valid.push(FsmToken::Op(OpCode::CmpEq));
                    valid.push(FsmToken::Op(OpCode::AddImm));
                    valid.push(FsmToken::Op(OpCode::PackAlert));
                    valid.push(FsmToken::Op(OpCode::LogTraceSlot));
                }
                if self.has_pred {
                    valid.push(FsmToken::Op(OpCode::BrFalse));
                }
                if !self.tokens.is_empty() || self.allowed_slots.is_empty() {
                    if !self.tokens.is_empty() {
                        valid.push(FsmToken::Op(OpCode::YieldSleep));
                        valid.push(FsmToken::Op(OpCode::WakePid1));
                    }
                    valid.push(FsmToken::Op(OpCode::HaltOk));
                }
                valid
            }
        }
    }

    pub fn push(&mut self, token: FsmToken) -> Result<(), DecodeError> {
        let valid = self.valid_next_tokens();
        if !valid.contains(&token) {
            return Err(DecodeError::InvalidToken(token));
        }

        match (self.state, token) {
            (BuilderState::ExpectOp, FsmToken::Op(op)) => {
                self.tokens.push(token);
                match op {
                    OpCode::HaltOk => {
                        self.state = BuilderState::Finished;
                    }
                    OpCode::CapOpen => {
                        self.pending_op = Some(op);
                        self.state = BuilderState::ExpectSlotIndex;
                    }
                    OpCode::I2cRead
                    | OpCode::GpioRead
                    | OpCode::MqttSubPoll
                    | OpCode::NpuPollClass
                    | OpCode::NpuPollBox => {
                        self.has_scalar = true;
                        self.pending_op = Some(op);
                        self.state = BuilderState::ExpectOperand;
                    }
                    OpCode::CmpGt | OpCode::CmpLt | OpCode::CmpGe | OpCode::CmpEq => {
                        self.has_pred = true;
                        self.pending_op = Some(op);
                        self.state = BuilderState::ExpectOperand;
                    }
                    OpCode::PackAlert => {
                        self.has_packed_buf = true;
                        self.pending_op = Some(op);
                        self.state = BuilderState::ExpectOperand;
                    }
                    _ => {
                        self.pending_op = Some(op);
                        self.state = BuilderState::ExpectOperand;
                    }
                }
            }
            (BuilderState::ExpectSlotIndex, FsmToken::SlotIndex(idx)) => {
                if let Some((_, spec)) = self.allowed_slots.get(idx as usize) {
                    match spec {
                        CapabilitySpec::I2c { access, .. } => {
                            self.perms.i2c_read = true;
                            if access == "RW" {
                                self.perms.i2c_write = true;
                            }
                        }
                        CapabilitySpec::Gpio { direction, .. } => {
                            if direction == "IN" {
                                self.perms.gpio_in = true;
                            } else if direction == "OUT" {
                                self.perms.gpio_out = true;
                            }
                        }
                        CapabilitySpec::Pwm { .. } => {
                            self.perms.pwm = true;
                        }
                        CapabilitySpec::Mqtt { direction, .. } => {
                            if direction == "PUB" {
                                self.perms.mqtt_pub = true;
                            } else if direction == "SUB" {
                                self.perms.mqtt_sub = true;
                            }
                        }
                        CapabilitySpec::Npu {
                            allow_raw_frame_export,
                            ..
                        } => {
                            self.perms.npu = true;
                            if *allow_raw_frame_export {
                                self.perms.npu_raw_export = true;
                            }
                        }
                    }
                }
                self.tokens.push(token);
                self.pending_op = None;
                self.state = BuilderState::ExpectOp;
            }
            (BuilderState::ExpectOperand, FsmToken::Operand(_)) => {
                self.tokens.push(token);
                self.pending_op = None;
                self.state = BuilderState::ExpectOp;
            }
            _ => return Err(DecodeError::InvalidToken(token)),
        }
        Ok(())
    }

    pub fn is_finished(&self) -> bool {
        self.state == BuilderState::Finished
    }

    pub fn finish(self) -> Result<Vec<FsmToken>, DecodeError> {
        if self.state != BuilderState::Finished {
            return Err(DecodeError::Incomplete);
        }
        Ok(self.tokens)
    }

    /// Deterministically lower a completed `FsmToken` stream into a NISA `Program`
    /// ready for `StaticVerifier::check` and `VirtualPiRuntime::execute`.
    pub fn lower_tokens(
        manifest: &HardwarePackManifest,
        tokens: &[FsmToken],
    ) -> Result<Program, DecodeError> {
        let slots: Vec<(&String, &CapabilitySpec)> = manifest
            .capabilities
            .iter()
            .take(MAX_MAPPED_SLOTS as usize)
            .collect();

        // First count instructions so forward branches can target valid in-bounds indices.
        let mut pairs: Vec<(OpCode, Option<u16>)> = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            let FsmToken::Op(op) = tokens[i] else {
                return Err(DecodeError::InvalidToken(tokens[i]));
            };
            if op == OpCode::HaltOk {
                pairs.push((op, None));
                i += 1;
            } else {
                let Some(arg_tok) = tokens.get(i + 1) else {
                    return Err(DecodeError::Incomplete);
                };
                let arg = match *arg_tok {
                    FsmToken::SlotIndex(v) | FsmToken::Operand(v) => v,
                    FsmToken::Op(_) => return Err(DecodeError::InvalidToken(*arg_tok)),
                };
                pairs.push((op, Some(arg)));
                i += 2;
            }
        }
        if pairs.last().map(|(op, _)| *op) != Some(OpCode::HaltOk) {
            return Err(DecodeError::Incomplete);
        }

        let total_insts = pairs.len();
        let mut asm_parts: Vec<String> = Vec::with_capacity(total_insts);
        let mut last_slot: Option<&str> = None;
        let mut last_i2c_reg_max: u16 = 0;
        let mut last_pwm_bounds: (i32, i32) = (0, 100);
        let mut last_mqtt_pub: Option<(&str, u8)> = None;
        let mut last_npu_classes: Vec<&str> = vec!["any"];

        for (pc, &(op, arg)) in pairs.iter().enumerate() {
            let k = arg.unwrap_or(0);
            let line = match op {
                OpCode::CapOpen => {
                    let Some(&(name, spec)) = slots.get(k as usize) else {
                        return Err(DecodeError::InvalidToken(FsmToken::SlotIndex(k)));
                    };
                    last_slot = Some(name.as_str());
                    match spec {
                        CapabilitySpec::I2c { reg_max, .. } => last_i2c_reg_max = *reg_max,
                        CapabilitySpec::Pwm {
                            duty_min, duty_max, ..
                        } => last_pwm_bounds = (*duty_min, *duty_max),
                        CapabilitySpec::Mqtt {
                            direction, max_qos, ..
                        } if direction == "PUB" => {
                            last_mqtt_pub = Some((name.as_str(), *max_qos));
                        }
                        CapabilitySpec::Npu {
                            allowed_classes, ..
                        } => {
                            last_npu_classes = allowed_classes.iter().map(String::as_str).collect();
                        }
                        _ => {}
                    }
                    format!("[OP_CAP_OPEN {name}]")
                }
                OpCode::I2cRead => {
                    let reg = k.min(last_i2c_reg_max);
                    format!("[OP_I2C_READ reg=0x{reg:02x} len=2 -> r0]")
                }
                OpCode::I2cWrite => format!("[OP_I2C_WRITE reg=0x00 val={k}]"),
                OpCode::GpioRead => "[OP_GPIO_READ -> r0]".to_string(),
                OpCode::GpioWrite => format!("[OP_GPIO_WRITE val={}]", k & 1),
                OpCode::PwmSet => {
                    let (lo, hi) = last_pwm_bounds;
                    let span = (hi - lo).max(0);
                    let duty = lo + ((k as i32) * span) / (MAX_OPERAND_BUCKETS as i32 - 1);
                    format!("[OP_PWM_SET duty={duty}]")
                }
                OpCode::MqttSubPoll => "[OP_MQTT_SUB_POLL -> r0]".to_string(),
                OpCode::MqttPub => {
                    let (topic, max_qos) =
                        last_mqtt_pub.ok_or(DecodeError::InvalidToken(FsmToken::Op(op)))?;
                    let qos = (k as u8).min(max_qos);
                    format!("[OP_MQTT_PUB topic={topic} payload=buf0 qos={qos}]")
                }
                OpCode::NpuPollClass => {
                    let cls = last_npu_classes
                        .get(k as usize % last_npu_classes.len().max(1))
                        .copied()
                        .unwrap_or("any");
                    format!("[OP_NPU_POLL_CLASS cls={cls} -> r0]")
                }
                OpCode::NpuPollBox => {
                    let cls = last_npu_classes
                        .get(k as usize % last_npu_classes.len().max(1))
                        .copied()
                        .unwrap_or("any");
                    format!("[OP_NPU_POLL_BOX cls={cls} -> r1]")
                }
                OpCode::NpuExportRaw => "[OP_NPU_EXPORT_RAW -> buf0]".to_string(),
                OpCode::CmpGt | OpCode::CmpLt | OpCode::CmpGe | OpCode::CmpEq => {
                    format!("[{} r0 imm={} -> p0]", op.mnemonic(), (k as i32) * 100)
                }
                OpCode::BrFalse => {
                    let max_fwd = (total_insts - 1).saturating_sub(pc).max(1);
                    let off = ((k as usize) + 1).min(max_fwd);
                    format!("[OP_BR_FALSE p0 +{off}]")
                }
                OpCode::AddImm => format!("[OP_ADD_IMM r0 imm={k} -> r0]"),
                OpCode::PackAlert => format!("[OP_PACK_ALERT code=0x{:02x} val=r0 -> buf0]", k + 1),
                OpCode::LogTraceSlot => {
                    let slot = last_slot.ok_or(DecodeError::InvalidToken(FsmToken::Op(op)))?;
                    format!("[OP_LOG_TRACE_SLOT slot={slot} val=r0]")
                }
                OpCode::YieldSleep => format!("[OP_YIELD_SLEEP ms={}]", (k as u32 + 1) * 100),
                OpCode::WakePid1 => format!("[OP_WAKE_PID1 reason=0x{:02x}]", k + 1),
                OpCode::HaltOk => "[OP_HALT_OK]".to_string(),
                OpCode::BrLoop | OpCode::BufRead | OpCode::BufWrite => {
                    return Err(DecodeError::InvalidToken(FsmToken::Op(op)));
                }
            };
            asm_parts.push(line);
        }

        let asm = asm_parts.join(" ");
        parse_program_asm(&asm).map_err(|e| DecodeError::Lowering(e.to_string()))
    }

    /// Deterministically lower a completed `FsmToken` stream directly into 32-bit packed
    /// `nisa` words (`PackedWord`) ready for `/dev/neuro0`.
    pub fn lower_to_packed_words(
        manifest: &HardwarePackManifest,
        tokens: &[FsmToken],
    ) -> Result<Vec<PackedWord>, DecodeError> {
        let program = Self::lower_tokens(manifest, tokens)?;
        lower_program_to_words(manifest, &program).map_err(DecodeError::Lowering)
    }
}

/// Bidirectional mapping between NeurOS `FsmToken` and LLM vocabulary IDs.
#[derive(Debug, Clone)]
pub struct TokenMapping {
    vocab_size: usize,
    to_id: HashMap<FsmToken, u32>,
    from_id: HashMap<u32, FsmToken>,
}

impl TokenMapping {
    /// Allocate sequential vocab IDs starting at `base_id` (matching `torg_mask::TokenMapping::sequential`).
    pub fn sequential(base_id: u32, vocab_size: usize) -> Self {
        let mut to_id = HashMap::new();
        let mut from_id = HashMap::new();
        let mut next = base_id;

        for &op in OpCode::ALL {
            let tok = FsmToken::Op(op);
            to_id.insert(tok, next);
            from_id.insert(next, tok);
            next += 1;
        }
        for slot in 0..MAX_MAPPED_SLOTS {
            let tok = FsmToken::SlotIndex(slot);
            to_id.insert(tok, next);
            from_id.insert(next, tok);
            next += 1;
        }
        for imm in 0..MAX_OPERAND_BUCKETS {
            let tok = FsmToken::Operand(imm);
            to_id.insert(tok, next);
            from_id.insert(next, tok);
            next += 1;
        }
        Self {
            vocab_size: vocab_size.max(next as usize + 1),
            to_id,
            from_id,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn id_for(&self, token: FsmToken) -> Option<u32> {
        self.to_id.get(&token).copied()
    }

    pub fn token_for(&self, id: u32) -> Option<FsmToken> {
        self.from_id.get(&id).copied()
    }
}

/// Bit/set logit mask applied directly to LLM output logits before sampling.
#[derive(Debug, Clone)]
pub struct LogitMask {
    vocab_size: usize,
    allowed: BTreeSet<u32>,
}

impl LogitMask {
    pub fn is_allowed(&self, vocab_id: u32) -> bool {
        self.allowed.contains(&vocab_id)
    }

    pub fn allowed_count(&self) -> usize {
        self.allowed.len()
    }

    pub fn allowed_ids(&self) -> &BTreeSet<u32> {
        &self.allowed
    }

    /// Mask every disallowed vocabulary logit to `-inf` in-place.
    pub fn apply_to_logits(&self, logits: &mut [f32]) {
        for (idx, val) in logits.iter_mut().enumerate() {
            if !self.allowed.contains(&(idx as u32)) {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[derive(Debug, Error)]
pub enum DecodeError {
    #[error("unknown vocab id {0}")]
    UnknownVocabId(u32),
    #[error("token {0:?} disallowed by deterministic FSM state")]
    InvalidToken(FsmToken),
    #[error("program incomplete (missing OP_HALT_OK)")]
    Incomplete,
    #[error("lowering failed: {0}")]
    Lowering(String),
}

/// Constrained decoding orchestrator mirroring `torg_mask::ConstrainedDecoder`.
#[derive(Debug, Clone)]
pub struct ConstrainedDecoder {
    builder: ProgramBuilder,
    mapping: TokenMapping,
}

impl ConstrainedDecoder {
    pub fn new(manifest: &HardwarePackManifest, mapping: TokenMapping) -> Self {
        Self {
            builder: ProgramBuilder::for_manifest(manifest),
            mapping,
        }
    }

    pub fn next_mask(&self) -> LogitMask {
        let allowed = self
            .builder
            .valid_next_tokens()
            .into_iter()
            .filter_map(|tok| self.mapping.id_for(tok))
            .collect();
        LogitMask {
            vocab_size: self.mapping.vocab_size(),
            allowed,
        }
    }

    pub fn feed_token(&mut self, vocab_id: u32) -> Result<FsmToken, DecodeError> {
        let tok = self
            .mapping
            .token_for(vocab_id)
            .ok_or(DecodeError::UnknownVocabId(vocab_id))?;
        self.builder.push(tok)?;
        Ok(tok)
    }

    pub fn is_finished(&self) -> bool {
        self.builder.is_finished()
    }

    pub fn finish(self) -> Result<Vec<FsmToken>, DecodeError> {
        self.builder.finish()
    }
}
