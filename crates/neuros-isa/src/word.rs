//! Fixed-width 32-bit packed `nisa` instruction word codec, verifier, and 1:1 shadow decompiler.
//!
//! Layout (`docs/ARCHITECTURE.md` §6):
//! ```text
//!  31      24 23    18 17    12 11     6 5      0
//! +----------+--------+--------+--------+--------+
//! |  opcode  |  dst   | src_a  | src_b  |  imm6  |
//! +----------+--------+--------+--------+--------+
//!    8 bits    6 bits   6 bits   6 bits   6 bits
//! ```

use crate::isa::{Instruction, OpCode, Program};
use crate::manifest::{CapabilitySpec, HardwarePackManifest};
use crate::sha256::sha256_prefixed;
use crate::verifier::Verdict;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use thiserror::Error;

pub const MAX_REGISTERS: u8 = 16;
pub const MAX_SLOTS: u8 = 16;

/// Canonical 32-bit packed `nisa` instruction word (`0x00..=0x4F`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WordOpCode {
    // 0x00..0x0F Control & Constants
    Nop = 0x00,
    ConstI16 = 0x01,
    LoopTake = 0x02,
    CmpGe = 0x03,
    CmpLt = 0x04,
    CmpGt = 0x05,
    CmpEq = 0x06,
    Ret = 0x07,
    BrFalse = 0x08,
    Trap = 0x09,
    YieldSleep = 0x0A,
    WakePid1 = 0x0B,

    // 0x10..0x1F Math & Signal
    Add = 0x10,
    Sub = 0x11,
    Mul = 0x12,
    Div = 0x13,
    RingPush = 0x14,
    AvgWin = 0x15,
    ThreshChk = 0x16,
    PackAlert = 0x17,
    BufRead = 0x18,
    BufWrite = 0x19,
    LogTrace = 0x1A,

    // 0x20..0x2F Hardware I/O (Cap-Gated)
    GpioRead = 0x20,
    GpioWrite = 0x21,
    PwmSet = 0x22,
    I2cRead = 0x23,
    I2cWrite = 0x24,

    // 0x30..0x3F Network & Vision (Cap-Gated)
    MqttPub = 0x31,
    MqttSub = 0x32,
    HatDetect = 0x33,
    HatBox = 0x34,
    HatExportRaw = 0x3F,

    // 0x40..0x4F RAM Tool Registry
    PinTool = 0x40,
    CallPinned = 0x41,
}

impl WordOpCode {
    pub const ALL: &'static [WordOpCode] = &[
        WordOpCode::Nop,
        WordOpCode::ConstI16,
        WordOpCode::LoopTake,
        WordOpCode::CmpGe,
        WordOpCode::CmpLt,
        WordOpCode::CmpGt,
        WordOpCode::CmpEq,
        WordOpCode::Ret,
        WordOpCode::BrFalse,
        WordOpCode::Trap,
        WordOpCode::YieldSleep,
        WordOpCode::WakePid1,
        WordOpCode::Add,
        WordOpCode::Sub,
        WordOpCode::Mul,
        WordOpCode::Div,
        WordOpCode::RingPush,
        WordOpCode::AvgWin,
        WordOpCode::ThreshChk,
        WordOpCode::PackAlert,
        WordOpCode::BufRead,
        WordOpCode::BufWrite,
        WordOpCode::LogTrace,
        WordOpCode::GpioRead,
        WordOpCode::GpioWrite,
        WordOpCode::PwmSet,
        WordOpCode::I2cRead,
        WordOpCode::I2cWrite,
        WordOpCode::MqttPub,
        WordOpCode::MqttSub,
        WordOpCode::HatDetect,
        WordOpCode::HatBox,
        WordOpCode::HatExportRaw,
        WordOpCode::PinTool,
        WordOpCode::CallPinned,
    ];

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x00 => Some(Self::Nop),
            0x01 => Some(Self::ConstI16),
            0x02 => Some(Self::LoopTake),
            0x03 => Some(Self::CmpGe),
            0x04 => Some(Self::CmpLt),
            0x05 => Some(Self::CmpGt),
            0x06 => Some(Self::CmpEq),
            0x07 => Some(Self::Ret),
            0x08 => Some(Self::BrFalse),
            0x09 => Some(Self::Trap),
            0x0A => Some(Self::YieldSleep),
            0x0B => Some(Self::WakePid1),
            0x10 => Some(Self::Add),
            0x11 => Some(Self::Sub),
            0x12 => Some(Self::Mul),
            0x13 => Some(Self::Div),
            0x14 => Some(Self::RingPush),
            0x15 => Some(Self::AvgWin),
            0x16 => Some(Self::ThreshChk),
            0x17 => Some(Self::PackAlert),
            0x18 => Some(Self::BufRead),
            0x19 => Some(Self::BufWrite),
            0x1A => Some(Self::LogTrace),
            0x20 => Some(Self::GpioRead),
            0x21 => Some(Self::GpioWrite),
            0x22 => Some(Self::PwmSet),
            0x23 => Some(Self::I2cRead),
            0x24 => Some(Self::I2cWrite),
            0x31 => Some(Self::MqttPub),
            0x32 => Some(Self::MqttSub),
            0x33 => Some(Self::HatDetect),
            0x34 => Some(Self::HatBox),
            0x3F => Some(Self::HatExportRaw),
            0x40 => Some(Self::PinTool),
            0x41 => Some(Self::CallPinned),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Nop => "NOP",
            Self::ConstI16 => "CONST_I16",
            Self::LoopTake => "LOOP_TAKE",
            Self::CmpGe => "CMP_GE",
            Self::CmpLt => "CMP_LT",
            Self::CmpGt => "CMP_GT",
            Self::CmpEq => "CMP_EQ",
            Self::Ret => "RET",
            Self::BrFalse => "BR_FALSE",
            Self::Trap => "TRAP",
            Self::YieldSleep => "YIELD_SLEEP",
            Self::WakePid1 => "WAKE_PID1",
            Self::Add => "ADD",
            Self::Sub => "SUB",
            Self::Mul => "MUL",
            Self::Div => "DIV",
            Self::RingPush => "RING_PUSH",
            Self::AvgWin => "AVG_WIN",
            Self::ThreshChk => "THRESH_CHK",
            Self::PackAlert => "PACK_ALERT",
            Self::BufRead => "BUF_READ",
            Self::BufWrite => "BUF_WRITE",
            Self::LogTrace => "LOG_TRACE",
            Self::GpioRead => "GPIO_READ",
            Self::GpioWrite => "GPIO_WRITE",
            Self::PwmSet => "PWM_SET",
            Self::I2cRead => "I2C_READ",
            Self::I2cWrite => "I2C_WRITE",
            Self::MqttPub => "MQTT_PUB",
            Self::MqttSub => "MQTT_SUB",
            Self::HatDetect => "HAT_DETECT",
            Self::HatBox => "HAT_BOX",
            Self::HatExportRaw => "HAT_EXPORT_RAW",
            Self::PinTool => "PIN_TOOL",
            Self::CallPinned => "CALL_PINNED",
        }
    }

    pub const fn fuel_cost(self) -> i32 {
        match self {
            Self::Nop | Self::Ret | Self::Trap | Self::Add | Self::Sub | Self::ConstI16 => 1,
            Self::CmpGe | Self::CmpLt | Self::CmpGt | Self::CmpEq | Self::BrFalse => 2,
            Self::Mul | Self::Div | Self::RingPush | Self::AvgWin | Self::ThreshChk => 3,
            Self::LoopTake | Self::YieldSleep => 3,
            Self::BufRead | Self::BufWrite | Self::PinTool | Self::CallPinned => 4,
            Self::GpioRead | Self::LogTrace => 5,
            Self::GpioWrite | Self::PwmSet | Self::PackAlert => 6,
            Self::I2cRead | Self::WakePid1 => 8,
            Self::I2cWrite | Self::MqttSub => 10,
            Self::HatDetect => 12,
            Self::HatBox => 14,
            Self::MqttPub => 18,
            Self::HatExportRaw => 20,
        }
    }
}

/// Deterministic canonical JSON representation of the packed `nisa` opcode table.
pub fn canonical_word_opcode_table_json() -> String {
    let entries: Vec<String> = WordOpCode::ALL
        .iter()
        .map(|&op| {
            format!(
                "{{\"code\":{},\"fuel\":{},\"name\":\"{}\"}}",
                op as u8,
                op.fuel_cost(),
                op.name()
            )
        })
        .collect();
    format!(
        "{{\"schema\":\"nisa-word-v0.1\",\"opcodes\":[{}]}}",
        entries.join(",")
    )
}

/// Canonical `sha256:<hex>` digest over the 32-bit packed `nisa` opcode table.
pub fn canonical_word_isa_hash() -> String {
    sha256_prefixed(canonical_word_opcode_table_json().as_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PackedWord(pub u32);

impl PackedWord {
    pub const fn pack(op: WordOpCode, dst: u8, src_a: u8, src_b: u8, imm6: u8) -> Self {
        let word = ((op as u32) << 24)
            | (((dst & 0x3F) as u32) << 18)
            | (((src_a & 0x3F) as u32) << 12)
            | (((src_b & 0x3F) as u32) << 6)
            | ((imm6 & 0x3F) as u32);
        Self(word)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn opcode_byte(self) -> u8 {
        ((self.0 >> 24) & 0xFF) as u8
    }

    pub const fn dst(self) -> u8 {
        ((self.0 >> 18) & 0x3F) as u8
    }

    pub const fn src_a(self) -> u8 {
        ((self.0 >> 12) & 0x3F) as u8
    }

    pub const fn src_b(self) -> u8 {
        ((self.0 >> 6) & 0x3F) as u8
    }

    pub const fn imm6(self) -> u8 {
        (self.0 & 0x3F) as u8
    }
}

impl fmt::Display for PackedWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:08x}", self.0)
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum PackedVerifyError {
    #[error("empty packed nisa program")]
    Empty,
    #[error("unknown opcode byte 0x{0:02x}")]
    UnknownOpcode(u8),
    #[error("register R{0} out of bounds (valid R0..R15)")]
    InvalidRegister(u8),
    #[error("capability denied on slot {slot} for {op}: {reason}")]
    CapDenied {
        slot: u8,
        op: &'static str,
        reason: String,
    },
    #[error("bounds check failed at pc={pc}: {reason}")]
    OutOfBounds { pc: usize, reason: String },
    #[error("fuel ceiling exceeded: worst-case {needed} > limit {limit}")]
    FuelExceeded { needed: i32, limit: i32 },
}

impl PackedVerifyError {
    pub fn verdict(&self) -> Verdict {
        match self {
            Self::CapDenied { .. } => Verdict::ErrCapDenied,
            Self::FuelExceeded { .. } => Verdict::ErrFuel,
            Self::InvalidRegister(_) | Self::UnknownOpcode(_) => Verdict::ErrType,
            Self::Empty | Self::OutOfBounds { .. } => Verdict::ErrBounds,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedVerifyResult {
    pub verdict: String,
    pub word_isa_hash: String,
    pub worst_case_fuel: i32,
    pub fuel_limit: i32,
    pub capability_slots: Vec<String>,
    pub shadow_lines: Vec<String>,
}

pub struct PackedVerifier;

impl PackedVerifier {
    /// Fail-closed static verifier and 1:1 shadow decompiler for 32-bit packed `nisa` words.
    pub fn verify_and_decompile(
        manifest: &HardwarePackManifest,
        words: &[PackedWord],
    ) -> Result<PackedVerifyResult, PackedVerifyError> {
        if words.is_empty() {
            return Err(PackedVerifyError::Empty);
        }

        let slots: Vec<(&String, &CapabilitySpec)> = manifest.capabilities.iter().collect();
        let mut used_slots = std::collections::BTreeSet::new();
        let mut shadow_lines = Vec::with_capacity(words.len() + 1);
        let mut worst_case_fuel: i32 = 0;
        let mut active_loop_mult: i32 = 1;
        let mut terminated = false;

        let check_reg = |r: u8| -> Result<(), PackedVerifyError> {
            if r >= MAX_REGISTERS {
                Err(PackedVerifyError::InvalidRegister(r))
            } else {
                Ok(())
            }
        };

        for (pc, &w) in words.iter().enumerate() {
            let op = WordOpCode::from_u8(w.opcode_byte())
                .ok_or_else(|| PackedVerifyError::UnknownOpcode(w.opcode_byte()))?;
            let dst = w.dst();
            let src_a = w.src_a();
            let src_b = w.src_b();
            let imm6 = w.imm6();

            let step_fuel = op.fuel_cost().saturating_mul(active_loop_mult);
            worst_case_fuel = worst_case_fuel.saturating_add(step_fuel);
            if worst_case_fuel > manifest.fuel_limit {
                return Err(PackedVerifyError::FuelExceeded {
                    needed: worst_case_fuel,
                    limit: manifest.fuel_limit,
                });
            }

            let resolve_slot = |idx: u8| -> Result<(&str, &CapabilitySpec), PackedVerifyError> {
                if idx >= MAX_SLOTS {
                    return Err(PackedVerifyError::CapDenied {
                        slot: idx,
                        op: op.name(),
                        reason: format!("slot index {idx} exceeds max {MAX_SLOTS}"),
                    });
                }
                slots
                    .get(idx as usize)
                    .map(|&(name, spec)| (name.as_str(), spec))
                    .ok_or_else(|| PackedVerifyError::CapDenied {
                        slot: idx,
                        op: op.name(),
                        reason: format!("unbound slot {idx} in manifest '{}'", manifest.pack_id),
                    })
            };

            let line = match op {
                WordOpCode::Nop => "NOP".to_string(),
                WordOpCode::ConstI16 => {
                    check_reg(dst)?;
                    format!("R{dst} = CONST_I16({imm6})")
                }
                WordOpCode::LoopTake => {
                    if imm6 == 0 {
                        return Err(PackedVerifyError::OutOfBounds {
                            pc,
                            reason: "LOOP_TAKE requires imm6 >= 1".into(),
                        });
                    }
                    active_loop_mult = active_loop_mult.saturating_mul(imm6 as i32);
                    format!("LOOP_TAKE(iters={imm6})")
                }
                WordOpCode::CmpGe | WordOpCode::CmpLt | WordOpCode::CmpGt | WordOpCode::CmpEq => {
                    check_reg(dst)?;
                    check_reg(src_a)?;
                    format!("R{dst} = {}(R{src_a}, imm={imm6})", op.name())
                }
                WordOpCode::BrFalse => {
                    check_reg(src_a)?;
                    if imm6 == 0 || pc + imm6 as usize >= words.len() {
                        return Err(PackedVerifyError::OutOfBounds {
                            pc,
                            reason: format!(
                                "BR_FALSE forward offset +{imm6} out of bounds (len={})",
                                words.len()
                            ),
                        });
                    }
                    format!("BR_FALSE(R{src_a}, +{imm6})")
                }
                WordOpCode::Ret => {
                    check_reg(src_a)?;
                    terminated = true;
                    format!("RET(R{src_a})")
                }
                WordOpCode::Trap => {
                    terminated = true;
                    format!("TRAP(code={imm6})")
                }
                WordOpCode::YieldSleep => format!("YIELD_SLEEP(ticks={imm6})"),
                WordOpCode::WakePid1 => format!("WAKE_PID1(reason=0x{imm6:02x})"),
                WordOpCode::Add
                | WordOpCode::Sub
                | WordOpCode::Mul
                | WordOpCode::Div
                | WordOpCode::RingPush
                | WordOpCode::AvgWin
                | WordOpCode::ThreshChk => {
                    check_reg(dst)?;
                    check_reg(src_a)?;
                    check_reg(src_b)?;
                    format!("R{dst} = {}(R{src_a}, R{src_b}, imm={imm6})", op.name())
                }
                WordOpCode::PackAlert => {
                    check_reg(dst)?;
                    check_reg(src_a)?;
                    if manifest.scratchpad_bytes < 12 {
                        return Err(PackedVerifyError::OutOfBounds {
                            pc,
                            reason: format!(
                                "scratchpad {}B too small for 12B alert",
                                manifest.scratchpad_bytes
                            ),
                        });
                    }
                    format!("R{dst} = PACK_ALERT(code=0x{imm6:02x}, src=R{src_a})")
                }
                WordOpCode::BufRead => {
                    check_reg(dst)?;
                    check_reg(src_a)?;
                    if imm6 as usize >= manifest.scratchpad_bytes {
                        return Err(PackedVerifyError::OutOfBounds {
                            pc,
                            reason: format!(
                                "BUF_READ off={imm6} >= scratchpad {}B",
                                manifest.scratchpad_bytes
                            ),
                        });
                    }
                    format!("R{dst} = BUF_READ(R{src_a}, off={imm6})")
                }
                WordOpCode::BufWrite => {
                    check_reg(src_a)?;
                    check_reg(src_b)?;
                    if imm6 as usize >= manifest.scratchpad_bytes {
                        return Err(PackedVerifyError::OutOfBounds {
                            pc,
                            reason: format!(
                                "BUF_WRITE off={imm6} >= scratchpad {}B",
                                manifest.scratchpad_bytes
                            ),
                        });
                    }
                    format!("BUF_WRITE(R{src_a}, off={imm6}, val=R{src_b})")
                }
                WordOpCode::LogTrace => {
                    check_reg(src_b)?;
                    let (slot_name, _) = resolve_slot(src_a)?;
                    used_slots.insert(slot_name.to_string());
                    format!("LOG_TRACE(slot='{slot_name}', val=R{src_b})")
                }
                WordOpCode::GpioRead => {
                    check_reg(dst)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Gpio { direction, .. } if direction == "IN" => {
                            used_slots.insert(slot_name.to_string());
                            format!("R{dst} = GPIO_READ(slot='{slot_name}')")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not GPIO IN"),
                            });
                        }
                    }
                }
                WordOpCode::GpioWrite => {
                    check_reg(src_b)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Gpio { direction, .. } if direction == "OUT" => {
                            used_slots.insert(slot_name.to_string());
                            format!("GPIO_WRITE(slot='{slot_name}', src=R{src_b}, imm={imm6})")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not GPIO OUT"),
                            });
                        }
                    }
                }
                WordOpCode::PwmSet => {
                    check_reg(src_b)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Pwm {
                            duty_min, duty_max, ..
                        } => {
                            let scaled_duty = (imm6 as i32 * 100) / 63;
                            if scaled_duty < *duty_min || scaled_duty > *duty_max {
                                return Err(PackedVerifyError::OutOfBounds {
                                    pc,
                                    reason: format!(
                                        "PWM duty {scaled_duty} outside [{duty_min}, {duty_max}]"
                                    ),
                                });
                            }
                            used_slots.insert(slot_name.to_string());
                            format!("PWM_SET(slot='{slot_name}', duty={scaled_duty}%)")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not PWM"),
                            });
                        }
                    }
                }
                WordOpCode::I2cRead => {
                    check_reg(dst)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::I2c { reg_max, .. } => {
                            if u16::from(imm6) > *reg_max {
                                return Err(PackedVerifyError::OutOfBounds {
                                    pc,
                                    reason: format!("I2C reg {imm6} > reg_max {reg_max}"),
                                });
                            }
                            used_slots.insert(slot_name.to_string());
                            format!("R{dst} = I2C_READ(slot='{slot_name}', reg=0x{imm6:02x})")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not I2C"),
                            });
                        }
                    }
                }
                WordOpCode::I2cWrite => {
                    check_reg(src_b)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::I2c {
                            access, reg_max, ..
                        } if access == "RW" => {
                            if u16::from(imm6) > *reg_max {
                                return Err(PackedVerifyError::OutOfBounds {
                                    pc,
                                    reason: format!("I2C write reg {imm6} > reg_max {reg_max}"),
                                });
                            }
                            used_slots.insert(slot_name.to_string());
                            format!("I2C_WRITE(slot='{slot_name}', reg=0x{imm6:02x}, src=R{src_b})")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' does not permit I2C RW"),
                            });
                        }
                    }
                }
                WordOpCode::MqttPub => {
                    check_reg(src_b)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Mqtt {
                            direction, max_qos, ..
                        } if direction == "PUB" => {
                            if imm6 > *max_qos {
                                return Err(PackedVerifyError::CapDenied {
                                    slot: src_a,
                                    op: op.name(),
                                    reason: format!("QoS {imm6} exceeds max_qos {max_qos}"),
                                });
                            }
                            used_slots.insert(slot_name.to_string());
                            format!("MQTT_PUB(slot='{slot_name}', buf=R{src_b}, qos={imm6})")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not MQTT PUB"),
                            });
                        }
                    }
                }
                WordOpCode::MqttSub => {
                    check_reg(dst)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Mqtt { direction, .. } if direction == "SUB" => {
                            used_slots.insert(slot_name.to_string());
                            format!("R{dst} = MQTT_SUB(slot='{slot_name}')")
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not MQTT SUB"),
                            });
                        }
                    }
                }
                WordOpCode::HatDetect | WordOpCode::HatBox => {
                    check_reg(dst)?;
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    match spec {
                        CapabilitySpec::Npu {
                            allowed_classes, ..
                        } => {
                            let cls = allowed_classes.get(imm6 as usize).ok_or_else(|| {
                                PackedVerifyError::CapDenied {
                                    slot: src_a,
                                    op: op.name(),
                                    reason: format!("class index {imm6} outside allowed_classes"),
                                }
                            })?;
                            used_slots.insert(slot_name.to_string());
                            format!("R{dst} = {}(slot='{slot_name}', cls='{cls}')", op.name())
                        }
                        _ => {
                            return Err(PackedVerifyError::CapDenied {
                                slot: src_a,
                                op: op.name(),
                                reason: format!("slot '{slot_name}' is not NPU"),
                            });
                        }
                    }
                }
                WordOpCode::HatExportRaw => {
                    let (slot_name, spec) = resolve_slot(src_a)?;
                    let allowed = matches!(
                        spec,
                        CapabilitySpec::Npu {
                            allow_raw_frame_export: true,
                            ..
                        }
                    );
                    if !allowed {
                        return Err(PackedVerifyError::CapDenied {
                            slot: src_a,
                            op: op.name(),
                            reason: format!(
                                "raw frame export forbidden by '{}' privacy gate",
                                manifest.pack_id
                            ),
                        });
                    }
                    check_reg(dst)?;
                    used_slots.insert(slot_name.to_string());
                    format!("R{dst} = HAT_EXPORT_RAW(slot='{slot_name}')")
                }
                WordOpCode::PinTool | WordOpCode::CallPinned => {
                    check_reg(dst)?;
                    format!("R{dst} = {}(id={imm6})", op.name())
                }
            };

            shadow_lines.push(format!("{}. {line}", pc + 1));
        }

        if !terminated {
            return Err(PackedVerifyError::OutOfBounds {
                pc: words.len() - 1,
                reason: "program missing terminating RET/TRAP".into(),
            });
        }

        shadow_lines.push(format!(
            "{}. volatile_zero({}B) -> OK",
            shadow_lines.len() + 1,
            manifest.scratchpad_bytes
        ));

        Ok(PackedVerifyResult {
            verdict: "PASS".to_string(),
            word_isa_hash: canonical_word_isa_hash(),
            worst_case_fuel,
            fuel_limit: manifest.fuel_limit,
            capability_slots: used_slots.into_iter().collect(),
            shadow_lines,
        })
    }
}

fn reg_index(name: &str) -> u8 {
    if let Some(rest) = name.strip_prefix('r') {
        rest.parse::<u8>().unwrap_or(0) & 0x0F
    } else if let Some(rest) = name.strip_prefix('p') {
        (8 + rest.parse::<u8>().unwrap_or(0)) & 0x0F
    } else if let Some(rest) = name.strip_prefix("buf") {
        (12 + rest.parse::<u8>().unwrap_or(0)) & 0x0F
    } else {
        0
    }
}

/// Lower a verified `nisa-v0.1` `Program` into compact 32-bit `PackedWord` instructions
/// suitable for `/dev/neuro0`.
pub fn lower_program_to_words(
    manifest: &HardwarePackManifest,
    program: &Program,
) -> Result<Vec<PackedWord>, String> {
    let slot_indices: BTreeMap<&str, u8> = manifest
        .capabilities
        .keys()
        .enumerate()
        .map(|(i, k)| (k.as_str(), i as u8))
        .collect();

    let mut active_by_kind: BTreeMap<crate::manifest::CapabilityKind, (u8, &str)> = BTreeMap::new();
    let mut words = Vec::with_capacity(program.instructions.len());
    // Track mapping from original instruction index -> word index for branch offset translation
    let mut inst_to_word_idx: Vec<usize> = Vec::with_capacity(program.instructions.len());
    let mut pending_branches: Vec<(usize, usize, u8)> = Vec::new(); // (word_idx, orig_target_pc, pred_reg)

    for (pc, inst) in program.instructions.iter().enumerate() {
        inst_to_word_idx.push(words.len());
        match inst {
            Instruction::CapOpen { slot } => {
                let &idx = slot_indices
                    .get(slot.as_str())
                    .ok_or_else(|| format!("unlisted slot '{slot}' cannot lower to PackedWord"))?;
                let spec = &manifest.capabilities[slot];
                active_by_kind.insert(spec.kind(), (idx, slot.as_str()));
            }
            Instruction::I2cRead { reg, dst, .. } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::I2c)
                    .ok_or("no opened I2C slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::I2cRead,
                    reg_index(dst),
                    slot_idx,
                    0,
                    (*reg).min(63) as u8,
                ));
            }
            Instruction::I2cWrite { reg, .. } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::I2c)
                    .ok_or("no opened I2C slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::I2cWrite,
                    0,
                    slot_idx,
                    0,
                    (*reg).min(63) as u8,
                ));
            }
            Instruction::GpioRead { dst } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::Gpio)
                    .ok_or("no opened GPIO slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::GpioRead,
                    reg_index(dst),
                    slot_idx,
                    0,
                    0,
                ));
            }
            Instruction::GpioWrite { val } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::Gpio)
                    .ok_or("no opened GPIO slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::GpioWrite,
                    0,
                    slot_idx,
                    0,
                    (*val != 0) as u8,
                ));
            }
            Instruction::PwmSet { handle, duty } => {
                let slot_idx = if let Some(h) = handle {
                    *slot_indices
                        .get(h.as_str())
                        .ok_or_else(|| format!("unknown PWM handle '{h}'"))?
                } else {
                    active_by_kind
                        .get(&crate::manifest::CapabilityKind::Pwm)
                        .ok_or("no opened PWM slot")?
                        .0
                };
                let imm6 = ((*duty).clamp(0, 100) * 63 / 100) as u8;
                words.push(PackedWord::pack(WordOpCode::PwmSet, 0, slot_idx, 0, imm6));
            }
            Instruction::MqttPub {
                topic,
                payload,
                qos,
            } => {
                let &slot_idx = slot_indices
                    .get(topic.as_str())
                    .ok_or_else(|| format!("unknown MQTT topic '{topic}'"))?;
                words.push(PackedWord::pack(
                    WordOpCode::MqttPub,
                    0,
                    slot_idx,
                    reg_index(payload),
                    (*qos).min(63),
                ));
            }
            Instruction::MqttSubPoll { dst } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::Mqtt)
                    .ok_or("no opened MQTT slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::MqttSub,
                    reg_index(dst),
                    slot_idx,
                    0,
                    0,
                ));
            }
            Instruction::NpuPollClass { cls, dst } | Instruction::NpuPollBox { cls, dst } => {
                let &(slot_idx, slot_name) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::Npu)
                    .ok_or("no opened NPU slot")?;
                let cls_idx = match &manifest.capabilities[slot_name] {
                    CapabilitySpec::Npu {
                        allowed_classes, ..
                    } => allowed_classes
                        .iter()
                        .position(|c| c == cls)
                        .ok_or_else(|| format!("class '{cls}' not in allowed_classes"))?
                        as u8,
                    _ => return Err("slot is not NPU".into()),
                };
                let wop = if matches!(inst, Instruction::NpuPollClass { .. }) {
                    WordOpCode::HatDetect
                } else {
                    WordOpCode::HatBox
                };
                words.push(PackedWord::pack(wop, reg_index(dst), slot_idx, 0, cls_idx));
            }
            Instruction::NpuExportRaw { dst } => {
                let &(slot_idx, _) = active_by_kind
                    .get(&crate::manifest::CapabilityKind::Npu)
                    .ok_or("no opened NPU slot")?;
                words.push(PackedWord::pack(
                    WordOpCode::HatExportRaw,
                    reg_index(dst),
                    slot_idx,
                    0,
                    0,
                ));
            }
            Instruction::Cmp { op, reg, imm, pred } => {
                let wop = match op {
                    OpCode::CmpGe => WordOpCode::CmpGe,
                    OpCode::CmpLt => WordOpCode::CmpLt,
                    OpCode::CmpGt => WordOpCode::CmpGt,
                    OpCode::CmpEq => WordOpCode::CmpEq,
                    _ => WordOpCode::CmpEq,
                };
                let imm6 = ((*imm).clamp(0, 63)) as u8;
                words.push(PackedWord::pack(
                    wop,
                    reg_index(pred),
                    reg_index(reg),
                    0,
                    imm6,
                ));
            }
            Instruction::BrFalse { pred, offset } => {
                let target_pc = (pc as isize + *offset) as usize;
                let w_idx = words.len();
                pending_branches.push((w_idx, target_pc, reg_index(pred)));
                words.push(PackedWord::pack(
                    WordOpCode::BrFalse,
                    0,
                    reg_index(pred),
                    0,
                    1,
                ));
            }
            Instruction::BrLoop { .. } => {
                return Err(
                    "unbounded backward BrLoop is forbidden in 32-bit packed nisa (use bounded LOOP_TAKE)"
                        .into(),
                );
            }
            Instruction::AddImm { reg, imm, dst } => {
                words.push(PackedWord::pack(
                    WordOpCode::Add,
                    reg_index(dst),
                    reg_index(reg),
                    0,
                    (*imm).clamp(0, 63) as u8,
                ));
            }
            Instruction::PackAlert { code, val, dst } => {
                words.push(PackedWord::pack(
                    WordOpCode::PackAlert,
                    reg_index(dst),
                    reg_index(val),
                    0,
                    (*code).min(63) as u8,
                ));
            }
            Instruction::BufRead { buf, off, dst } => {
                words.push(PackedWord::pack(
                    WordOpCode::BufRead,
                    reg_index(dst),
                    reg_index(buf),
                    0,
                    (*off).min(63) as u8,
                ));
            }
            Instruction::BufWrite { buf, off, .. } => {
                words.push(PackedWord::pack(
                    WordOpCode::BufWrite,
                    0,
                    reg_index(buf),
                    0,
                    (*off).min(63) as u8,
                ));
            }
            Instruction::LogTraceSlot { slot, val } => {
                let &slot_idx = slot_indices
                    .get(slot.as_str())
                    .ok_or_else(|| format!("unknown trace slot '{slot}'"))?;
                words.push(PackedWord::pack(
                    WordOpCode::LogTrace,
                    0,
                    slot_idx,
                    reg_index(val),
                    0,
                ));
            }
            Instruction::YieldSleep { ms } => {
                let ticks = ((*ms) / 50).clamp(1, 63) as u8;
                words.push(PackedWord::pack(WordOpCode::YieldSleep, 0, 0, 0, ticks));
            }
            Instruction::WakePid1 { reason } => {
                words.push(PackedWord::pack(
                    WordOpCode::WakePid1,
                    0,
                    0,
                    0,
                    (*reason).min(63) as u8,
                ));
            }
            Instruction::HaltOk => {
                words.push(PackedWord::pack(WordOpCode::Ret, 0, 0, 0, 0));
            }
        }
    }

    for (w_idx, orig_target_pc, pred_reg) in pending_branches {
        let target_w_idx = inst_to_word_idx
            .get(orig_target_pc)
            .copied()
            .unwrap_or(words.len().saturating_sub(1));
        let delta = target_w_idx.saturating_sub(w_idx).clamp(1, 63) as u8;
        words[w_idx] = PackedWord::pack(WordOpCode::BrFalse, 0, pred_reg, 0, delta);
    }

    Ok(words)
}
