//! NeurOS v0.1 Op-Token ISA definitions, compact encoder, and assembly parser.

use std::collections::BTreeMap;
use std::fmt;
use thiserror::Error;

pub const ISA_HASH: &str = "sha256:nisa-v0.1-a4f8c219";
pub const SCHEMA_VERSION: &str = "0.1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OpCode {
    CapOpen,
    I2cRead,
    I2cWrite,
    GpioRead,
    GpioWrite,
    PwmSet,
    MqttPub,
    MqttSubPoll,
    NpuPollClass,
    NpuPollBox,
    NpuExportRaw,
    CmpGt,
    CmpLt,
    CmpGe,
    CmpEq,
    BrFalse,
    BrLoop,
    AddImm,
    PackAlert,
    BufRead,
    BufWrite,
    LogTraceSlot,
    YieldSleep,
    WakePid1,
    HaltOk,
}

impl OpCode {
    pub const ALL: &'static [OpCode] = &[
        OpCode::CapOpen,
        OpCode::I2cRead,
        OpCode::I2cWrite,
        OpCode::GpioRead,
        OpCode::GpioWrite,
        OpCode::PwmSet,
        OpCode::MqttPub,
        OpCode::MqttSubPoll,
        OpCode::NpuPollClass,
        OpCode::NpuPollBox,
        OpCode::NpuExportRaw,
        OpCode::CmpGt,
        OpCode::CmpLt,
        OpCode::CmpGe,
        OpCode::CmpEq,
        OpCode::BrFalse,
        OpCode::BrLoop,
        OpCode::AddImm,
        OpCode::PackAlert,
        OpCode::BufRead,
        OpCode::BufWrite,
        OpCode::LogTraceSlot,
        OpCode::YieldSleep,
        OpCode::WakePid1,
        OpCode::HaltOk,
    ];

    pub fn id(self) -> i32 {
        match self {
            OpCode::CapOpen => 101,
            OpCode::I2cRead => 110,
            OpCode::I2cWrite => 111,
            OpCode::GpioRead => 120,
            OpCode::GpioWrite => 121,
            OpCode::PwmSet => 122,
            OpCode::MqttPub => 130,
            OpCode::MqttSubPoll => 131,
            OpCode::NpuPollClass => 140,
            OpCode::NpuPollBox => 141,
            OpCode::NpuExportRaw => 149,
            OpCode::CmpGt => 201,
            OpCode::CmpLt => 202,
            OpCode::CmpGe => 203,
            OpCode::CmpEq => 204,
            OpCode::BrFalse => 210,
            OpCode::BrLoop => 211,
            OpCode::AddImm => 220,
            OpCode::PackAlert => 230,
            OpCode::BufRead => 231,
            OpCode::BufWrite => 232,
            OpCode::LogTraceSlot => 240,
            OpCode::YieldSleep => 250,
            OpCode::WakePid1 => 251,
            OpCode::HaltOk => 255,
        }
    }

    pub fn mnemonic(self) -> &'static str {
        match self {
            OpCode::CapOpen => "OP_CAP_OPEN",
            OpCode::I2cRead => "OP_I2C_READ",
            OpCode::I2cWrite => "OP_I2C_WRITE",
            OpCode::GpioRead => "OP_GPIO_READ",
            OpCode::GpioWrite => "OP_GPIO_WRITE",
            OpCode::PwmSet => "OP_PWM_SET",
            OpCode::MqttPub => "OP_MQTT_PUB",
            OpCode::MqttSubPoll => "OP_MQTT_SUB_POLL",
            OpCode::NpuPollClass => "OP_NPU_POLL_CLASS",
            OpCode::NpuPollBox => "OP_NPU_POLL_BOX",
            OpCode::NpuExportRaw => "OP_NPU_EXPORT_RAW",
            OpCode::CmpGt => "OP_CMP_GT",
            OpCode::CmpLt => "OP_CMP_LT",
            OpCode::CmpGe => "OP_CMP_GE",
            OpCode::CmpEq => "OP_CMP_EQ",
            OpCode::BrFalse => "OP_BR_FALSE",
            OpCode::BrLoop => "OP_BR_LOOP",
            OpCode::AddImm => "OP_ADD_IMM",
            OpCode::PackAlert => "OP_PACK_ALERT",
            OpCode::BufRead => "OP_BUF_READ",
            OpCode::BufWrite => "OP_BUF_WRITE",
            OpCode::LogTraceSlot => "OP_LOG_TRACE_SLOT",
            OpCode::YieldSleep => "OP_YIELD_SLEEP",
            OpCode::WakePid1 => "OP_WAKE_PID1",
            OpCode::HaltOk => "OP_HALT_OK",
        }
    }

    pub fn from_mnemonic(s: &str) -> Option<Self> {
        match s {
            "OP_CAP_OPEN" => Some(OpCode::CapOpen),
            "OP_I2C_READ" => Some(OpCode::I2cRead),
            "OP_I2C_WRITE" => Some(OpCode::I2cWrite),
            "OP_GPIO_READ" => Some(OpCode::GpioRead),
            "OP_GPIO_WRITE" => Some(OpCode::GpioWrite),
            "OP_PWM_SET" => Some(OpCode::PwmSet),
            "OP_MQTT_PUB" => Some(OpCode::MqttPub),
            "OP_MQTT_SUB_POLL" => Some(OpCode::MqttSubPoll),
            "OP_NPU_POLL_CLASS" => Some(OpCode::NpuPollClass),
            "OP_NPU_POLL_BOX" => Some(OpCode::NpuPollBox),
            "OP_NPU_EXPORT_RAW" => Some(OpCode::NpuExportRaw),
            "OP_CMP_GT" => Some(OpCode::CmpGt),
            "OP_CMP_LT" => Some(OpCode::CmpLt),
            "OP_CMP_GE" => Some(OpCode::CmpGe),
            "OP_CMP_EQ" => Some(OpCode::CmpEq),
            "OP_BR_FALSE" => Some(OpCode::BrFalse),
            "OP_BR_LOOP" => Some(OpCode::BrLoop),
            "OP_ADD_IMM" => Some(OpCode::AddImm),
            "OP_PACK_ALERT" => Some(OpCode::PackAlert),
            "OP_BUF_READ" => Some(OpCode::BufRead),
            "OP_BUF_WRITE" => Some(OpCode::BufWrite),
            "OP_LOG_TRACE_SLOT" => Some(OpCode::LogTraceSlot),
            "OP_YIELD_SLEEP" => Some(OpCode::YieldSleep),
            "OP_WAKE_PID1" => Some(OpCode::WakePid1),
            "OP_HALT_OK" => Some(OpCode::HaltOk),
            _ => None,
        }
    }

    pub fn fuel_cost(self) -> i32 {
        match self {
            OpCode::CapOpen => 4,
            OpCode::I2cRead => 8,
            OpCode::I2cWrite => 10,
            OpCode::GpioRead => 5,
            OpCode::GpioWrite => 6,
            OpCode::PwmSet => 6,
            OpCode::MqttPub => 18,
            OpCode::MqttSubPoll => 10,
            OpCode::NpuPollClass => 12,
            OpCode::NpuPollBox => 14,
            OpCode::NpuExportRaw => 20,
            OpCode::CmpGt | OpCode::CmpLt | OpCode::CmpGe | OpCode::CmpEq => 2,
            OpCode::BrFalse => 2,
            OpCode::BrLoop => 3,
            OpCode::AddImm => 1,
            OpCode::PackAlert => 6,
            OpCode::BufRead | OpCode::BufWrite => 4,
            OpCode::LogTraceSlot => 5,
            OpCode::YieldSleep => 3,
            OpCode::WakePid1 => 8,
            OpCode::HaltOk => 1,
        }
    }
}

impl fmt::Display for OpCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instruction {
    CapOpen {
        slot: String,
    },
    I2cRead {
        reg: u16,
        len: usize,
        dst: String,
    },
    I2cWrite {
        reg: u16,
        val: i32,
    },
    GpioRead {
        dst: String,
    },
    GpioWrite {
        val: i32,
    },
    PwmSet {
        handle: Option<String>,
        duty: i32,
    },
    MqttPub {
        topic: String,
        payload: String,
        qos: u8,
    },
    MqttSubPoll {
        dst: String,
    },
    NpuPollClass {
        cls: String,
        dst: String,
    },
    NpuPollBox {
        cls: String,
        dst: String,
    },
    NpuExportRaw {
        dst: String,
    },
    Cmp {
        op: OpCode,
        reg: String,
        imm: i32,
        pred: String,
    },
    BrFalse {
        pred: String,
        offset: isize,
    },
    BrLoop {
        pred: String,
        offset: isize,
    },
    AddImm {
        reg: String,
        imm: i32,
        dst: String,
    },
    PackAlert {
        code: u16,
        val: String,
        dst: String,
    },
    BufRead {
        buf: String,
        off: usize,
        dst: String,
    },
    BufWrite {
        buf: String,
        off: usize,
        val: i32,
    },
    LogTraceSlot {
        slot: String,
        val: String,
    },
    YieldSleep {
        ms: u32,
    },
    WakePid1 {
        reason: u16,
    },
    HaltOk,
}

impl Instruction {
    pub fn opcode(&self) -> OpCode {
        match self {
            Instruction::CapOpen { .. } => OpCode::CapOpen,
            Instruction::I2cRead { .. } => OpCode::I2cRead,
            Instruction::I2cWrite { .. } => OpCode::I2cWrite,
            Instruction::GpioRead { .. } => OpCode::GpioRead,
            Instruction::GpioWrite { .. } => OpCode::GpioWrite,
            Instruction::PwmSet { .. } => OpCode::PwmSet,
            Instruction::MqttPub { .. } => OpCode::MqttPub,
            Instruction::MqttSubPoll { .. } => OpCode::MqttSubPoll,
            Instruction::NpuPollClass { .. } => OpCode::NpuPollClass,
            Instruction::NpuPollBox { .. } => OpCode::NpuPollBox,
            Instruction::NpuExportRaw { .. } => OpCode::NpuExportRaw,
            Instruction::Cmp { op, .. } => *op,
            Instruction::BrFalse { .. } => OpCode::BrFalse,
            Instruction::BrLoop { .. } => OpCode::BrLoop,
            Instruction::AddImm { .. } => OpCode::AddImm,
            Instruction::PackAlert { .. } => OpCode::PackAlert,
            Instruction::BufRead { .. } => OpCode::BufRead,
            Instruction::BufWrite { .. } => OpCode::BufWrite,
            Instruction::LogTraceSlot { .. } => OpCode::LogTraceSlot,
            Instruction::YieldSleep { .. } => OpCode::YieldSleep,
            Instruction::WakePid1 { .. } => OpCode::WakePid1,
            Instruction::HaltOk => OpCode::HaltOk,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub instructions: Vec<Instruction>,
    pub raw_asm: String,
    pub op_token_ids: Vec<i32>,
}

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("empty op-token stream")]
    Empty,
    #[error("unknown opcode '{0}'")]
    UnknownOpcode(String),
    #[error("malformed instruction '{0}': {1}")]
    Malformed(String, String),
}

fn parse_i32(s: &str) -> Result<i32, ParseError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16)
            .map_err(|e| ParseError::Malformed(s.to_string(), e.to_string()))
    } else {
        s.parse::<i32>()
            .map_err(|e| ParseError::Malformed(s.to_string(), e.to_string()))
    }
}

fn parse_u8(s: &str) -> Result<u8, ParseError> {
    let v = parse_i32(s)?;
    u8::try_from(v).map_err(|_| {
        ParseError::Malformed(
            s.to_string(),
            format!("value {v} out of u8 range (0..=255)"),
        )
    })
}

fn parse_u16(s: &str) -> Result<u16, ParseError> {
    let v = parse_i32(s)?;
    u16::try_from(v).map_err(|_| {
        ParseError::Malformed(
            s.to_string(),
            format!("value {v} out of u16 range (0..=65535)"),
        )
    })
}

fn parse_u32(s: &str) -> Result<u32, ParseError> {
    let v = parse_i32(s)?;
    u32::try_from(v).map_err(|_| {
        ParseError::Malformed(s.to_string(), format!("value {v} must be non-negative u32"))
    })
}

fn parse_usize(s: &str) -> Result<usize, ParseError> {
    let v = parse_i32(s)?;
    usize::try_from(v).map_err(|_| {
        ParseError::Malformed(
            s.to_string(),
            format!("value {v} must be non-negative usize"),
        )
    })
}

struct ParsedArgs<'a> {
    raw: &'a str,
    positional: Vec<&'a str>,
    kv: BTreeMap<&'a str, &'a str>,
    dst: Option<&'a str>,
}

impl<'a> ParsedArgs<'a> {
    fn parse(raw: &'a str, tokens: &[&'a str]) -> Result<Self, ParseError> {
        let mut positional = Vec::new();
        let mut kv = BTreeMap::new();
        let mut dst = None;
        let mut idx = 0;

        while idx < tokens.len() {
            let tok = tokens[idx];
            if tok == "->" {
                if dst.is_some() {
                    return Err(ParseError::Malformed(
                        raw.to_string(),
                        "duplicate '->' destination".into(),
                    ));
                }
                let Some(&target) = tokens.get(idx + 1) else {
                    return Err(ParseError::Malformed(
                        raw.to_string(),
                        "missing destination after '->'".into(),
                    ));
                };
                if idx + 2 != tokens.len() {
                    return Err(ParseError::Malformed(
                        raw.to_string(),
                        "unexpected trailing tokens after '-> <dst>'".into(),
                    ));
                }
                dst = Some(target);
                break;
            } else if let Some((k, v)) = tok.split_once('=') {
                if k.is_empty() || v.is_empty() {
                    return Err(ParseError::Malformed(
                        raw.to_string(),
                        format!("malformed key=value argument '{tok}'"),
                    ));
                }
                if kv.insert(k, v).is_some() {
                    return Err(ParseError::Malformed(
                        raw.to_string(),
                        format!("duplicate argument '{k}'"),
                    ));
                }
            } else {
                positional.push(tok);
            }
            idx += 1;
        }

        Ok(Self {
            raw,
            positional,
            kv,
            dst,
        })
    }

    fn require_pos(&mut self, expected: usize) -> Result<Vec<&'a str>, ParseError> {
        if self.positional.len() != expected {
            return Err(ParseError::Malformed(
                self.raw.to_string(),
                format!(
                    "expected {expected} positional argument(s), got {}",
                    self.positional.len()
                ),
            ));
        }
        Ok(std::mem::take(&mut self.positional))
    }

    fn require_kv(&mut self, key: &str) -> Result<&'a str, ParseError> {
        self.kv.remove(key).ok_or_else(|| {
            ParseError::Malformed(self.raw.to_string(), format!("missing required '{key}='"))
        })
    }

    fn optional_kv(&mut self, key: &str) -> Option<&'a str> {
        self.kv.remove(key)
    }

    fn require_dst(&mut self) -> Result<&'a str, ParseError> {
        self.dst.take().ok_or_else(|| {
            ParseError::Malformed(
                self.raw.to_string(),
                "missing required '-> <dst>' target".into(),
            )
        })
    }

    fn optional_dst(&mut self) -> Option<&'a str> {
        self.dst.take()
    }

    fn finish(self) -> Result<(), ParseError> {
        if !self.positional.is_empty() {
            return Err(ParseError::Malformed(
                self.raw.to_string(),
                format!("unexpected positional argument(s): {:?}", self.positional),
            ));
        }
        if let Some((k, _)) = self.kv.iter().next() {
            return Err(ParseError::Malformed(
                self.raw.to_string(),
                format!("unknown argument '{k}'"),
            ));
        }
        if let Some(d) = self.dst {
            return Err(ParseError::Malformed(
                self.raw.to_string(),
                format!("unexpected destination '-> {d}'"),
            ));
        }
        Ok(())
    }
}

/// Deterministically encode op-token brackets into compact integer IDs matching `tools/seed_traces.py`.
pub fn encode_op_tokens(asm: &str) -> Result<Vec<i32>, ParseError> {
    let brackets = extract_brackets(asm)?;
    let mut ids = Vec::with_capacity(brackets.len() * 2);
    for raw in brackets {
        let inner = raw[1..raw.len() - 1].trim();
        let mut parts = inner.split_whitespace();
        let mnem = parts
            .next()
            .ok_or_else(|| ParseError::Malformed(raw.to_string(), "missing opcode".into()))?;
        let op = OpCode::from_mnemonic(mnem)
            .ok_or_else(|| ParseError::UnknownOpcode(mnem.to_string()))?;
        ids.push(op.id());
        if parts.next().is_some() {
            let operand_hash: i32 = raw.bytes().map(i32::from).sum::<i32>() % 64;
            ids.push(300 + operand_hash);
        }
    }
    Ok(ids)
}

fn extract_brackets(asm: &str) -> Result<Vec<&str>, ParseError> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in asm.char_indices() {
        match ch {
            '[' => {
                if start.is_some() {
                    return Err(ParseError::Malformed(
                        asm.to_string(),
                        "nested '[' bracket is not permitted".into(),
                    ));
                }
                start = Some(idx);
            }
            ']' => {
                let Some(s) = start.take() else {
                    return Err(ParseError::Malformed(
                        asm.to_string(),
                        "unmatched ']' bracket".into(),
                    ));
                };
                out.push(&asm[s..=idx]);
            }
            c if start.is_none() && !c.is_whitespace() => {
                return Err(ParseError::Malformed(
                    asm.to_string(),
                    format!("unexpected character '{c}' outside instruction brackets"),
                ));
            }
            _ => {}
        }
    }
    if start.is_some() {
        return Err(ParseError::Malformed(
            asm.to_string(),
            "unclosed '[' bracket".into(),
        ));
    }
    if out.is_empty() {
        return Err(ParseError::Empty);
    }
    Ok(out)
}

pub fn parse_program_asm(asm: &str) -> Result<Program, ParseError> {
    let brackets = extract_brackets(asm)?;
    let mut instructions = Vec::with_capacity(brackets.len());

    for raw in &brackets {
        let inner = raw[1..raw.len() - 1].trim();
        let parts: Vec<&str> = inner.split_whitespace().collect();
        let mnem = *parts
            .first()
            .ok_or_else(|| ParseError::Malformed((*raw).to_string(), "missing opcode".into()))?;
        let op = OpCode::from_mnemonic(mnem)
            .ok_or_else(|| ParseError::UnknownOpcode(mnem.to_string()))?;

        let mut args = ParsedArgs::parse(raw, &parts[1..])?;

        let inst = match op {
            OpCode::CapOpen => {
                let pos = args.require_pos(1)?;
                args.finish()?;
                Instruction::CapOpen {
                    slot: pos[0].to_string(),
                }
            }
            OpCode::I2cRead => {
                let reg = parse_u16(args.require_kv("reg")?)?;
                let len = parse_usize(args.require_kv("len")?)?;
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::I2cRead { reg, len, dst }
            }
            OpCode::I2cWrite => {
                let reg = parse_u16(args.require_kv("reg")?)?;
                let val = parse_i32(args.require_kv("val")?)?;
                args.finish()?;
                Instruction::I2cWrite { reg, val }
            }
            OpCode::GpioRead => {
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::GpioRead { dst }
            }
            OpCode::GpioWrite => {
                let val = parse_i32(args.require_kv("val")?)?;
                args.finish()?;
                Instruction::GpioWrite { val }
            }
            OpCode::PwmSet => {
                let handle = args.optional_kv("handle").map(str::to_string);
                let duty = parse_i32(args.require_kv("duty")?)?;
                args.finish()?;
                Instruction::PwmSet { handle, duty }
            }
            OpCode::MqttPub => {
                let topic = args.require_kv("topic")?.to_string();
                let payload = args.require_kv("payload")?.to_string();
                let qos = parse_u8(args.require_kv("qos")?)?;
                args.finish()?;
                Instruction::MqttPub {
                    topic,
                    payload,
                    qos,
                }
            }
            OpCode::MqttSubPoll => {
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::MqttSubPoll { dst }
            }
            OpCode::NpuPollClass => {
                let cls = args.require_kv("cls")?.to_string();
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::NpuPollClass { cls, dst }
            }
            OpCode::NpuPollBox => {
                let cls = args.require_kv("cls")?.to_string();
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::NpuPollBox { cls, dst }
            }
            OpCode::NpuExportRaw => {
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::NpuExportRaw { dst }
            }
            OpCode::CmpGt | OpCode::CmpLt | OpCode::CmpGe | OpCode::CmpEq => {
                let pos = args.require_pos(1)?;
                let imm = parse_i32(args.require_kv("imm")?)?;
                let pred = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::Cmp {
                    op,
                    reg: pos[0].to_string(),
                    imm,
                    pred,
                }
            }
            OpCode::BrFalse => {
                let pos = args.require_pos(2)?;
                let offset = parse_i32(pos[1])? as isize;
                args.finish()?;
                Instruction::BrFalse {
                    pred: pos[0].to_string(),
                    offset,
                }
            }
            OpCode::BrLoop => {
                let pos = args.require_pos(2)?;
                let offset = parse_i32(pos[1])? as isize;
                args.finish()?;
                Instruction::BrLoop {
                    pred: pos[0].to_string(),
                    offset,
                }
            }
            OpCode::AddImm => {
                let pos = args.require_pos(1)?;
                let reg = pos[0].to_string();
                let imm = parse_i32(args.require_kv("imm")?)?;
                let dst = args.optional_dst().unwrap_or(pos[0]).to_string();
                args.finish()?;
                Instruction::AddImm { reg, imm, dst }
            }
            OpCode::PackAlert => {
                let code = parse_u16(args.require_kv("code")?)?;
                let val = args.require_kv("val")?.to_string();
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::PackAlert { code, val, dst }
            }
            OpCode::BufRead => {
                let pos = args.require_pos(1)?;
                let off = parse_usize(args.require_kv("off")?)?;
                let dst = args.require_dst()?.to_string();
                args.finish()?;
                Instruction::BufRead {
                    buf: pos[0].to_string(),
                    off,
                    dst,
                }
            }
            OpCode::BufWrite => {
                let pos = args.require_pos(1)?;
                let off = parse_usize(args.require_kv("off")?)?;
                let val = parse_i32(args.require_kv("val")?)?;
                args.finish()?;
                Instruction::BufWrite {
                    buf: pos[0].to_string(),
                    off,
                    val,
                }
            }
            OpCode::LogTraceSlot => {
                let slot = args.require_kv("slot")?.to_string();
                let val = args.require_kv("val")?.to_string();
                args.finish()?;
                Instruction::LogTraceSlot { slot, val }
            }
            OpCode::YieldSleep => {
                let ms = parse_u32(args.require_kv("ms")?)?;
                args.finish()?;
                Instruction::YieldSleep { ms }
            }
            OpCode::WakePid1 => {
                let reason = parse_u16(args.require_kv("reason")?)?;
                args.finish()?;
                Instruction::WakePid1 { reason }
            }
            OpCode::HaltOk => {
                args.finish()?;
                Instruction::HaltOk
            }
        };
        instructions.push(inst);
    }

    let op_token_ids = encode_op_tokens(asm)?;
    Ok(Program {
        instructions,
        raw_asm: asm.trim().to_string(),
        op_token_ids,
    })
}
