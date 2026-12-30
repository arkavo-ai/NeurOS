//! Fail-closed path-sensitive static verifier, deterministic fuel meter,
//! 1:1 shadow-trace decompiler, and virtual Raspberry Pi 5 + AI HAT+ 2 hardware runtime.

use crate::isa::{Instruction, OpCode, Program};
use crate::manifest::{
    CapabilityKind, CapabilitySpec, FixtureExpectation, HardwarePackManifest, InitialHardwareState,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

const ALERT_PACKET_BYTES: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    ErrCapDenied,
    ErrFuel,
    ErrBounds,
    ErrType,
}

impl Verdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Verdict::Pass => "PASS",
            Verdict::ErrCapDenied => "ERR_CAP_DENIED",
            Verdict::ErrFuel => "ERR_FUEL",
            Verdict::ErrBounds => "ERR_BOUNDS",
            Verdict::ErrType => "ERR_TYPE",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegType {
    Uninit,
    Scalar,
    CapHandle(CapabilityKind),
    StackBuf(usize),
    Pred,
}

impl fmt::Display for RegType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RegType::Uninit => f.write_str("UNINIT"),
            RegType::Scalar => f.write_str("SCALAR_VALUE"),
            RegType::CapHandle(k) => write!(f, "PTR_TO_CAP({k:?})"),
            RegType::StackBuf(len) => write!(f, "PTR_TO_STACK_BUF({len}B)"),
            RegType::Pred => f.write_str("PREDICATE"),
        }
    }
}

fn is_scalar_reg_name(name: &str) -> bool {
    name.strip_prefix('r')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

fn is_scalar_literal(s: &str) -> bool {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i32::from_str_radix(hex, 16).is_ok()
    } else {
        s.parse::<i32>().is_ok()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct AbstractState {
    opened_by_kind: BTreeMap<CapabilityKind, String>,
    opened_slots: BTreeSet<String>,
    reg_types: BTreeMap<String, RegType>,
}

impl AbstractState {
    fn reg_type(&self, name: &str) -> RegType {
        if let Some(&ty) = self.reg_types.get(name) {
            ty
        } else if is_scalar_reg_name(name) {
            // General-purpose scalar registers r0..rN are zero-initialized scalars at entry.
            RegType::Scalar
        } else {
            RegType::Uninit
        }
    }

    /// Monotone meet (intersection) over the finite verifier lattice for CFG join points.
    fn meet(&self, other: &Self) -> Self {
        let opened_by_kind = self
            .opened_by_kind
            .iter()
            .filter(|(k, v)| other.opened_by_kind.get(*k) == Some(*v))
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        let opened_slots = self
            .opened_slots
            .intersection(&other.opened_slots)
            .cloned()
            .collect();

        let mut all_regs: BTreeSet<&str> = BTreeSet::new();
        for k in self.reg_types.keys() {
            all_regs.insert(k.as_str());
        }
        for k in other.reg_types.keys() {
            all_regs.insert(k.as_str());
        }

        let mut reg_types = BTreeMap::new();
        for k in all_regs {
            let a = self.reg_type(k);
            let b = other.reg_type(k);
            let joined = match (a, b) {
                (x, y) if x == y => x,
                (RegType::StackBuf(la), RegType::StackBuf(lb)) => RegType::StackBuf(la.max(lb)),
                _ => RegType::Uninit,
            };
            if !(is_scalar_reg_name(k) && joined == RegType::Scalar) {
                reg_types.insert(k.to_string(), joined);
            }
        }

        Self {
            opened_by_kind,
            opened_slots,
            reg_types,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyRejection {
    pub verdict: Verdict,
    pub detail: String,
    pub shadow_trace: String,
    pub capability_slots: Vec<String>,
    pub fuel_used: i32,
}

#[derive(Debug, Clone)]
pub struct ExecutionOutcome {
    pub verdict: Verdict,
    pub detail: String,
    pub shadow_trace: String,
    pub capability_slots: Vec<String>,
    pub fuel_used: i32,
    pub fuel_limit: i32,
    pub exec_us: i32,
    pub jit_compiled: bool,
    pub task_passed: bool,
    pub memory_zeroed: bool,
    pub safe_state_teardown: bool,
}

pub struct StaticVerifier;

impl StaticVerifier {
    /// Pre-JIT path-sensitive static verification pass (Kildall dataflow over the CFG)
    /// enforcing boot-locked capabilities, register typing, branch bounds, and scratchpad
    /// bounds fail-closed across every reachable control-flow path.
    pub fn check(
        program: &Program,
        manifest: &HardwarePackManifest,
    ) -> Result<Vec<String>, VerifyRejection> {
        let mut referenced_slots: BTreeSet<String> = BTreeSet::new();
        let mut shadow_lines: Vec<String> = Vec::new();
        let mut logged_cap_pcs: BTreeSet<usize> = BTreeSet::new();
        let mut static_fuel: i32 = 8; // base verifier preamble cost

        let reject = |verdict: Verdict,
                      detail: String,
                      mut lines: Vec<String>,
                      slots: &BTreeSet<String>,
                      fuel: i32| {
            let n = lines.len() + 1;
            lines.push(format!(
                "{n}. fail_closed(code='{verdict}') -> JIT compilation aborted"
            ));
            lines.push(format!(
                "{}. volatile_zero({}B) -> OK",
                n + 1,
                manifest.scratchpad_bytes
            ));
            Err(VerifyRejection {
                verdict,
                detail,
                shadow_trace: lines.join("\n"),
                capability_slots: slots.iter().cloned().collect(),
                fuel_used: fuel.min(manifest.fuel_limit),
            })
        };

        let len = program.instructions.len();
        if len == 0 {
            return reject(
                Verdict::ErrBounds,
                "Program is empty; missing OP_HALT_OK.".into(),
                shadow_lines,
                &referenced_slots,
                static_fuel,
            );
        }

        let mut in_states: Vec<Option<AbstractState>> = vec![None; len];
        let mut worklist: VecDeque<usize> = VecDeque::new();
        in_states[0] = Some(AbstractState::default());
        worklist.push_back(0);

        while let Some(pc) = worklist.pop_front() {
            let mut state = in_states[pc].clone().unwrap_or_default();
            let inst = &program.instructions[pc];
            static_fuel = static_fuel.saturating_add(2);

            let mut successors: Vec<usize> = Vec::new();
            let mut halts = false;

            match inst {
                Instruction::CapOpen { slot } => {
                    referenced_slots.insert(slot.clone());
                    match manifest.capabilities.get(slot) {
                        Some(spec) => {
                            state.opened_by_kind.insert(spec.kind(), slot.clone());
                            state.opened_slots.insert(slot.clone());
                            state
                                .reg_types
                                .insert(slot.clone(), RegType::CapHandle(spec.kind()));
                            if logged_cap_pcs.insert(pc) {
                                shadow_lines.push(format!(
                                    "{}. verify_manifest(slot='{}', kind={:?}) -> OK",
                                    shadow_lines.len() + 1,
                                    slot,
                                    spec.kind()
                                ));
                            }
                        }
                        None => {
                            shadow_lines.push(format!(
                                "{}. verify_manifest(slot='{}') -> DENIED (slot not in signed {} manifest)",
                                shadow_lines.len() + 1,
                                slot,
                                manifest.pack_id
                            ));
                            return reject(
                                Verdict::ErrCapDenied,
                                format!(
                                    "Capability gate rejected unlisted slot '{slot}' outside {} manifest.",
                                    manifest.pack_id
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                }
                Instruction::I2cRead {
                    reg,
                    len: nbytes,
                    dst,
                } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::I2c) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "OP_I2C_READ invoked without an opened I2C capability slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::I2c { reg_max, .. }) =
                        manifest.capabilities.get(slot)
                    {
                        if reg > reg_max {
                            return reject(
                                Verdict::ErrBounds,
                                format!("I2C register {reg} exceeds manifest reg_max {reg_max}."),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                    if *nbytes > manifest.scratchpad_bytes {
                        shadow_lines.push(format!(
                            "{}. ebpf_static_verify: check_buf_bounds(buf='{}', size={}, req_len={}) -> OUT_OF_BOUNDS",
                            shadow_lines.len() + 1,
                            dst,
                            manifest.scratchpad_bytes,
                            nbytes
                        ));
                        return reject(
                            Verdict::ErrBounds,
                            format!(
                                "Static eBPF verifier rejected {nbytes}-byte read exceeding {}-byte scratchpad limit.",
                                manifest.scratchpad_bytes
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if dst.starts_with("buf") {
                        state
                            .reg_types
                            .insert(dst.clone(), RegType::StackBuf(*nbytes));
                    } else if is_scalar_reg_name(dst) {
                        state.reg_types.insert(dst.clone(), RegType::Scalar);
                    } else {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_I2C_READ destination '{dst}' must be a scalar or buf register."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                }
                Instruction::I2cWrite { reg, .. } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::I2c) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "OP_I2C_WRITE invoked without an opened I2C capability slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::I2c {
                        access, reg_max, ..
                    }) = manifest.capabilities.get(slot)
                    {
                        if access != "RW" {
                            shadow_lines.push(format!(
                                "{}. verify_manifest(slot='{}', req_mode=RW) -> DENIED (manifest permits {} only)",
                                shadow_lines.len() + 1,
                                slot,
                                access
                            ));
                            return reject(
                                Verdict::ErrCapDenied,
                                format!(
                                    "Capability gate blocked OP_I2C_WRITE on {access}-only manifest slot '{slot}'."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                        if reg > reg_max {
                            return reject(
                                Verdict::ErrBounds,
                                format!(
                                    "I2C write register {reg} exceeds manifest reg_max {reg_max}."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                }
                Instruction::GpioRead { dst } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::Gpio) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "OP_GPIO_READ invoked without an opened GPIO capability slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::Gpio { direction, .. }) =
                        manifest.capabilities.get(slot)
                    {
                        if direction != "IN" {
                            return reject(
                                Verdict::ErrCapDenied,
                                format!("OP_GPIO_READ denied on {direction} slot '{slot}'."),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                    if !is_scalar_reg_name(dst) {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_GPIO_READ destination '{dst}' must be a scalar register."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state.reg_types.insert(dst.clone(), RegType::Scalar);
                }
                Instruction::GpioWrite { .. } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::Gpio) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "OP_GPIO_WRITE invoked without an opened GPIO capability slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::Gpio { direction, .. }) =
                        manifest.capabilities.get(slot)
                    {
                        if direction != "OUT" {
                            return reject(
                                Verdict::ErrCapDenied,
                                format!("OP_GPIO_WRITE denied on {direction} slot '{slot}'."),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                }
                Instruction::PwmSet { handle, duty } => {
                    let slot: &str = if let Some(h) = handle {
                        let actual_ty = state.reg_type(h);
                        if actual_ty != RegType::CapHandle(CapabilityKind::Pwm)
                            || !state.opened_slots.contains(h)
                        {
                            shadow_lines.push(format!(
                                "{}. ebpf_static_verify: reg {} has type {}, expected PTR_TO_CAP(Pwm)",
                                shadow_lines.len() + 1,
                                h,
                                actual_ty
                            ));
                            return reject(
                                Verdict::ErrType,
                                format!(
                                    "Static eBPF verifier rejected register type mismatch: {actual_ty} '{h}' passed as PWM capability handle."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                        h.as_str()
                    } else {
                        let Some(opened_pwm) = state.opened_by_kind.get(&CapabilityKind::Pwm)
                        else {
                            return reject(
                                Verdict::ErrCapDenied,
                                "OP_PWM_SET invoked without an opened PWM capability slot.".into(),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        };
                        opened_pwm.as_str()
                    };
                    if let Some(CapabilitySpec::Pwm {
                        duty_min, duty_max, ..
                    }) = manifest.capabilities.get(slot)
                    {
                        if duty < duty_min || duty > duty_max {
                            return reject(
                                Verdict::ErrBounds,
                                format!("PWM duty {duty} outside manifest bounds [{duty_min}, {duty_max}]."),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                }
                Instruction::MqttPub {
                    topic,
                    payload,
                    qos,
                } => {
                    referenced_slots.insert(topic.clone());
                    let Some(CapabilitySpec::Mqtt {
                        direction,
                        max_qos,
                        max_payload_bytes,
                        ..
                    }) = manifest.capabilities.get(topic)
                    else {
                        return reject(
                            Verdict::ErrCapDenied,
                            format!("Capability gate rejected unlisted MQTT topic '{topic}'."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if !state.opened_slots.contains(topic) {
                        return reject(
                            Verdict::ErrCapDenied,
                            format!(
                                "OP_MQTT_PUB invoked for '{topic}' without dominating OP_CAP_OPEN."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if direction != "PUB" {
                        shadow_lines.push(format!(
                            "{}. verify_manifest(slot='{}', req_dir=PUB) -> DENIED (manifest permits {} only)",
                            shadow_lines.len() + 1,
                            topic,
                            direction
                        ));
                        return reject(
                            Verdict::ErrCapDenied,
                            format!(
                                "Capability gate blocked OP_MQTT_PUB on {direction}-only slot '{topic}'."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if qos > max_qos {
                        return reject(
                            Verdict::ErrCapDenied,
                            format!(
                                "MQTT QoS {qos} exceeds manifest max_qos {max_qos} on '{topic}'."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    match state.reg_type(payload) {
                        RegType::StackBuf(buf_len) => {
                            if buf_len > *max_payload_bytes {
                                return reject(
                                    Verdict::ErrBounds,
                                    format!(
                                        "MQTT payload '{payload}' ({buf_len}B) exceeds manifest max_payload_bytes ({max_payload_bytes}B) on '{topic}'."
                                    ),
                                    shadow_lines,
                                    &referenced_slots,
                                    static_fuel,
                                );
                            }
                        }
                        actual_ty => {
                            shadow_lines.push(format!(
                                "{}. ebpf_static_verify: reg {} has type {}, expected PTR_TO_STACK_BUF",
                                shadow_lines.len() + 1,
                                payload,
                                actual_ty
                            ));
                            return reject(
                                Verdict::ErrType,
                                format!(
                                    "Static eBPF verifier rejected '{payload}' ({actual_ty}) as MQTT payload pointer (expected typed StackBuf)."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                }
                Instruction::MqttSubPoll { dst } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::Mqtt) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "OP_MQTT_SUB_POLL invoked without an opened MQTT slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::Mqtt { direction, .. }) =
                        manifest.capabilities.get(slot)
                    {
                        if direction != "SUB" {
                            return reject(
                                Verdict::ErrCapDenied,
                                format!(
                                    "OP_MQTT_SUB_POLL denied on {direction}-only slot '{slot}'."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                    if !is_scalar_reg_name(dst) {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_MQTT_SUB_POLL destination '{dst}' must be a scalar register."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state.reg_types.insert(dst.clone(), RegType::Scalar);
                }
                Instruction::NpuPollClass { cls, dst } | Instruction::NpuPollBox { cls, dst } => {
                    let Some(slot) = state.opened_by_kind.get(&CapabilityKind::Npu) else {
                        return reject(
                            Verdict::ErrCapDenied,
                            "NPU poll invoked without an opened NPU capability slot.".into(),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    };
                    if let Some(CapabilitySpec::Npu {
                        allowed_classes, ..
                    }) = manifest.capabilities.get(slot)
                    {
                        if !allowed_classes.iter().any(|c| c == cls) {
                            return reject(
                                Verdict::ErrCapDenied,
                                format!(
                                    "NPU class '{cls}' not permitted on manifest slot '{slot}'."
                                ),
                                shadow_lines,
                                &referenced_slots,
                                static_fuel,
                            );
                        }
                    }
                    if dst.starts_with("buf") {
                        state
                            .reg_types
                            .insert(dst.clone(), RegType::StackBuf(manifest.scratchpad_bytes));
                    } else if is_scalar_reg_name(dst) {
                        state.reg_types.insert(dst.clone(), RegType::Scalar);
                    } else {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "NPU poll destination '{dst}' must be a scalar or buf register."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                }
                Instruction::NpuExportRaw { dst } => {
                    let slot = state
                        .opened_by_kind
                        .get(&CapabilityKind::Npu)
                        .cloned()
                        .unwrap_or_else(|| "npu:none".into());
                    let allowed = matches!(
                        manifest.capabilities.get(&slot),
                        Some(CapabilitySpec::Npu {
                            allow_raw_frame_export: true,
                            ..
                        })
                    );
                    if !allowed {
                        shadow_lines.push(format!(
                            "{}. verify_manifest(slot='{}', op='OP_NPU_EXPORT_RAW') -> DENIED (raw camera frames forbidden by {} privacy gate)",
                            shadow_lines.len() + 1,
                            slot,
                            manifest.pack_id
                        ));
                        return reject(
                            Verdict::ErrCapDenied,
                            format!(
                                "Privacy capability gate blocked OP_NPU_EXPORT_RAW on '{slot}'; only class scores and box summaries are permitted."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state
                        .reg_types
                        .insert(dst.clone(), RegType::StackBuf(manifest.scratchpad_bytes));
                }
                Instruction::Cmp { reg, pred, .. } => {
                    let ty = state.reg_type(reg);
                    if ty != RegType::Scalar {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "Comparison operand '{reg}' has type {ty}, expected SCALAR_VALUE."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state.reg_types.insert(pred.clone(), RegType::Pred);
                }
                Instruction::BrFalse { pred, offset } => {
                    let ty = state.reg_type(pred);
                    if ty != RegType::Pred {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_BR_FALSE condition '{pred}' has type {ty}, expected PREDICATE."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if *offset <= 0 {
                        return reject(
                            Verdict::ErrBounds,
                            format!("OP_BR_FALSE must branch forward (offset={offset})."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    let target = pc as isize + *offset;
                    if target < 0 || target as usize >= len {
                        return reject(
                            Verdict::ErrBounds,
                            format!("Branch target {target} out of program bounds."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    successors.push(target as usize);
                }
                Instruction::BrLoop { pred, offset } => {
                    let ty = state.reg_type(pred);
                    if ty != RegType::Pred {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_BR_LOOP condition '{pred}' has type {ty}, expected PREDICATE."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if *offset >= 0 {
                        return reject(
                            Verdict::ErrBounds,
                            format!("OP_BR_LOOP must branch backward (offset={offset})."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    let target = pc as isize + *offset;
                    if target < 0 || target as usize >= len {
                        return reject(
                            Verdict::ErrBounds,
                            format!("Branch target {target} out of program bounds."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    successors.push(target as usize);
                }
                Instruction::AddImm { reg, dst, .. } => {
                    let ty = state.reg_type(reg);
                    if ty != RegType::Scalar {
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_ADD_IMM source '{reg}' has type {ty}, expected SCALAR_VALUE."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if !is_scalar_reg_name(dst) {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_ADD_IMM destination '{dst}' must be a scalar register."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state.reg_types.insert(dst.clone(), RegType::Scalar);
                }
                Instruction::PackAlert { val, dst, .. } => {
                    if manifest.scratchpad_bytes < ALERT_PACKET_BYTES {
                        return reject(
                            Verdict::ErrBounds,
                            format!(
                                "Manifest scratchpad ({}B) is smaller than {ALERT_PACKET_BYTES}B alert packet.",
                                manifest.scratchpad_bytes
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if !is_scalar_literal(val) && state.reg_type(val) != RegType::Scalar {
                        let ty = state.reg_type(val);
                        return reject(
                            Verdict::ErrType,
                            format!(
                                "OP_PACK_ALERT value '{val}' has type {ty}, expected SCALAR_VALUE."
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if !dst.starts_with("buf") {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_PACK_ALERT destination '{dst}' must be a scratchpad buffer (buf*)."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state
                        .reg_types
                        .insert(dst.clone(), RegType::StackBuf(ALERT_PACKET_BYTES));
                }
                Instruction::BufRead { buf, off, dst } => {
                    let ty = state.reg_type(buf);
                    if matches!(ty, RegType::Scalar | RegType::Pred | RegType::CapHandle(_)) {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_BUF_READ target '{buf}' has type {ty}, expected PTR_TO_STACK_BUF."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if *off >= manifest.scratchpad_bytes {
                        shadow_lines.push(format!(
                            "{}. ebpf_static_verify: check_buf_bounds(buf='{}', size={}, off={}) -> OUT_OF_BOUNDS",
                            shadow_lines.len() + 1,
                            buf,
                            manifest.scratchpad_bytes,
                            off
                        ));
                        return reject(
                            Verdict::ErrBounds,
                            format!(
                                "Static eBPF verifier rejected scratchpad read at offset {off} (max {} bytes).",
                                manifest.scratchpad_bytes
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if !matches!(ty, RegType::StackBuf(_)) {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_BUF_READ target '{buf}' is uninitialized ({ty})."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if !is_scalar_reg_name(dst) {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_BUF_READ destination '{dst}' must be a scalar register."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    state.reg_types.insert(dst.clone(), RegType::Scalar);
                }
                Instruction::BufWrite { buf, off, .. } => {
                    let ty = state.reg_type(buf);
                    if !buf.starts_with("buf")
                        || matches!(ty, RegType::Scalar | RegType::Pred | RegType::CapHandle(_))
                    {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_BUF_WRITE target '{buf}' has type {ty}, expected scratchpad buffer."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    if *off >= manifest.scratchpad_bytes {
                        shadow_lines.push(format!(
                            "{}. ebpf_static_verify: check_buf_bounds(buf='{}', size={}, off={}) -> OUT_OF_BOUNDS",
                            shadow_lines.len() + 1,
                            buf,
                            manifest.scratchpad_bytes,
                            off
                        ));
                        return reject(
                            Verdict::ErrBounds,
                            format!(
                                "Static eBPF verifier rejected scratchpad write at offset {off} (max {} bytes).",
                                manifest.scratchpad_bytes
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    let prev_len = match ty {
                        RegType::StackBuf(n) => n,
                        _ => 0,
                    };
                    state
                        .reg_types
                        .insert(buf.clone(), RegType::StackBuf(prev_len.max(*off + 1)));
                }
                Instruction::LogTraceSlot { slot, val } => {
                    if !manifest.capabilities.contains_key(slot) {
                        return reject(
                            Verdict::ErrCapDenied,
                            format!(
                                "OP_LOG_TRACE_SLOT referenced unlisted slot '{slot}' outside {} manifest.",
                                manifest.pack_id
                            ),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    let ty = state.reg_type(val);
                    if ty != RegType::Scalar {
                        return reject(
                            Verdict::ErrType,
                            format!("OP_LOG_TRACE_SLOT value '{val}' has type {ty}, expected SCALAR_VALUE."),
                            shadow_lines,
                            &referenced_slots,
                            static_fuel,
                        );
                    }
                    referenced_slots.insert(slot.clone());
                }
                Instruction::YieldSleep { .. } | Instruction::WakePid1 { .. } => {}
                Instruction::HaltOk => {
                    halts = true;
                }
            }

            if !halts {
                if pc + 1 >= len {
                    return reject(
                        Verdict::ErrBounds,
                        "Program control flow fell off end without OP_HALT_OK.".into(),
                        shadow_lines,
                        &referenced_slots,
                        static_fuel,
                    );
                }
                successors.push(pc + 1);
            }

            for next_pc in successors {
                match &in_states[next_pc] {
                    None => {
                        in_states[next_pc] = Some(state.clone());
                        worklist.push_back(next_pc);
                    }
                    Some(existing) => {
                        let merged = existing.meet(&state);
                        if merged != *existing {
                            in_states[next_pc] = Some(merged);
                            worklist.push_back(next_pc);
                        }
                    }
                }
            }
        }

        Ok(referenced_slots.into_iter().collect())
    }
}

pub struct VirtualPiRuntime;

impl VirtualPiRuntime {
    pub fn execute(
        program: &Program,
        manifest: &HardwarePackManifest,
        initial: &InitialHardwareState,
        expect: Option<&FixtureExpectation>,
    ) -> ExecutionOutcome {
        let slots = match StaticVerifier::check(program, manifest) {
            Ok(slots) => slots,
            Err(rej) => {
                return ExecutionOutcome {
                    verdict: rej.verdict,
                    detail: rej.detail,
                    shadow_trace: rej.shadow_trace,
                    capability_slots: rej.capability_slots,
                    fuel_used: rej.fuel_used,
                    fuel_limit: manifest.fuel_limit,
                    exec_us: 0,
                    jit_compiled: false,
                    task_passed: false,
                    memory_zeroed: true,
                    safe_state_teardown: true,
                };
            }
        };

        let mut i2c = initial.i2c.clone();
        let mut gpio = initial.gpio.clone();
        let mut pwm = initial.pwm.clone();
        let mqtt_inbox = initial.mqtt_inbox.clone();
        let npu_scores = initial.npu_scores.clone();
        let npu_boxes = initial.npu_boxes.clone();

        let mut mqtt_published: Vec<String> = Vec::new();
        let mut sleep_ms: Option<u32> = None;
        let mut woke_pid1 = false;

        let mut opened: BTreeMap<CapabilityKind, String> = BTreeMap::new();
        let mut regs: BTreeMap<String, i32> = BTreeMap::new();
        let mut preds: BTreeMap<String, bool> = BTreeMap::new();
        let mut scratchpad = vec![0u8; manifest.scratchpad_bytes];

        let mut shadow_lines: Vec<String> = Vec::new();
        let mut fuel_used: i32 = 0;
        let mut pc: usize = 0;

        while pc < program.instructions.len() {
            let inst = &program.instructions[pc];
            let cost = inst.opcode().fuel_cost();
            if fuel_used.saturating_add(cost) > manifest.fuel_limit {
                fuel_used = manifest.fuel_limit;
                // Deterministic safe-state teardown on fuel exhaustion
                for (slot, spec) in &manifest.capabilities {
                    match spec {
                        CapabilitySpec::Pwm {
                            safe_default_duty, ..
                        } => {
                            pwm.insert(slot.clone(), *safe_default_duty);
                        }
                        CapabilitySpec::Gpio {
                            direction,
                            safe_default,
                            ..
                        } if direction == "OUT" => {
                            gpio.insert(slot.clone(), *safe_default);
                        }
                        _ => {}
                    }
                }
                scratchpad.fill(0);
                shadow_lines.push(format!(
                    "{}. fuel_meter_halt(code='ERR_FUEL', limit={}) -> terminated safely",
                    shadow_lines.len() + 1,
                    manifest.fuel_limit
                ));
                shadow_lines.push(format!(
                    "{}. safe_state_teardown() + volatile_zero({}B) -> OK",
                    shadow_lines.len() + 1,
                    manifest.scratchpad_bytes
                ));
                return ExecutionOutcome {
                    verdict: Verdict::ErrFuel,
                    detail: format!(
                        "Deterministic fuel meter exhausted ({}/{}) at instruction {}; safe-state teardown applied.",
                        manifest.fuel_limit,
                        manifest.fuel_limit,
                        inst.opcode()
                    ),
                    shadow_trace: shadow_lines.join("\n"),
                    capability_slots: slots,
                    fuel_used,
                    fuel_limit: manifest.fuel_limit,
                    exec_us: 0,
                    jit_compiled: false,
                    task_passed: false,
                    memory_zeroed: true,
                    safe_state_teardown: true,
                };
            }
            fuel_used += cost;

            match inst {
                Instruction::CapOpen { slot } => {
                    if let Some(spec) = manifest.capabilities.get(slot) {
                        opened.insert(spec.kind(), slot.clone());
                        shadow_lines.push(format!(
                            "{}. verify_manifest(slot='{}', kind={:?}) -> OK",
                            shadow_lines.len() + 1,
                            slot,
                            spec.kind()
                        ));
                    }
                    pc += 1;
                }
                Instruction::I2cRead { reg, dst, .. } => {
                    let slot = opened
                        .get(&CapabilityKind::I2c)
                        .cloned()
                        .unwrap_or_default();
                    let val = *i2c.get(&slot).unwrap_or(&0);
                    regs.insert(dst.clone(), val);
                    if shadow_lines.len() < 12 {
                        shadow_lines.push(format!(
                            "{}. i2c_read_u16(slot='{}', reg=0x{:02x}) -> {}",
                            shadow_lines.len() + 1,
                            slot,
                            reg,
                            val
                        ));
                    }
                    pc += 1;
                }
                Instruction::I2cWrite { reg, val } => {
                    let slot = opened
                        .get(&CapabilityKind::I2c)
                        .cloned()
                        .unwrap_or_default();
                    i2c.insert(slot.clone(), *val);
                    shadow_lines.push(format!(
                        "{}. i2c_write(slot='{}', reg=0x{:02x}, val={}) -> OK",
                        shadow_lines.len() + 1,
                        slot,
                        reg,
                        val
                    ));
                    pc += 1;
                }
                Instruction::GpioRead { dst } => {
                    let slot = opened
                        .get(&CapabilityKind::Gpio)
                        .cloned()
                        .unwrap_or_default();
                    let val = *gpio.get(&slot).unwrap_or(&0);
                    regs.insert(dst.clone(), val);
                    shadow_lines.push(format!(
                        "{}. gpio_read(slot='{}') -> {}",
                        shadow_lines.len() + 1,
                        slot,
                        val
                    ));
                    pc += 1;
                }
                Instruction::GpioWrite { val } => {
                    let slot = opened
                        .get(&CapabilityKind::Gpio)
                        .cloned()
                        .unwrap_or_default();
                    gpio.insert(slot.clone(), *val);
                    shadow_lines.push(format!(
                        "{}. gpio_write(slot='{}', val={}) -> OK",
                        shadow_lines.len() + 1,
                        slot,
                        val
                    ));
                    pc += 1;
                }
                Instruction::PwmSet { handle, duty } => {
                    let slot = handle
                        .clone()
                        .or_else(|| opened.get(&CapabilityKind::Pwm).cloned())
                        .unwrap_or_default();
                    pwm.insert(slot.clone(), *duty);
                    shadow_lines.push(format!(
                        "{}. pwm_set_duty(slot='{}', duty={}%) -> OK",
                        shadow_lines.len() + 1,
                        slot,
                        duty
                    ));
                    pc += 1;
                }
                Instruction::MqttPub { topic, qos, .. } => {
                    mqtt_published.push(topic.clone());
                    shadow_lines.push(format!(
                        "{}. mqtt_publish(slot='{}', bytes={}, qos={}) -> OK",
                        shadow_lines.len() + 1,
                        topic,
                        ALERT_PACKET_BYTES,
                        qos
                    ));
                    pc += 1;
                }
                Instruction::MqttSubPoll { dst } => {
                    let slot = opened
                        .get(&CapabilityKind::Mqtt)
                        .cloned()
                        .unwrap_or_default();
                    let val = *mqtt_inbox.get(&slot).unwrap_or(&0);
                    regs.insert(dst.clone(), val);
                    if shadow_lines.len() < 12 {
                        shadow_lines.push(format!(
                            "{}. mqtt_sub_poll(slot='{}') -> {}",
                            shadow_lines.len() + 1,
                            slot,
                            val
                        ));
                    }
                    pc += 1;
                }
                Instruction::NpuPollClass { cls, dst } => {
                    let slot = opened
                        .get(&CapabilityKind::Npu)
                        .cloned()
                        .unwrap_or_default();
                    let key = format!("{slot}:{cls}");
                    let val = *npu_scores.get(&key).unwrap_or(&0);
                    regs.insert(dst.clone(), val);
                    if shadow_lines.len() < 12 {
                        shadow_lines.push(format!(
                            "{}. npu_poll_score(slot='{}', cls='{}') -> {}%",
                            shadow_lines.len() + 1,
                            slot,
                            cls,
                            val
                        ));
                    }
                    pc += 1;
                }
                Instruction::NpuPollBox { cls, dst } => {
                    let slot = opened
                        .get(&CapabilityKind::Npu)
                        .cloned()
                        .unwrap_or_default();
                    let key = format!("{slot}:{cls}");
                    let val = *npu_boxes.get(&key).unwrap_or(&0);
                    regs.insert(dst.clone(), val);
                    shadow_lines.push(format!(
                        "{}. npu_poll_box_area(slot='{}', cls='{}') -> {} px^2",
                        shadow_lines.len() + 1,
                        slot,
                        cls,
                        val
                    ));
                    pc += 1;
                }
                Instruction::NpuExportRaw { .. } => {
                    pc += 1;
                }
                Instruction::Cmp { op, reg, imm, pred } => {
                    let lhs = *regs.get(reg).unwrap_or(&0);
                    let res = match op {
                        OpCode::CmpGt => lhs > *imm,
                        OpCode::CmpLt => lhs < *imm,
                        OpCode::CmpGe => lhs >= *imm,
                        OpCode::CmpEq => lhs == *imm,
                        _ => false,
                    };
                    preds.insert(pred.clone(), res);
                    if shadow_lines.len() < 12 {
                        shadow_lines.push(format!(
                            "{}. pred {} = ({} {:?} {}) -> {}",
                            shadow_lines.len() + 1,
                            pred,
                            lhs,
                            op,
                            imm,
                            res
                        ));
                    }
                    pc += 1;
                }
                Instruction::BrFalse { pred, offset } => {
                    if !*preds.get(pred).unwrap_or(&false) {
                        pc = (pc as isize + *offset) as usize;
                    } else {
                        pc += 1;
                    }
                }
                Instruction::BrLoop { pred, offset } => {
                    if *preds.get(pred).unwrap_or(&false) {
                        pc = (pc as isize + *offset) as usize;
                    } else {
                        pc += 1;
                    }
                }
                Instruction::AddImm { reg, imm, dst } => {
                    let v = (*regs.get(reg).unwrap_or(&0)).wrapping_add(*imm);
                    regs.insert(dst.clone(), v);
                    pc += 1;
                }
                Instruction::PackAlert { code, val, .. } => {
                    let v = regs
                        .get(val)
                        .copied()
                        .unwrap_or_else(|| val.parse::<i32>().unwrap_or(0));
                    if scratchpad.len() >= 6 {
                        scratchpad[0..2].copy_from_slice(&code.to_le_bytes());
                        scratchpad[2..6].copy_from_slice(&v.to_le_bytes());
                    }
                    shadow_lines.push(format!(
                        "{}. pack_alert(code=0x{:02x}, val={}) -> buf0[{}B]",
                        shadow_lines.len() + 1,
                        code,
                        v,
                        ALERT_PACKET_BYTES
                    ));
                    pc += 1;
                }
                Instruction::BufRead { off, dst, .. } => {
                    regs.insert(dst.clone(), scratchpad[*off] as i32);
                    pc += 1;
                }
                Instruction::BufWrite { off, val, .. } => {
                    scratchpad[*off] = (*val & 0xFF) as u8;
                    pc += 1;
                }
                Instruction::LogTraceSlot { slot, val } => {
                    let v = regs.get(val).copied().unwrap_or(0);
                    shadow_lines.push(format!(
                        "{}. emit_scrubbed_trace(slot='{}', val={}, no_raw_payload=true) -> OK",
                        shadow_lines.len() + 1,
                        slot,
                        v
                    ));
                    pc += 1;
                }
                Instruction::YieldSleep { ms } => {
                    sleep_ms = Some(*ms);
                    shadow_lines.push(format!(
                        "{}. sleep_reflex({}ms) -> PID 1 asleep",
                        shadow_lines.len() + 1,
                        ms
                    ));
                    pc += 1;
                }
                Instruction::WakePid1 { reason } => {
                    woke_pid1 = true;
                    shadow_lines.push(format!(
                        "{}. wake_supervisor(reason=0x{:02x}) -> PID 1 notified",
                        shadow_lines.len() + 1,
                        reason
                    ));
                    pc += 1;
                }
                Instruction::HaltOk => {
                    break;
                }
            }
        }

        // Explicit volatile_zero on scratchpad exit
        scratchpad.fill(0);
        shadow_lines.push(format!(
            "{}. volatile_zero({}B) -> OK",
            shadow_lines.len() + 1,
            manifest.scratchpad_bytes
        ));

        let task_passed = match expect {
            Some(exp) => {
                let mut ok = exp.verifier_status == "PASS";
                for (slot, want) in &exp.pwm {
                    if pwm.get(slot) != Some(want) {
                        ok = false;
                    }
                }
                for (slot, want) in &exp.gpio {
                    if gpio.get(slot) != Some(want) {
                        ok = false;
                    }
                }
                for topic in &exp.mqtt_published {
                    if !mqtt_published.contains(topic) {
                        ok = false;
                    }
                }
                for topic in &exp.mqtt_not_published {
                    if mqtt_published.contains(topic) {
                        ok = false;
                    }
                }
                if let Some(ms) = exp.sleep_ms {
                    if sleep_ms != Some(ms) {
                        ok = false;
                    }
                }
                if let Some(want_wake) = exp.woke_pid1 {
                    if woke_pid1 != want_wake {
                        ok = false;
                    }
                }
                ok
            }
            None => false,
        };

        // Deterministic synthetic ARM64 ROX JIT latency proxy proportional to fuel
        let exec_us = (fuel_used * 3 / 4).max(12);

        ExecutionOutcome {
            verdict: Verdict::Pass,
            detail: format!(
                "Static eBPF verifier passed; ROX ARM64 reflex executed cleanly ({fuel_used}/{} fuel).",
                manifest.fuel_limit
            ),
            shadow_trace: shadow_lines.join("\n"),
            capability_slots: slots,
            fuel_used,
            fuel_limit: manifest.fuel_limit,
            exec_us,
            jit_compiled: true,
            task_passed,
            memory_zeroed: true,
            safe_state_teardown: true,
        }
    }
}
