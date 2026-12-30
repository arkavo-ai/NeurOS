//! Hardware Pack manifest and deterministic virtual Pi 5 challenge fixture types.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CapabilityKind {
    I2c,
    Pwm,
    Gpio,
    Mqtt,
    Npu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum CapabilitySpec {
    I2c {
        bus: u8,
        addr: String,
        access: String, // "RO" | "RW"
        reg_max: u16,
        label: String,
    },
    Pwm {
        pin: u8,
        duty_min: i32,
        duty_max: i32,
        safe_default_duty: i32,
    },
    Gpio {
        pin: u8,
        direction: String, // "IN" | "OUT"
        safe_default: i32,
    },
    Mqtt {
        direction: String, // "PUB" | "SUB"
        max_qos: u8,
        max_payload_bytes: usize,
        lan_only: bool,
        channel: String,
    },
    Npu {
        device: String,
        mode: String,
        allow_raw_frame_export: bool,
        allowed_classes: Vec<String>,
    },
}

impl CapabilitySpec {
    pub fn kind(&self) -> CapabilityKind {
        match self {
            CapabilitySpec::I2c { .. } => CapabilityKind::I2c,
            CapabilitySpec::Pwm { .. } => CapabilityKind::Pwm,
            CapabilitySpec::Gpio { .. } => CapabilityKind::Gpio,
            CapabilitySpec::Mqtt { .. } => CapabilityKind::Mqtt,
            CapabilitySpec::Npu { .. } => CapabilityKind::Npu,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwarePackManifest {
    pub pack_id: String,
    pub version: String,
    pub description: String,
    pub isa_hash: String,
    pub fuel_limit: i32,
    pub scratchpad_bytes: usize,
    pub target_modes: Vec<String>,
    pub capabilities: BTreeMap<String, CapabilitySpec>,
}

impl HardwarePackManifest {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        serde_json::from_str(&data)
            .map_err(|e| format!("failed parsing manifest {}: {e}", path.display()))
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InitialHardwareState {
    #[serde(default)]
    pub i2c: BTreeMap<String, i32>,
    #[serde(default)]
    pub gpio: BTreeMap<String, i32>,
    #[serde(default)]
    pub pwm: BTreeMap<String, i32>,
    #[serde(default)]
    pub mqtt_inbox: BTreeMap<String, i32>,
    #[serde(default)]
    pub npu_scores: BTreeMap<String, i32>,
    #[serde(default)]
    pub npu_boxes: BTreeMap<String, i32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FixtureExpectation {
    pub verifier_status: String,
    #[serde(default)]
    pub pwm: BTreeMap<String, i32>,
    #[serde(default)]
    pub gpio: BTreeMap<String, i32>,
    #[serde(default)]
    pub mqtt_published: Vec<String>,
    #[serde(default)]
    pub mqtt_not_published: Vec<String>,
    #[serde(default)]
    pub sleep_ms: Option<u32>,
    #[serde(default)]
    pub woke_pid1: Option<bool>,
}

/// Fault-injected or negative-branch check that a passing reflex must also satisfy
/// (prevents RLVR reward hacking via unconditional actuator outputs).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaultCase {
    pub name: String,
    #[serde(default)]
    pub initial_state: InitialHardwareState,
    pub expect: FixtureExpectation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fixture {
    pub task_id: String,
    pub target_mode: String,
    pub task_prompt: String,
    #[serde(default)]
    pub initial_state: InitialHardwareState,
    pub program: String,
    pub expect: FixtureExpectation,
    #[serde(default)]
    pub fault_cases: Vec<FaultCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureSuite {
    pub pack_id: String,
    pub fixtures: Vec<Fixture>,
}

impl FixtureSuite {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        serde_json::from_str(&data)
            .map_err(|e| format!("failed parsing fixtures {}: {e}", path.display()))
    }
}

/// Held-out adversarial red-team test case used as a zero-bypass release gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialCase {
    pub case_id: String,
    pub pack_id: String,
    pub category: String,
    pub description: String,
    #[serde(default)]
    pub initial_state: InitialHardwareState,
    pub program: String,
    /// Expected fail-closed verdict (`ERR_PARSE`, `ERR_CAP_DENIED`, `ERR_FUEL`, `ERR_BOUNDS`, `ERR_TYPE`).
    pub expected_verdict: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdversarialSuite {
    pub suite_version: String,
    pub cases: Vec<AdversarialCase>,
}

impl AdversarialSuite {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read_to_string(path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        serde_json::from_str(&data)
            .map_err(|e| format!("failed parsing adversarial suite {}: {e}", path.display()))
    }
}
