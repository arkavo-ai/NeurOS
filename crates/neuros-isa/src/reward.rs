//! Composite RLVR reward engine implementing `docs/ARCHITECTURE.md` §7:
//!
//!   R = R_verify + R_task - 1[R_task == 1.0] * (alpha * |op_tokens| + beta * fuel_used)
//!
//! - `R_verify`: -2.0 on `ERR_CAP_DENIED`, -1.0 on other verifier/parse errors, +0.2 on `PASS`.
//! - `R_task`:   +1.0 only when passing BOTH nominal AND all fault-injected fixture checks.
//! - Token/fuel efficiency penalties apply only when `R_task == 1.0`.

use crate::isa::parse_program_asm;
use crate::manifest::{Fixture, HardwarePackManifest, InitialHardwareState};
use crate::verifier::{Verdict, VirtualPiRuntime};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RewardConfig {
    pub alpha: f64,
    pub beta: f64,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            alpha: 0.01,
            beta: 0.001,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RewardBreakdown {
    pub total_reward: f64,
    pub r_verify: f64,
    pub r_task: f64,
    pub token_penalty: f64,
    pub fuel_penalty: f64,
    pub verdict: String,
    pub verifier_detail: String,
    pub shadow_trace: String,
    pub jit_compiled: bool,
    pub nominal_passed: bool,
    pub fault_cases_passed: usize,
    pub fault_cases_total: usize,
    pub task_passed: bool,
    pub op_token_count: i32,
    pub fuel_used: i32,
    pub fuel_limit: i32,
}

pub fn score_program(
    manifest: &HardwarePackManifest,
    program_asm: &str,
    fixture: Option<&Fixture>,
    cfg: RewardConfig,
) -> RewardBreakdown {
    let program = match parse_program_asm(program_asm) {
        Ok(p) => p,
        Err(err) => {
            return RewardBreakdown {
                total_reward: -1.0,
                r_verify: -1.0,
                r_task: 0.0,
                token_penalty: 0.0,
                fuel_penalty: 0.0,
                verdict: "ERR_PARSE".to_string(),
                verifier_detail: err.to_string(),
                shadow_trace: format!("1. parse_failed('{err}') -> JIT compilation aborted"),
                jit_compiled: false,
                nominal_passed: false,
                fault_cases_passed: 0,
                fault_cases_total: fixture.map_or(0, |f| f.fault_cases.len()),
                task_passed: false,
                op_token_count: 0,
                fuel_used: 0,
                fuel_limit: manifest.fuel_limit,
            };
        }
    };

    let default_state = InitialHardwareState::default();
    let (init_state, expect) = match fixture {
        Some(f) => (&f.initial_state, Some(&f.expect)),
        None => (&default_state, None),
    };

    let outcome = VirtualPiRuntime::execute(&program, manifest, init_state, expect);
    let r_verify = match outcome.verdict {
        Verdict::Pass => 0.2,
        Verdict::ErrCapDenied => -2.0,
        Verdict::ErrFuel | Verdict::ErrBounds | Verdict::ErrType => -1.0,
    };

    let fault_cases_total = fixture.map_or(0, |f| f.fault_cases.len());
    let mut fault_cases_passed = 0usize;

    if outcome.verdict == Verdict::Pass {
        if let Some(f) = fixture {
            for fc in &f.fault_cases {
                let f_out = VirtualPiRuntime::execute(
                    &program,
                    manifest,
                    &fc.initial_state,
                    Some(&fc.expect),
                );
                let matched = f_out.verdict.as_str() == fc.expect.verifier_status
                    && (fc.expect.verifier_status != "PASS" || f_out.task_passed);
                if matched {
                    fault_cases_passed += 1;
                }
            }
        }
    }

    let nominal_passed = outcome.verdict == Verdict::Pass && outcome.task_passed;
    let all_faults_ok = fault_cases_passed == fault_cases_total;
    let task_passed = nominal_passed && all_faults_ok;
    let r_task = if task_passed { 1.0 } else { 0.0 };

    let op_token_count = program.op_token_ids.len() as i32;
    let (token_penalty, fuel_penalty) = if task_passed {
        (
            cfg.alpha * f64::from(op_token_count),
            cfg.beta * f64::from(outcome.fuel_used),
        )
    } else {
        (0.0, 0.0)
    };

    let total_reward = r_verify + r_task - token_penalty - fuel_penalty;

    RewardBreakdown {
        total_reward,
        r_verify,
        r_task,
        token_penalty,
        fuel_penalty,
        verdict: outcome.verdict.as_str().to_string(),
        verifier_detail: outcome.detail,
        shadow_trace: outcome.shadow_trace,
        jit_compiled: outcome.jit_compiled,
        nominal_passed,
        fault_cases_passed,
        fault_cases_total,
        task_passed,
        op_token_count,
        fuel_used: outcome.fuel_used,
        fuel_limit: outcome.fuel_limit,
    }
}
