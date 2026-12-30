//! TraceRecord matching `docs/trace-schema.md` (`v0.1`) and on-device PII scrubber.

use crate::isa::{parse_program_asm, ISA_HASH, SCHEMA_VERSION};
use crate::manifest::{Fixture, HardwarePackManifest};
use crate::verifier::VirtualPiRuntime;
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TraceRecord {
    pub episode_id: String,
    pub schema_version: String,
    pub release_tag: String,
    pub generation: String,
    pub isa_hash: String,
    pub hardware_pack: String,
    pub target_mode: String,
    pub task_id: String,
    pub task_prompt: String,
    pub capability_slots: Vec<String>,
    pub op_token_ids: Vec<i32>,
    pub op_token_asm: String,
    pub op_token_count: i32,
    pub shadow_trace: String,
    pub verifier_status: String,
    pub verifier_detail: String,
    pub task_passed: bool,
    pub fuel_used: i32,
    pub fuel_limit: i32,
    pub exec_us: i32,
    pub jit_compiled: bool,
    pub memory_zeroed: bool,
    pub safe_state_teardown: bool,
    pub source: String,
    pub replayed_verified: bool,
    pub contributor_bucket: String,
    pub created_at: String,
}

#[derive(Debug, Error)]
pub enum PiiError {
    #[error("forbidden PII/secret token detected in field '{field}': {reason}")]
    ForbiddenContent {
        field: &'static str,
        reason: &'static str,
    },
}

pub struct PiiScrubber;

fn has_word(lower: &str, needle: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == needle)
}

impl PiiScrubber {
    /// Rejects private/loopback/link-local IPv4 addresses and secret keywords/tokens prior to export.
    pub fn check_text(field: &'static str, text: &str) -> Result<(), PiiError> {
        let lower = text.to_ascii_lowercase();
        for marker in ["password", "hf_", "ghp_", "github_pat_"] {
            if lower.contains(marker) {
                return Err(PiiError::ForbiddenContent {
                    field,
                    reason: "secret/credential marker",
                });
            }
        }
        for word in ["psk", "ssid", "bearer"] {
            if has_word(&lower, word) {
                return Err(PiiError::ForbiddenContent {
                    field,
                    reason: "secret/credential keyword",
                });
            }
        }
        // Lightweight private/loopback/link-local IPv4 detector (zero regex dependency)
        for token in text.split(|c: char| !(c.is_ascii_digit() || c == '.')) {
            let parts: Vec<&str> = token.split('.').collect();
            if parts.len() == 4 && parts.iter().all(|p| p.parse::<u8>().is_ok()) {
                let a: u8 = parts[0].parse().unwrap();
                let b: u8 = parts[1].parse().unwrap();
                let forbidden_ip = a == 10
                    || a == 127
                    || (a == 192 && b == 168)
                    || (a == 172 && (16..=31).contains(&b))
                    || (a == 169 && b == 254);
                if forbidden_ip {
                    return Err(PiiError::ForbiddenContent {
                        field,
                        reason: "private/local IPv4 address",
                    });
                }
            }
        }
        Ok(())
    }

    pub fn validate_record(rec: &TraceRecord) -> Result<(), PiiError> {
        Self::check_text("episode_id", &rec.episode_id)?;
        Self::check_text("schema_version", &rec.schema_version)?;
        Self::check_text("release_tag", &rec.release_tag)?;
        Self::check_text("generation", &rec.generation)?;
        Self::check_text("isa_hash", &rec.isa_hash)?;
        Self::check_text("hardware_pack", &rec.hardware_pack)?;
        Self::check_text("target_mode", &rec.target_mode)?;
        Self::check_text("task_id", &rec.task_id)?;
        Self::check_text("task_prompt", &rec.task_prompt)?;
        for slot in &rec.capability_slots {
            Self::check_text("capability_slots", slot)?;
        }
        Self::check_text("op_token_asm", &rec.op_token_asm)?;
        Self::check_text("shadow_trace", &rec.shadow_trace)?;
        Self::check_text("verifier_status", &rec.verifier_status)?;
        Self::check_text("verifier_detail", &rec.verifier_detail)?;
        Self::check_text("source", &rec.source)?;
        Self::check_text("contributor_bucket", &rec.contributor_bucket)?;
        Self::check_text("created_at", &rec.created_at)?;
        Ok(())
    }
}

/// Formats the current system wall-clock time as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SS+00:00`)
/// using zero external dependencies.
pub fn utc_now_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_unix_utc(secs)
}

fn format_unix_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let secs_of_day = unix_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00")
}

pub fn run_fixture_to_trace(
    manifest: &HardwarePackManifest,
    fixture: &Fixture,
    seq: usize,
    source: &str,
    contributor_bucket: &str,
) -> Result<TraceRecord, String> {
    let now = utc_now_iso8601();
    run_fixture_to_trace_at(manifest, fixture, seq, source, contributor_bucket, &now)
}

pub fn run_fixture_to_trace_at(
    manifest: &HardwarePackManifest,
    fixture: &Fixture,
    seq: usize,
    source: &str,
    contributor_bucket: &str,
    created_at: &str,
) -> Result<TraceRecord, String> {
    let program = parse_program_asm(&fixture.program)
        .map_err(|e| format!("fixture '{}' parse error: {e}", fixture.task_id))?;
    let mut outcome = VirtualPiRuntime::execute(
        &program,
        manifest,
        &fixture.initial_state,
        Some(&fixture.expect),
    );
    if outcome.task_passed {
        for fc in &fixture.fault_cases {
            let f_out =
                VirtualPiRuntime::execute(&program, manifest, &fc.initial_state, Some(&fc.expect));
            let ok = f_out.verdict.as_str() == fc.expect.verifier_status
                && (fc.expect.verifier_status != "PASS" || f_out.task_passed);
            if !ok {
                outcome.task_passed = false;
                break;
            }
        }
    }

    let rec = TraceRecord {
        episode_id: format!("sim-gen0-{}-{:03}", manifest.pack_id, seq),
        schema_version: SCHEMA_VERSION.to_string(),
        release_tag: "sim-v0.1".to_string(),
        generation: "gen-0".to_string(),
        isa_hash: ISA_HASH.to_string(),
        hardware_pack: manifest.pack_id.clone(),
        target_mode: fixture.target_mode.clone(),
        task_id: fixture.task_id.clone(),
        task_prompt: fixture.task_prompt.clone(),
        capability_slots: outcome.capability_slots,
        op_token_count: program.op_token_ids.len() as i32,
        op_token_ids: program.op_token_ids,
        op_token_asm: program.raw_asm,
        shadow_trace: outcome.shadow_trace,
        verifier_status: outcome.verdict.as_str().to_string(),
        verifier_detail: outcome.detail,
        task_passed: outcome.task_passed,
        fuel_used: outcome.fuel_used,
        fuel_limit: outcome.fuel_limit,
        exec_us: outcome.exec_us,
        jit_compiled: outcome.jit_compiled,
        memory_zeroed: outcome.memory_zeroed,
        safe_state_teardown: outcome.safe_state_teardown,
        source: source.to_string(),
        replayed_verified: true,
        contributor_bucket: contributor_bucket.to_string(),
        created_at: created_at.to_string(),
    };

    PiiScrubber::validate_record(&rec).map_err(|e| e.to_string())?;
    Ok(rec)
}
