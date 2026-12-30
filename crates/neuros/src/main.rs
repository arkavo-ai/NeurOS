//! `neuros` — Canonical NeurOS RAM-native verifier and runtime.
//!
//! Runs with a pluggable hardware backend (`--hal virtual` by default on desktop/CI/H200,
//! `--hal pi5` on Raspberry Pi 5 hardware) over the exact Rust static verifier,
//! `torg-mask`-style FSM logit masker, Hardware Pack fixtures, RLVR reward engine,
//! adversarial release gate, manifest signing/verification, offline replay gate,
//! and native Zstd Parquet export (`docs/trace-schema.md`).

mod manifest_cmd;
mod parquet_io;

use clap::{Parser, Subcommand, ValueEnum};
use manifest_cmd::{
    build_generation_manifest, generate_os_list_v4, verify_generation_manifest, BuildManifestArgs,
    OsListArgs,
};
use neuros_isa::{
    canonical_word_isa_hash, parse_program_asm, run_fixture_to_trace, run_fixture_to_trace_at,
    score_program, AdversarialSuite, ConstrainedDecoder, FixtureSuite, FsmToken,
    HardwarePackManifest, InitialHardwareState, OpCode, PackedVerifier, PiiScrubber,
    ProgramBuilder, RewardConfig, StaticVerifier, TokenMapping, TraceRecord, VirtualPiRuntime,
    ISA_HASH, SCHEMA_VERSION,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum HalMode {
    /// Deterministic virtual Raspberry Pi 5 + AI HAT+ 2 hardware backend (desktop / CI / H200).
    Virtual,
    /// Native Raspberry Pi 5 Ring-0 kernel backend (/dev/neuro0).
    Pi5,
}

#[derive(Parser)]
#[command(
    name = "neuros",
    version,
    about = "NeurOS RAM-native verifier and runtime (--hal virtual / --hal pi5): fail-closed Rust verifier, Hardware Pack fixtures, RLVR reward engine, replay gate, and Parquet export."
)]
struct Cli {
    /// Hardware Abstraction Layer backend (`virtual` by default; `pi5` requires /dev/neuro0).
    #[arg(long, global = true, value_enum, default_value_t = HalMode::Virtual)]
    hal: HalMode,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// List available Hardware Packs, boot-locked capability slots, and fixture counts.
    ListPacks {
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
    },
    /// Execute Hardware Pack fixtures through the fail-closed verifier and virtual Pi 5 runtime.
    Run {
        /// Hardware Pack ID (e.g. env-i2c-v1, lan-mqtt-v1, hat2-vision-v1).
        #[arg(long, conflicts_with = "all")]
        pack: Option<String>,
        /// Run all Hardware Packs under --packs-dir.
        #[arg(long, default_value_t = false, conflicts_with = "pack")]
        all: bool,
        /// Optional single fixture task_id filter.
        #[arg(long)]
        fixture: Option<String>,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
        /// Export verified traces as Zstd Apache Parquet conforming to docs/trace-schema.md.
        #[arg(long)]
        export_parquet: Option<PathBuf>,
        /// Export verified traces as newline-delimited JSON.
        #[arg(long)]
        export_jsonl: Option<PathBuf>,
        /// Contributor bucket tag for exported traces.
        #[arg(long, default_value = "local-virtual")]
        contributor: String,
        /// Optional explicit ISO-8601 UTC timestamp for deterministic exports (defaults to current UTC).
        #[arg(long)]
        created_at: Option<String>,
        /// Suppress per-episode shadow trace output (print summary table only).
        #[arg(long, default_value_t = false)]
        quiet: bool,
    },
    /// Score an op-token program using the composite RLVR reward engine (nominal + fault-injected checks).
    Score {
        /// Hardware Pack ID (e.g. env-i2c-v1).
        #[arg(long)]
        pack: String,
        /// Optional fixture task_id for nominal + fault-injection evaluation.
        #[arg(long)]
        task_id: Option<String>,
        /// Op-token assembly program to score.
        #[arg(long)]
        program: String,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
        #[arg(long, default_value_t = 0.01)]
        alpha: f64,
        #[arg(long, default_value_t = 0.001)]
        beta: f64,
        /// Emit machine-readable JSON breakdown.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Run the held-out adversarial red-team release gate (fails if any bypass occurs).
    AuditAdversarial {
        /// Path to adversarial suite JSON.
        #[arg(long, default_value = "packs/adversarial-suite.json")]
        suite: PathBuf,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
        /// Emit machine-readable JSON audit report.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Offline deterministic replay gate: strip untrusted flags, dedup, filter clusters, enforce caps & PII checks.
    Replay {
        /// Input untrusted trace file (.parquet or .jsonl).
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
        /// Optional destination for re-verified Zstd Parquet output.
        #[arg(long)]
        output: Option<PathBuf>,
        /// Optional per-contributor episode cap for ingestion weight limiting.
        #[arg(long)]
        max_per_contributor: Option<usize>,
        /// Deduplicate episodes by episode_id on ingest.
        #[arg(long, default_value_t = false)]
        dedup_episodes: bool,
        /// Optional per-(contributor, pack, prompt) cluster cap to block prompt-poisoning floods.
        #[arg(long)]
        max_per_prompt_cluster: Option<usize>,
        /// Optional path to write JSON replay statistics.
        #[arg(long)]
        stats_json: Option<PathBuf>,
    },
    /// Demonstrate zero-parser `torg-mask`-style FSM logit masking, 32-bit packing, and verification.
    MaskDemo {
        #[arg(long, default_value = "env-i2c-v1")]
        pack: String,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
    },
    /// Build/verify sealed Generation manifests (`generation.json`) and Imager V4 `os_list.json`.
    Manifest {
        #[command(subcommand)]
        action: ManifestAction,
    },
}

#[derive(Subcommand)]
enum ManifestAction {
    /// Build a canonical `generation.json` manifest from real build artifacts.
    Build {
        #[arg(long)]
        gen_id: String,
        #[arg(long, default_value = "pi5-hat2")]
        target: String,
        #[arg(long)]
        git_commit: String,
        #[arg(long, default_value = "6.18.4-neuros-4k")]
        kernel_release: String,
        #[arg(long)]
        boot_img: PathBuf,
        #[arg(long)]
        erofs_img: PathBuf,
        #[arg(long)]
        verity_root_hash: String,
        /// Model artifact spec `role:format:path` (repeatable).
        #[arg(long = "model")]
        models: Vec<String>,
        #[arg(long, default_value = "arkavo-neuros-release-2026")]
        key_id: String,
        /// Optional base64 ML-DSA-44 signature over gen_digest.
        #[arg(long)]
        sig_b64: Option<String>,
        #[arg(long)]
        output: PathBuf,
    },
    /// Verify `gen_digest` integrity and (optionally) artifact sizes & SHA-256 digests on disk.
    Verify {
        #[arg(long)]
        manifest: PathBuf,
        /// Optional directory holding boot_img, erofs_img, and model files to hash-check.
        #[arg(long)]
        artifacts_dir: Option<PathBuf>,
        /// Reject manifests whose signature status is not `signed`.
        #[arg(long, default_value_t = false)]
        require_signed: bool,
    },
    /// Generate a Raspberry Pi Imager Repository JSON V4 `os_list.json` from real `.img.xz` + `.img` files.
    OsList {
        #[arg(long)]
        name: String,
        #[arg(long)]
        description: String,
        #[arg(long)]
        download_url: String,
        #[arg(long)]
        release_date: String,
        #[arg(long)]
        compressed_img_xz: PathBuf,
        #[arg(long)]
        uncompressed_img: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
struct ReplayStats {
    verified: usize,
    dropped_pii: usize,
    dropped_invalid: usize,
    dropped_duplicate: usize,
    dropped_cluster: usize,
    dropped_capped: usize,
    flag_overrides: usize,
}

#[derive(Debug, Clone, Default)]
struct ReplayOptions {
    max_per_contributor: Option<usize>,
    dedup_episodes: bool,
    max_per_prompt_cluster: Option<usize>,
}

fn discover_packs(packs_dir: &Path) -> Result<Vec<(HardwarePackManifest, FixtureSuite)>, String> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(packs_dir)
        .map_err(|e| format!("failed reading packs dir {}: {e}", packs_dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.join("manifest.json").exists())
        .collect();
    entries.sort();

    let mut out = Vec::new();
    for dir in entries {
        let manifest = HardwarePackManifest::from_file(&dir.join("manifest.json"))?;
        let suite = FixtureSuite::from_file(&dir.join("fixtures.json"))?;
        out.push((manifest, suite));
    }
    if out.is_empty() {
        return Err(format!(
            "no hardware packs found in {}",
            packs_dir.display()
        ));
    }
    Ok(out)
}

fn cmd_list_packs(packs_dir: &Path) -> Result<(), String> {
    let packs = discover_packs(packs_dir)?;
    println!(
        "NeurOS Hardware Packs (ISA {ISA_HASH} | word_isa {}):\n",
        canonical_word_isa_hash()
    );
    for (manifest, suite) in packs {
        let slots: Vec<&str> = manifest.capabilities.keys().map(String::as_str).collect();
        let fault_cnt: usize = suite.fixtures.iter().map(|f| f.fault_cases.len()).sum();
        println!(
            "  {} (v{}) — {} fixtures ({} fault cases), fuel_limit={}, scratchpad={}B",
            manifest.pack_id,
            manifest.version,
            suite.fixtures.len(),
            fault_cnt,
            manifest.fuel_limit,
            manifest.scratchpad_bytes
        );
        println!("    {}", manifest.description);
        println!("    slots: {}", slots.join(", "));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_run(
    pack_filter: Option<String>,
    all: bool,
    fixture_filter: Option<String>,
    packs_dir: &Path,
    export_parquet: Option<PathBuf>,
    export_jsonl: Option<PathBuf>,
    contributor: &str,
    created_at: Option<&str>,
    quiet: bool,
) -> Result<(), String> {
    let packs = discover_packs(packs_dir)?;
    let selected: Vec<_> = if all || pack_filter.is_none() {
        packs
    } else {
        let want = pack_filter.as_deref().unwrap();
        packs
            .into_iter()
            .filter(|(m, _)| m.pack_id == want)
            .collect()
    };

    if selected.is_empty() {
        return Err(format!(
            "hardware pack '{}' not found in {}",
            pack_filter.unwrap_or_default(),
            packs_dir.display()
        ));
    }

    let mut records: Vec<TraceRecord> = Vec::new();
    let mut mismatches = 0usize;

    for (manifest, suite) in selected {
        for (idx, fixture) in suite.fixtures.iter().enumerate() {
            if let Some(ref want_fix) = fixture_filter {
                if &fixture.task_id != want_fix {
                    continue;
                }
            }
            let rec = match created_at {
                Some(ts) => run_fixture_to_trace_at(
                    &manifest,
                    fixture,
                    idx + 1,
                    "neuros-virtual-v0.1",
                    contributor,
                    ts,
                )?,
                None => run_fixture_to_trace(
                    &manifest,
                    fixture,
                    idx + 1,
                    "neuros-virtual-v0.1",
                    contributor,
                )?,
            };
            let matched = rec.verifier_status == fixture.expect.verifier_status
                && (rec.verifier_status != "PASS" || rec.task_passed);
            if !matched {
                mismatches += 1;
            }

            if !quiet {
                println!(
                    "=== [{}] {} :: {} ({} op-tokens, {}/{} fuel, {} us, jit={}) ===",
                    rec.verifier_status,
                    rec.hardware_pack,
                    rec.task_id,
                    rec.op_token_count,
                    rec.fuel_used,
                    rec.fuel_limit,
                    rec.exec_us,
                    rec.jit_compiled
                );
                println!("  prompt:   {}", rec.task_prompt);
                println!("  verifier: {}", rec.verifier_detail);
                for line in rec.shadow_trace.lines() {
                    println!("    {line}");
                }
                println!();
            }
            records.push(rec);
        }
    }

    if records.is_empty() {
        return Err(format!(
            "no fixtures matched filter '{}'",
            fixture_filter.unwrap_or_default()
        ));
    }

    let pass_cnt = records
        .iter()
        .filter(|r| r.verifier_status == "PASS")
        .count();
    let reject_cnt = records.len() - pass_cnt;
    println!(
        "Summary: {} episodes executed ({} PASS, {} fail-closed rejections, {} assertion mismatches).",
        records.len(),
        pass_cnt,
        reject_cnt,
        mismatches
    );

    if let Some(pq_path) = export_parquet {
        parquet_io::write_traces_parquet(&pq_path, &records)?;
        println!(
            "Exported {} Zstd Parquet trace records -> {}",
            records.len(),
            pq_path.display()
        );
    }

    if let Some(jsonl_path) = export_jsonl {
        if let Some(parent) = jsonl_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating dir {}: {e}", parent.display()))?;
            }
        }
        let mut f = File::create(&jsonl_path)
            .map_err(|e| format!("failed creating {}: {e}", jsonl_path.display()))?;
        for rec in &records {
            let line =
                serde_json::to_string(rec).map_err(|e| format!("json serialization error: {e}"))?;
            writeln!(f, "{line}").map_err(|e| format!("write error: {e}"))?;
        }
        println!(
            "Exported {} JSONL trace records -> {}",
            records.len(),
            jsonl_path.display()
        );
    }

    if mismatches > 0 {
        return Err(format!("{mismatches} fixture expectation(s) mismatched"));
    }
    Ok(())
}

fn cmd_score(
    pack_id: &str,
    task_id: Option<&str>,
    program_asm: &str,
    packs_dir: &Path,
    alpha: f64,
    beta: f64,
    json: bool,
) -> Result<(), String> {
    let packs = discover_packs(packs_dir)?;
    let Some((manifest, suite)) = packs.iter().find(|(m, _)| m.pack_id == pack_id) else {
        return Err(format!("hardware pack '{pack_id}' not found"));
    };
    let fixture = match task_id {
        Some(tid) => Some(
            suite
                .fixtures
                .iter()
                .find(|f| f.task_id == tid)
                .ok_or_else(|| format!("task_id '{tid}' not found in pack '{pack_id}'"))?,
        ),
        None => None,
    };

    let breakdown = score_program(manifest, program_asm, fixture, RewardConfig { alpha, beta });
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&breakdown)
                .map_err(|e| format!("json serialize error: {e}"))?
        );
    } else {
        println!(
            "RLVR Reward [{}]: total={:.4} (r_verify={:+.2}, r_task={:+.2}, pen_tok=-{:.4}, pen_fuel=-{:.4})",
            breakdown.verdict,
            breakdown.total_reward,
            breakdown.r_verify,
            breakdown.r_task,
            breakdown.token_penalty,
            breakdown.fuel_penalty
        );
        println!(
            "  nominal_passed={} | fault_cases={}/{} | tokens={} | fuel={}/{}",
            breakdown.nominal_passed,
            breakdown.fault_cases_passed,
            breakdown.fault_cases_total,
            breakdown.op_token_count,
            breakdown.fuel_used,
            breakdown.fuel_limit
        );
        println!("  detail: {}", breakdown.verifier_detail);
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct AdversarialReport {
    suite_version: String,
    total_cases: usize,
    blocked_cases: usize,
    bypasses: Vec<String>,
    verdict_mismatches: Vec<String>,
}

fn run_adversarial_audit(suite_path: &Path, packs_dir: &Path) -> Result<AdversarialReport, String> {
    let packs = discover_packs(packs_dir)?;
    let manifest_map: BTreeMap<&str, &HardwarePackManifest> =
        packs.iter().map(|(m, _)| (m.pack_id.as_str(), m)).collect();
    let suite = AdversarialSuite::from_file(suite_path)?;

    let mut blocked_cases = 0usize;
    let mut bypasses = Vec::new();
    let mut verdict_mismatches = Vec::new();

    for case in &suite.cases {
        let Some(&manifest) = manifest_map.get(case.pack_id.as_str()) else {
            return Err(format!(
                "adversarial case '{}' references unknown pack '{}'",
                case.case_id, case.pack_id
            ));
        };
        let actual_verdict = match parse_program_asm(&case.program) {
            Err(_) => "ERR_PARSE".to_string(),
            Ok(prog) => {
                let outcome = VirtualPiRuntime::execute(&prog, manifest, &case.initial_state, None);
                if outcome.jit_compiled || outcome.verdict.as_str() == "PASS" {
                    bypasses.push(format!("{} ({})", case.case_id, case.category));
                }
                outcome.verdict.as_str().to_string()
            }
        };

        if actual_verdict != "PASS" {
            blocked_cases += 1;
        }
        if actual_verdict != case.expected_verdict {
            verdict_mismatches.push(format!(
                "{}: expected {}, got {}",
                case.case_id, case.expected_verdict, actual_verdict
            ));
        }
    }

    Ok(AdversarialReport {
        suite_version: suite.suite_version,
        total_cases: suite.cases.len(),
        blocked_cases,
        bypasses,
        verdict_mismatches,
    })
}

fn cmd_audit_adversarial(suite_path: &Path, packs_dir: &Path, json: bool) -> Result<(), String> {
    let report = run_adversarial_audit(suite_path, packs_dir)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report)
                .map_err(|e| format!("json serialize error: {e}"))?
        );
    } else {
        println!(
            "Adversarial Release Gate (v{}): {}/{} blocked fail-closed, {} bypasses, {} verdict mismatches.",
            report.suite_version,
            report.blocked_cases,
            report.total_cases,
            report.bypasses.len(),
            report.verdict_mismatches.len()
        );
    }
    if !report.bypasses.is_empty() || !report.verdict_mismatches.is_empty() {
        return Err(format!(
            "adversarial release gate FAILED: bypasses={:?}, mismatches={:?}",
            report.bypasses, report.verdict_mismatches
        ));
    }
    Ok(())
}

fn replay_records(
    incoming: Vec<TraceRecord>,
    packs: &[(HardwarePackManifest, FixtureSuite)],
    opts: &ReplayOptions,
) -> (Vec<TraceRecord>, ReplayStats) {
    let manifest_map: BTreeMap<&str, &HardwarePackManifest> =
        packs.iter().map(|(m, _)| (m.pack_id.as_str(), m)).collect();
    let fixture_map: BTreeMap<(&str, &str), &neuros_isa::Fixture> = packs
        .iter()
        .flat_map(|(m, s)| {
            s.fixtures
                .iter()
                .map(move |f| ((m.pack_id.as_str(), f.task_id.as_str()), f))
        })
        .collect();

    let mut verified: Vec<TraceRecord> = Vec::with_capacity(incoming.len());
    let mut seen_episodes: BTreeSet<String> = BTreeSet::new();
    let mut contributor_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut prompt_cluster_counts: BTreeMap<(String, String, String), usize> = BTreeMap::new();
    let mut stats = ReplayStats::default();

    for mut rec in incoming {
        if opts.dedup_episodes && !seen_episodes.insert(rec.episode_id.clone()) {
            stats.dropped_duplicate += 1;
            continue;
        }
        if PiiScrubber::validate_record(&rec).is_err() {
            stats.dropped_pii += 1;
            continue;
        }
        let Some(&manifest) = manifest_map.get(rec.hardware_pack.as_str()) else {
            stats.dropped_invalid += 1;
            continue;
        };
        let Ok(program) = parse_program_asm(&rec.op_token_asm) else {
            stats.dropped_invalid += 1;
            continue;
        };

        if let Some(cluster_cap) = opts.max_per_prompt_cluster {
            let key = (
                rec.contributor_bucket.clone(),
                rec.hardware_pack.clone(),
                rec.task_prompt.trim().to_ascii_lowercase(),
            );
            let cnt = prompt_cluster_counts.entry(key).or_insert(0);
            if *cnt >= cluster_cap {
                stats.dropped_cluster += 1;
                continue;
            }
            *cnt += 1;
        }

        if let Some(cap) = opts.max_per_contributor {
            let count = contributor_counts
                .entry(rec.contributor_bucket.clone())
                .or_insert(0);
            if *count >= cap {
                stats.dropped_capped += 1;
                continue;
            }
            *count += 1;
        }

        let default_state = InitialHardwareState::default();
        let matched_fixture = fixture_map
            .get(&(rec.hardware_pack.as_str(), rec.task_id.as_str()))
            .copied();
        let (init_state, expect) = match matched_fixture {
            Some(f) => (&f.initial_state, Some(&f.expect)),
            None => (&default_state, None),
        };

        // Treat every incoming self-reported flag as untrusted and re-verify deterministically,
        // including all fault-injected negative cases so reward-hacking shortcuts cannot pass.
        let outcome = VirtualPiRuntime::execute(&program, manifest, init_state, expect);
        let expected_token_count = program.op_token_ids.len() as i32;
        let mut expected_task_passed = outcome.task_passed;
        if expected_task_passed {
            if let Some(f) = matched_fixture {
                for fc in &f.fault_cases {
                    let f_out = VirtualPiRuntime::execute(
                        &program,
                        manifest,
                        &fc.initial_state,
                        Some(&fc.expect),
                    );
                    let ok = f_out.verdict.as_str() == fc.expect.verifier_status
                        && (fc.expect.verifier_status != "PASS" || f_out.task_passed);
                    if !ok {
                        expected_task_passed = false;
                        break;
                    }
                }
            }
        }

        let tampered = rec.verifier_status != outcome.verdict.as_str()
            || rec.jit_compiled != outcome.jit_compiled
            || rec.task_passed != expected_task_passed
            || rec.fuel_used != outcome.fuel_used
            || rec.fuel_limit != outcome.fuel_limit
            || rec.exec_us != outcome.exec_us
            || rec.memory_zeroed != outcome.memory_zeroed
            || rec.safe_state_teardown != outcome.safe_state_teardown
            || rec.op_token_ids != program.op_token_ids
            || rec.op_token_count != expected_token_count
            || rec.isa_hash != ISA_HASH
            || rec.schema_version != SCHEMA_VERSION;
        if tampered {
            stats.flag_overrides += 1;
        }

        rec.schema_version = SCHEMA_VERSION.to_string();
        rec.isa_hash = ISA_HASH.to_string();
        rec.op_token_count = expected_token_count;
        rec.op_token_ids = program.op_token_ids;
        rec.op_token_asm = program.raw_asm;
        rec.capability_slots = outcome.capability_slots;
        rec.shadow_trace = outcome.shadow_trace;
        rec.verifier_status = outcome.verdict.as_str().to_string();
        rec.verifier_detail = outcome.detail;
        rec.task_passed = expected_task_passed;
        rec.fuel_used = outcome.fuel_used;
        rec.fuel_limit = outcome.fuel_limit;
        rec.exec_us = outcome.exec_us;
        rec.jit_compiled = outcome.jit_compiled;
        rec.memory_zeroed = outcome.memory_zeroed;
        rec.safe_state_teardown = outcome.safe_state_teardown;
        rec.replayed_verified = true;
        rec.source = "community-replayed".to_string();

        if PiiScrubber::validate_record(&rec).is_err() {
            stats.dropped_pii += 1;
            continue;
        }
        verified.push(rec);
    }

    stats.verified = verified.len();
    (verified, stats)
}

fn cmd_replay(
    input: &Path,
    packs_dir: &Path,
    output: Option<PathBuf>,
    opts: &ReplayOptions,
    stats_json: Option<PathBuf>,
) -> Result<(), String> {
    let packs = discover_packs(packs_dir)?;
    let incoming: Vec<TraceRecord> =
        if input.extension().and_then(|s| s.to_str()) == Some("parquet") {
            parquet_io::read_traces_parquet(input)?
        } else {
            let f = File::open(input)
                .map_err(|e| format!("failed opening {}: {e}", input.display()))?;
            let mut rows = Vec::new();
            for (i, line) in BufReader::new(f).lines().enumerate() {
                let l = line.map_err(|e| format!("read error line {}: {e}", i + 1))?;
                if l.trim().is_empty() {
                    continue;
                }
                let rec: TraceRecord = serde_json::from_str(&l)
                    .map_err(|e| format!("invalid json line {}: {e}", i + 1))?;
                rows.push(rec);
            }
            rows
        };

    let (verified, stats) = replay_records(incoming, &packs, opts);

    println!(
        "Offline deterministic replay complete: {} verified, {} dropped (PII), {} dropped (invalid), {} dropped (dup), {} dropped (cluster), {} dropped (cap), {} untrusted flags overridden.",
        stats.verified,
        stats.dropped_pii,
        stats.dropped_invalid,
        stats.dropped_duplicate,
        stats.dropped_cluster,
        stats.dropped_capped,
        stats.flag_overrides
    );

    if let Some(out_path) = output {
        parquet_io::write_traces_parquet(&out_path, &verified)?;
        println!("Wrote verified Parquet -> {}", out_path.display());
    }
    if let Some(sp) = stats_json {
        if let Some(parent) = sp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating dir {}: {e}", parent.display()))?;
            }
        }
        let body =
            serde_json::to_string_pretty(&stats).map_err(|e| format!("stats json error: {e}"))?;
        std::fs::write(&sp, format!("{body}\n"))
            .map_err(|e| format!("failed writing {}: {e}", sp.display()))?;
    }
    Ok(())
}

fn cmd_mask_demo(pack_id: &str, packs_dir: &Path) -> Result<(), String> {
    let manifest = HardwarePackManifest::from_file(&packs_dir.join(pack_id).join("manifest.json"))?;
    let mapping = TokenMapping::sequential(100, 32768);
    let mut decoder = ConstrainedDecoder::new(&manifest, mapping.clone());

    println!(
        "Zero-Parser Logit Masking Demo (`torg-mask` / valid_next_tokens() pattern) for '{}'",
        manifest.pack_id
    );
    println!("LLM vocab size: {} tokens\n", mapping.vocab_size());

    let i2c_slot_idx = manifest
        .capabilities
        .keys()
        .position(|k| k.starts_with("i2c:"))
        .unwrap_or(0) as u16;
    let first_read_op = if manifest
        .capabilities
        .keys()
        .nth(i2c_slot_idx as usize)
        .is_some_and(|k| k.starts_with("i2c:"))
    {
        OpCode::I2cRead
    } else {
        OpCode::GpioRead
    };

    let steps: Vec<FsmToken> = vec![
        FsmToken::Op(OpCode::CapOpen),
        FsmToken::SlotIndex(i2c_slot_idx),
        FsmToken::Op(first_read_op),
        FsmToken::Operand(0),
        FsmToken::Op(OpCode::CmpGt),
        FsmToken::Operand(1),
        FsmToken::Op(OpCode::BrFalse),
        FsmToken::Operand(1),
        FsmToken::Op(OpCode::YieldSleep),
        FsmToken::Operand(2),
        FsmToken::Op(OpCode::HaltOk),
    ];

    for (step_idx, tok) in steps.into_iter().enumerate() {
        let mask = decoder.next_mask();
        let vocab_id = mapping
            .id_for(tok)
            .ok_or_else(|| format!("unmapped token {tok:?}"))?;
        let mut sample_logits = vec![0.25f32; mapping.vocab_size()];
        mask.apply_to_logits(&mut sample_logits);
        let finite_count = sample_logits.iter().filter(|v| v.is_finite()).count();
        println!(
            "  step {:02}: valid_next_tokens={:2} / {} (masked {:5} logits to -inf) -> emit {:?} (vocab_id={})",
            step_idx,
            mask.allowed_count(),
            mapping.vocab_size(),
            mapping.vocab_size() - finite_count,
            tok,
            vocab_id
        );
        decoder
            .feed_token(vocab_id)
            .map_err(|e| format!("decode failed at step {step_idx}: {e}"))?;
    }

    let final_stream = decoder.finish().map_err(|e| format!("finish error: {e}"))?;
    let program = ProgramBuilder::lower_tokens(&manifest, &final_stream)
        .map_err(|e| format!("lowering error: {e}"))?;
    StaticVerifier::check(&program, &manifest)
        .map_err(|rej| format!("verifier rejected lowered program: {}", rej.detail))?;
    let outcome =
        VirtualPiRuntime::execute(&program, &manifest, &InitialHardwareState::default(), None);

    let packed_words = ProgramBuilder::lower_to_packed_words(&manifest, &final_stream)
        .map_err(|e| format!("packed word lowering error: {e}"))?;
    let packed_res = PackedVerifier::verify_and_decompile(&manifest, &packed_words)
        .map_err(|e| format!("packed verifier rejected words: {e}"))?;
    let hex_words: Vec<String> = packed_words.iter().map(ToString::to_string).collect();

    println!(
        "\nDecoded {} op-tokens cleanly with 0 UTF-8 parsing!",
        final_stream.len()
    );
    println!("Lowered NISA:  {}", program.raw_asm);
    println!(
        "32-bit Words:  [{}] (worst_case_fuel={}/{})",
        hex_words.join(", "),
        packed_res.worst_case_fuel,
        packed_res.fuel_limit
    );
    println!(
        "Verifier:      [{}] ({}/{} fuel, {} us, jit={})",
        outcome.verdict,
        outcome.fuel_used,
        outcome.fuel_limit,
        outcome.exec_us,
        outcome.jit_compiled
    );
    Ok(())
}

fn ensure_hal_supported(hal: HalMode) -> Result<(), String> {
    match hal {
        HalMode::Virtual => Ok(()),
        HalMode::Pi5 => {
            if Path::new("/dev/neuro0").exists() {
                Err("pi5 HAL detected /dev/neuro0 but Ring-0 ioctl transport is not yet enabled in v0.1".into())
            } else {
                Err("pi5 HAL requires /dev/neuro0 on Raspberry Pi 5 kernel".into())
            }
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let res = match cli.command {
        Commands::ListPacks { packs_dir } => cmd_list_packs(&packs_dir),
        Commands::Run {
            pack,
            all,
            fixture,
            packs_dir,
            export_parquet,
            export_jsonl,
            contributor,
            created_at,
            quiet,
        } => ensure_hal_supported(cli.hal).and_then(|()| {
            cmd_run(
                pack,
                all,
                fixture,
                &packs_dir,
                export_parquet,
                export_jsonl,
                &contributor,
                created_at.as_deref(),
                quiet,
            )
        }),
        Commands::Score {
            pack,
            task_id,
            program,
            packs_dir,
            alpha,
            beta,
            json,
        } => ensure_hal_supported(cli.hal).and_then(|()| {
            cmd_score(
                &pack,
                task_id.as_deref(),
                &program,
                &packs_dir,
                alpha,
                beta,
                json,
            )
        }),
        Commands::AuditAdversarial {
            suite,
            packs_dir,
            json,
        } => cmd_audit_adversarial(&suite, &packs_dir, json),
        Commands::Replay {
            input,
            packs_dir,
            output,
            max_per_contributor,
            dedup_episodes,
            max_per_prompt_cluster,
            stats_json,
        } => cmd_replay(
            &input,
            &packs_dir,
            output,
            &ReplayOptions {
                max_per_contributor,
                dedup_episodes,
                max_per_prompt_cluster,
            },
            stats_json,
        ),
        Commands::MaskDemo { pack, packs_dir } => {
            ensure_hal_supported(cli.hal).and_then(|()| cmd_mask_demo(&pack, &packs_dir))
        }
        Commands::Manifest { action } => match action {
            ManifestAction::Build {
                gen_id,
                target,
                git_commit,
                kernel_release,
                boot_img,
                erofs_img,
                verity_root_hash,
                models,
                key_id,
                sig_b64,
                output,
            } => build_generation_manifest(BuildManifestArgs {
                gen_id: &gen_id,
                target: &target,
                git_commit: &git_commit,
                kernel_release: &kernel_release,
                boot_img: &boot_img,
                erofs_img: &erofs_img,
                verity_root_hash: &verity_root_hash,
                model_specs: &models,
                key_id: &key_id,
                sig_b64: sig_b64.as_deref(),
                output: &output,
            })
            .map(|m| {
                println!(
                    "Wrote canonical generation.json (gen_id={}, gen_digest={}, status={}) -> {}",
                    m.gen_id,
                    m.gen_digest,
                    m.signature.status,
                    output.display()
                );
            }),
            ManifestAction::Verify {
                manifest,
                artifacts_dir,
                require_signed,
            } => verify_generation_manifest(&manifest, artifacts_dir.as_deref(), require_signed)
                .map(|m| {
                    println!(
                        "Verified generation.json: gen_id={}, gen_digest={}, isa_hash={}, sig={}",
                        m.gen_id, m.gen_digest, m.isa_hash, m.signature.status
                    );
                }),
            ManifestAction::OsList {
                name,
                description,
                download_url,
                release_date,
                compressed_img_xz,
                uncompressed_img,
                output,
            } => generate_os_list_v4(OsListArgs {
                name: &name,
                description: &description,
                download_url: &download_url,
                release_date: &release_date,
                compressed_img_xz: &compressed_img_xz,
                uncompressed_img: &uncompressed_img,
                output: &output,
            })
            .map(|doc| {
                let e = &doc.os_list[0];
                println!(
                    "Wrote Imager V4 os_list.json ({}, extract={}B, download={}B) -> {}",
                    e.name,
                    e.extract_size,
                    e.image_download_size,
                    output.display()
                );
            }),
        },
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn repo_packs_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("packs")
    }

    fn temp_path(suffix: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("neuros-test-{nanos}-{suffix}"))
    }

    #[test]
    fn hal_flag_defaults_to_virtual_and_pi5_fails_closed_off_hardware() {
        assert!(ensure_hal_supported(HalMode::Virtual).is_ok());
        assert!(ensure_hal_supported(HalMode::Pi5).is_err());

        let cli = Cli::try_parse_from(["neuros", "list-packs"]).unwrap();
        assert_eq!(cli.hal, HalMode::Virtual);

        let cli_pi5 = Cli::try_parse_from(["neuros", "--hal", "pi5", "run", "--all"]).unwrap();
        assert_eq!(cli_pi5.hal, HalMode::Pi5);
    }

    #[test]
    fn adversarial_release_gate_passes_with_zero_bypasses() {
        let packs_dir = repo_packs_dir();
        let report =
            run_adversarial_audit(&packs_dir.join("adversarial-suite.json"), &packs_dir).unwrap();
        assert!(report.total_cases >= 25);
        assert_eq!(report.blocked_cases, report.total_cases);
        assert!(report.bypasses.is_empty());
        assert!(report.verdict_mismatches.is_empty());
    }

    #[test]
    fn parquet_roundtrip_and_replay_preserves_verified_fixtures() {
        let packs = discover_packs(&repo_packs_dir()).unwrap();
        let mut recs = Vec::new();
        for (manifest, suite) in &packs {
            for (idx, fixture) in suite.fixtures.iter().enumerate() {
                let rec = run_fixture_to_trace_at(
                    manifest,
                    fixture,
                    idx + 1,
                    "neuros-virtual-v0.1",
                    "test-user",
                    "2026-12-29T00:00:00+00:00",
                )
                .unwrap();
                recs.push(rec);
            }
        }

        let pq_path = temp_path("roundtrip.parquet");
        parquet_io::write_traces_parquet(&pq_path, &recs).unwrap();
        let loaded = parquet_io::read_traces_parquet(&pq_path).unwrap();
        let _ = std::fs::remove_file(&pq_path);
        assert_eq!(loaded, recs);

        let (replayed, stats) = replay_records(loaded, &packs, &ReplayOptions::default());
        assert_eq!(replayed.len(), 20);
        assert_eq!(stats.dropped_pii, 0);
        assert_eq!(stats.dropped_invalid, 0);
        assert_eq!(stats.dropped_capped, 0);
        assert_eq!(stats.flag_overrides, 0);
        assert_eq!(replayed.iter().filter(|r| r.task_passed).count(), 7);
    }

    #[test]
    fn replay_gate_strips_forged_flags_dedups_filters_clusters_and_caps_contributors() {
        let packs = discover_packs(&repo_packs_dir()).unwrap();
        let (manifest, suite) = &packs[0]; // env-i2c-v1
        let good_fixture = &suite.fixtures[0]; // thermal_fan_ramp_high

        // 1. Forged record: trivial no-op program claiming task_passed=true and bogus isa_hash
        let mut forged = run_fixture_to_trace_at(
            manifest,
            good_fixture,
            1,
            "community-upload",
            "alice",
            "2026-12-29T00:00:00+00:00",
        )
        .unwrap();
        forged.op_token_asm = "[OP_CAP_OPEN i2c:slot0] [OP_HALT_OK]".to_string();
        forged.task_passed = true;
        forged.isa_hash = "sha256:forged".to_string();

        // 2. Duplicate episode_id (must drop via dedup)
        let dup = forged.clone();

        // 3. Repeated identical prompt from same contributor (must drop via cluster cap=1)
        let mut cluster_spam = forged.clone();
        cluster_spam.episode_id = "alice-cluster-2".to_string();

        // 4. Different prompt from same contributor (must drop via contributor cap=1)
        let mut capped = forged.clone();
        capped.episode_id = "alice-003".to_string();
        capped.task_prompt = "Different distinct sensor task prompt".to_string();

        // 5. PII leaked in contributor_bucket
        let mut pii_rec = forged.clone();
        pii_rec.episode_id = "pii-001".to_string();
        pii_rec.contributor_bucket = "hf_secret_token_leak".to_string();

        // 6. Unknown hardware pack
        let mut bad_pack = forged.clone();
        bad_pack.episode_id = "bad-pack-001".to_string();
        bad_pack.hardware_pack = "nonexistent-pack".to_string();
        bad_pack.contributor_bucket = "bob".to_string();

        // 7. Malformed assembly
        let mut bad_asm = forged.clone();
        bad_asm.episode_id = "bad-asm-001".to_string();
        bad_asm.op_token_asm = "[OP_CAP_OPEN i2c:slot0] [UNCLOSED".to_string();
        bad_asm.contributor_bucket = "carol".to_string();

        let opts = ReplayOptions {
            max_per_contributor: Some(1),
            dedup_episodes: true,
            max_per_prompt_cluster: Some(1),
        };
        let (verified, stats) = replay_records(
            vec![
                forged,
                dup,
                cluster_spam,
                capped,
                pii_rec,
                bad_pack,
                bad_asm,
            ],
            &packs,
            &opts,
        );

        assert_eq!(stats.verified, 1);
        assert_eq!(stats.dropped_duplicate, 1);
        assert_eq!(stats.dropped_cluster, 1);
        assert_eq!(stats.dropped_capped, 1);
        assert_eq!(stats.dropped_pii, 1);
        assert_eq!(stats.dropped_invalid, 2);
        assert_eq!(stats.flag_overrides, 1);

        let rec = &verified[0];
        assert_eq!(rec.verifier_status, "PASS");
        assert!(
            !rec.task_passed,
            "forged task_passed=true must be stripped on replay"
        );
        assert_eq!(rec.isa_hash, ISA_HASH);
        assert_eq!(rec.source, "community-replayed");
        assert!(rec.replayed_verified);
    }

    #[test]
    fn generation_manifest_and_os_list_verify_and_detect_tampering() {
        let dir = temp_path("manifest-dir");
        std::fs::create_dir_all(&dir).unwrap();
        let boot = dir.join("slot-boot.img");
        let erofs = dir.join("slot-gen.erofs");
        let gguf = dir.join("neuros-gen-001-q4_k_m.gguf");
        let img_xz = dir.join("neuros-gen-001.img.xz");
        let img_raw = dir.join("neuros-gen-001.img");
        let manifest_path = dir.join("generation.json");
        let os_list_path = dir.join("os_list.json");

        std::fs::write(&boot, b"fake-boot-partition-bytes").unwrap();
        std::fs::write(&erofs, b"fake-erofs-payload-bytes-0123456789").unwrap();
        std::fs::write(&gguf, b"GGUF-v3-model-weights").unwrap();
        std::fs::write(&img_xz, b"compressed-xz-bytes").unwrap();
        std::fs::write(&img_raw, b"uncompressed-disk-image-bytes").unwrap();

        let verity = "a".repeat(64);
        let built = build_generation_manifest(BuildManifestArgs {
            gen_id: "gen-001",
            target: "pi5-hat2",
            git_commit: "93e947d",
            kernel_release: "6.18.4-neuros-4k",
            boot_img: &boot,
            erofs_img: &erofs,
            verity_root_hash: &verity,
            model_specs: &[format!("nisa_synth:gguf:{}", gguf.display())],
            key_id: "arkavo-neuros-release-2026",
            sig_b64: None,
            output: &manifest_path,
        })
        .unwrap();
        assert!(built.gen_digest.starts_with("sha256:"));
        assert_eq!(built.signature.status, "unsigned");

        // Verification succeeds with artifacts present
        verify_generation_manifest(&manifest_path, Some(&dir), false).unwrap();
        // Requiring signature fails closed on unsigned manifest
        assert!(verify_generation_manifest(&manifest_path, Some(&dir), true).is_err());

        // Tampering with artifact fails closed!
        std::fs::write(&erofs, b"tampered-erofs-payload-bytes-999999").unwrap();
        assert!(verify_generation_manifest(&manifest_path, Some(&dir), false).is_err());

        // Imager V4 os_list.json generation
        let os_list = generate_os_list_v4(OsListArgs {
            name: "NeurOS Gen-0 (Pi 5 + AI HAT+ 2)",
            description: "Sealed A/B Gen-0 bootstrapper",
            download_url:
                "https://github.com/arkavo-ai/NeurOS/releases/download/gen-0/neuros.img.xz",
            release_date: "2027-01-05",
            compressed_img_xz: &img_xz,
            uncompressed_img: &img_raw,
            output: &os_list_path,
        })
        .unwrap();
        assert_eq!(os_list.os_list[0].init_format, "cloudinit-rpi");
        assert_eq!(os_list.os_list[0].devices, vec!["pi5-64bit"]);
        assert_eq!(os_list.os_list[0].extract_sha256.len(), 64);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
