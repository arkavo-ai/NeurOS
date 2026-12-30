//! `neuros` — Canonical NeurOS RAM-native verifier and runtime.
//!
//! Runs with a pluggable hardware backend (`--hal virtual` by default on desktop/CI/H200,
//! `--hal pi5` on Raspberry Pi 5 hardware) over the exact Rust static verifier,
//! `torg-mask`-style FSM logit masker, Hardware Pack fixtures, offline replay gate,
//! and native Zstd Parquet export (`docs/trace-schema.md`).

mod parquet_io;

use clap::{Parser, Subcommand, ValueEnum};
use neuros_isa::{
    parse_program_asm, run_fixture_to_trace, run_fixture_to_trace_at, ConstrainedDecoder,
    FixtureExpectation, FixtureSuite, FsmToken, HardwarePackManifest, InitialHardwareState, OpCode,
    PiiScrubber, ProgramBuilder, StaticVerifier, TokenMapping, TraceRecord, VirtualPiRuntime,
    ISA_HASH, SCHEMA_VERSION,
};
use std::collections::BTreeMap;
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
    about = "NeurOS RAM-native verifier and runtime (--hal virtual / --hal pi5): fail-closed Rust verifier, Hardware Pack fixtures, deterministic replay gate, and Parquet trace export."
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
    /// Offline deterministic replay gate: strip untrusted flags, re-verify op-tokens, enforce caps & PII checks.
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
    },
    /// Demonstrate zero-parser `torg-mask`-style FSM logit masking (`valid_next_tokens()`) and verification.
    MaskDemo {
        #[arg(long, default_value = "env-i2c-v1")]
        pack: String,
        #[arg(long, default_value = "packs")]
        packs_dir: PathBuf,
    },
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ReplayStats {
    verified: usize,
    dropped_pii: usize,
    dropped_invalid: usize,
    dropped_capped: usize,
    flag_overrides: usize,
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
    println!("NeurOS Hardware Packs (ISA {ISA_HASH}):\n");
    for (manifest, suite) in packs {
        let slots: Vec<&str> = manifest.capabilities.keys().map(String::as_str).collect();
        println!(
            "  {} (v{}) — {} fixtures, fuel_limit={}, scratchpad={}B",
            manifest.pack_id,
            manifest.version,
            suite.fixtures.len(),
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

fn replay_records(
    incoming: Vec<TraceRecord>,
    packs: &[(HardwarePackManifest, FixtureSuite)],
    max_per_contributor: Option<usize>,
) -> (Vec<TraceRecord>, ReplayStats) {
    let manifest_map: BTreeMap<&str, &HardwarePackManifest> =
        packs.iter().map(|(m, _)| (m.pack_id.as_str(), m)).collect();
    let fixture_map: BTreeMap<(&str, &str), (&InitialHardwareState, &FixtureExpectation)> = packs
        .iter()
        .flat_map(|(m, s)| {
            s.fixtures.iter().map(move |f| {
                (
                    (m.pack_id.as_str(), f.task_id.as_str()),
                    (&f.initial_state, &f.expect),
                )
            })
        })
        .collect();

    let mut verified: Vec<TraceRecord> = Vec::with_capacity(incoming.len());
    let mut contributor_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut stats = ReplayStats::default();

    for mut rec in incoming {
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

        if let Some(cap) = max_per_contributor {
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
        let (init_state, expect) = match fixture_map
            .get(&(rec.hardware_pack.as_str(), rec.task_id.as_str()))
            .copied()
        {
            Some((st, exp)) => (st, Some(exp)),
            None => (&default_state, None),
        };

        // Treat every incoming self-reported flag as untrusted and re-verify deterministically.
        let outcome = VirtualPiRuntime::execute(&program, manifest, init_state, expect);
        let expected_token_count = program.op_token_ids.len() as i32;
        let expected_task_passed = outcome.task_passed;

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
    max_per_contributor: Option<usize>,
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

    let (verified, stats) = replay_records(incoming, &packs, max_per_contributor);

    println!(
        "Offline deterministic replay complete: {} verified, {} dropped (PII), {} dropped (invalid), {} dropped (contributor cap), {} untrusted flags overridden.",
        stats.verified,
        stats.dropped_pii,
        stats.dropped_invalid,
        stats.dropped_capped,
        stats.flag_overrides
    );

    if let Some(out_path) = output {
        parquet_io::write_traces_parquet(&out_path, &verified)?;
        println!("Wrote verified Parquet -> {}", out_path.display());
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

    println!(
        "\nDecoded {} op-tokens cleanly with 0 UTF-8 parsing!",
        final_stream.len()
    );
    println!("Lowered NISA: {}", program.raw_asm);
    println!(
        "Verifier:     [{}] ({}/{} fuel, {} us, jit={})",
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
        Commands::Replay {
            input,
            packs_dir,
            output,
            max_per_contributor,
        } => cmd_replay(&input, &packs_dir, output, max_per_contributor),
        Commands::MaskDemo { pack, packs_dir } => {
            ensure_hal_supported(cli.hal).and_then(|()| cmd_mask_demo(&pack, &packs_dir))
        }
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

        let (replayed, stats) = replay_records(loaded, &packs, None);
        assert_eq!(replayed.len(), 20);
        assert_eq!(stats.dropped_pii, 0);
        assert_eq!(stats.dropped_invalid, 0);
        assert_eq!(stats.dropped_capped, 0);
        assert_eq!(stats.flag_overrides, 0);
        assert_eq!(replayed.iter().filter(|r| r.task_passed).count(), 7);
    }

    #[test]
    fn replay_gate_strips_forged_task_passed_enforces_pii_and_contributor_caps() {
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

        // 2. Second record from same contributor (should hit cap=1)
        let mut capped = run_fixture_to_trace_at(
            manifest,
            good_fixture,
            2,
            "community-upload",
            "alice",
            "2026-12-29T00:00:00+00:00",
        )
        .unwrap();
        capped.episode_id = "alice-002".to_string();

        // 3. PII leaked in contributor_bucket
        let mut pii_rec = capped.clone();
        pii_rec.contributor_bucket = "hf_secret_token_leak".to_string();

        // 4. Unknown hardware pack
        let mut bad_pack = capped.clone();
        bad_pack.hardware_pack = "nonexistent-pack".to_string();
        bad_pack.contributor_bucket = "bob".to_string();

        // 5. Malformed assembly
        let mut bad_asm = capped.clone();
        bad_asm.op_token_asm = "[OP_CAP_OPEN i2c:slot0] [UNCLOSED".to_string();
        bad_asm.contributor_bucket = "carol".to_string();

        let (verified, stats) = replay_records(
            vec![forged, capped, pii_rec, bad_pack, bad_asm],
            &packs,
            Some(1),
        );

        assert_eq!(stats.verified, 1);
        assert_eq!(stats.dropped_pii, 1);
        assert_eq!(stats.dropped_invalid, 2);
        assert_eq!(stats.dropped_capped, 1);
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
}
