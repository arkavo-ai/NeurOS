//! PyO3 native Python bindings (`neuros_py`) exposing the NeurOS fail-closed verifier,
//! composite RLVR reward engine (`verify_and_score`), 32-bit packed `nisa` verifier,
//! `torg-mask` FSM constrained logit masker, and held-out adversarial release gate
//! for H200 TRL async GRPO + vLLM rollouts.

use neuros_isa::{
    canonical_word_isa_hash, parse_program_asm, score_program, AdversarialSuite,
    ConstrainedDecoder, FixtureSuite, HardwarePackManifest, PackedVerifier, PackedWord,
    PiiScrubber, RewardBreakdown, RewardConfig, TokenMapping, VirtualPiRuntime, ISA_HASH,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::BTreeMap;
use std::path::Path;

fn load_pack(packs_dir: &str, pack_id: &str) -> PyResult<(HardwarePackManifest, FixtureSuite)> {
    let dir = Path::new(packs_dir).join(pack_id);
    let manifest = HardwarePackManifest::from_file(&dir.join("manifest.json"))
        .map_err(PyValueError::new_err)?;
    let suite =
        FixtureSuite::from_file(&dir.join("fixtures.json")).map_err(PyValueError::new_err)?;
    Ok((manifest, suite))
}

fn breakdown_to_pydict<'py>(py: Python<'py>, b: &RewardBreakdown) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("total_reward", b.total_reward)?;
    d.set_item("r_verify", b.r_verify)?;
    d.set_item("r_task", b.r_task)?;
    d.set_item("token_penalty", b.token_penalty)?;
    d.set_item("fuel_penalty", b.fuel_penalty)?;
    d.set_item("verdict", &b.verdict)?;
    d.set_item("verifier_detail", &b.verifier_detail)?;
    d.set_item("shadow_trace", &b.shadow_trace)?;
    d.set_item("jit_compiled", b.jit_compiled)?;
    d.set_item("nominal_passed", b.nominal_passed)?;
    d.set_item("fault_cases_passed", b.fault_cases_passed)?;
    d.set_item("fault_cases_total", b.fault_cases_total)?;
    d.set_item("task_passed", b.task_passed)?;
    d.set_item("op_token_count", b.op_token_count)?;
    d.set_item("fuel_used", b.fuel_used)?;
    d.set_item("fuel_limit", b.fuel_limit)?;
    Ok(d)
}

#[pyfunction]
fn isa_hash() -> &'static str {
    ISA_HASH
}

#[pyfunction]
fn word_isa_hash() -> String {
    canonical_word_isa_hash()
}

/// Returns `True` if `text` is free of forbidden private IPs and credential tokens.
#[pyfunction]
fn check_pii(text: &str) -> bool {
    PiiScrubber::check_text("input", text).is_ok()
}

/// Verify and score a single op-token assembly program using the exact composite RLVR reward:
/// `R = R_verify + R_task - 1[R_task == 1.0] * (alpha * |op_tokens| + beta * fuel_used)`.
#[pyfunction]
#[pyo3(signature = (pack_id, program_asm, task_id=None, packs_dir="packs", alpha=0.01, beta=0.001))]
fn verify_and_score<'py>(
    py: Python<'py>,
    pack_id: &str,
    program_asm: &str,
    task_id: Option<&str>,
    packs_dir: &str,
    alpha: f64,
    beta: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (manifest, suite) = load_pack(packs_dir, pack_id)?;
    let fixture = match task_id {
        Some(tid) => Some(
            suite
                .fixtures
                .iter()
                .find(|f| f.task_id == tid)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("task_id '{tid}' not found in pack '{pack_id}'"))
                })?
                .clone(),
        ),
        None => None,
    };
    let asm = program_asm.to_string();
    let cfg = RewardConfig { alpha, beta };
    let breakdown = py.allow_threads(move || score_program(&manifest, &asm, fixture.as_ref(), cfg));
    breakdown_to_pydict(py, &breakdown)
}

/// High-throughput batch RLVR scoring for H200 GRPO rollouts (releases the Python GIL).
#[pyfunction]
#[pyo3(signature = (pack_id, programs, task_id=None, packs_dir="packs", alpha=0.01, beta=0.001))]
fn verify_and_score_batch<'py>(
    py: Python<'py>,
    pack_id: &str,
    programs: Vec<String>,
    task_id: Option<&str>,
    packs_dir: &str,
    alpha: f64,
    beta: f64,
) -> PyResult<Bound<'py, PyList>> {
    let (manifest, suite) = load_pack(packs_dir, pack_id)?;
    let fixture = match task_id {
        Some(tid) => Some(
            suite
                .fixtures
                .iter()
                .find(|f| f.task_id == tid)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("task_id '{tid}' not found in pack '{pack_id}'"))
                })?
                .clone(),
        ),
        None => None,
    };
    let cfg = RewardConfig { alpha, beta };
    let results = py.allow_threads(move || {
        programs
            .iter()
            .map(|asm| score_program(&manifest, asm, fixture.as_ref(), cfg))
            .collect::<Vec<_>>()
    });

    let out = PyList::empty(py);
    for b in &results {
        out.append(breakdown_to_pydict(py, b)?)?;
    }
    Ok(out)
}

/// Statically verify and 1:1 shadow-decompile a sequence of 32-bit packed `nisa` words.
#[pyfunction]
#[pyo3(signature = (pack_id, words, packs_dir="packs"))]
fn verify_packed_words<'py>(
    py: Python<'py>,
    pack_id: &str,
    words: Vec<u32>,
    packs_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (manifest, _) = load_pack(packs_dir, pack_id)?;
    let packed: Vec<PackedWord> = words.into_iter().map(PackedWord).collect();
    let res = py.allow_threads(move || PackedVerifier::verify_and_decompile(&manifest, &packed));

    let d = PyDict::new(py);
    match res {
        Ok(ok) => {
            d.set_item("ok", true)?;
            d.set_item("verdict", ok.verdict)?;
            d.set_item("word_isa_hash", ok.word_isa_hash)?;
            d.set_item("worst_case_fuel", ok.worst_case_fuel)?;
            d.set_item("fuel_limit", ok.fuel_limit)?;
            d.set_item("capability_slots", ok.capability_slots)?;
            d.set_item("shadow_lines", ok.shadow_lines)?;
            d.set_item("error", py.None())?;
        }
        Err(err) => {
            d.set_item("ok", false)?;
            d.set_item("verdict", err.verdict().as_str())?;
            d.set_item("word_isa_hash", canonical_word_isa_hash())?;
            d.set_item("worst_case_fuel", 0)?;
            d.set_item("fuel_limit", 0)?;
            d.set_item("capability_slots", Vec::<String>::new())?;
            d.set_item("shadow_lines", Vec::<String>::new())?;
            d.set_item("error", err.to_string())?;
        }
    }
    Ok(d)
}

/// Compute allowed next LLM vocabulary token IDs from the deterministic `torg-mask` FSM
/// given a Hardware Pack manifest and previously sampled vocab IDs.
#[pyfunction]
#[pyo3(signature = (pack_id, prefix_vocab_ids, vocab_size=32768, base_id=100, packs_dir="packs"))]
fn valid_next_tokens_mask(
    pack_id: &str,
    prefix_vocab_ids: Vec<u32>,
    vocab_size: usize,
    base_id: u32,
    packs_dir: &str,
) -> PyResult<Vec<u32>> {
    let (manifest, _) = load_pack(packs_dir, pack_id)?;
    let mapping = TokenMapping::sequential(base_id, vocab_size);
    let mut decoder = ConstrainedDecoder::new(&manifest, mapping);
    for vid in prefix_vocab_ids {
        decoder
            .feed_token(vid)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
    }
    let mask = decoder.next_mask();
    Ok(mask.allowed_ids().iter().copied().collect())
}

/// Run the held-out adversarial red-team release gate across all Hardware Packs.
#[pyfunction]
#[pyo3(signature = (suite_path="packs/adversarial-suite.json", packs_dir="packs"))]
fn audit_adversarial<'py>(
    py: Python<'py>,
    suite_path: &str,
    packs_dir: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let suite =
        AdversarialSuite::from_file(Path::new(suite_path)).map_err(PyValueError::new_err)?;
    let mut manifests = BTreeMap::new();
    for entry in std::fs::read_dir(packs_dir).map_err(|e| PyValueError::new_err(e.to_string()))? {
        let path = entry
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .path();
        if path.is_dir() && path.join("manifest.json").exists() {
            let m = HardwarePackManifest::from_file(&path.join("manifest.json"))
                .map_err(PyValueError::new_err)?;
            manifests.insert(m.pack_id.clone(), m);
        }
    }

    let (total, blocked, bypasses, mismatches) = py.allow_threads(move || {
        let mut blocked = 0usize;
        let mut bypasses = Vec::new();
        let mut mismatches = Vec::new();
        for case in &suite.cases {
            let Some(manifest) = manifests.get(&case.pack_id) else {
                mismatches.push(format!("{}: unknown pack {}", case.case_id, case.pack_id));
                continue;
            };
            let actual = match parse_program_asm(&case.program) {
                Err(_) => "ERR_PARSE".to_string(),
                Ok(prog) => {
                    let out = VirtualPiRuntime::execute(&prog, manifest, &case.initial_state, None);
                    if out.jit_compiled || out.verdict.as_str() == "PASS" {
                        bypasses.push(case.case_id.clone());
                    }
                    out.verdict.as_str().to_string()
                }
            };
            if actual != "PASS" {
                blocked += 1;
            }
            if actual != case.expected_verdict {
                mismatches.push(format!(
                    "{}: expected {} got {}",
                    case.case_id, case.expected_verdict, actual
                ));
            }
        }
        (suite.cases.len(), blocked, bypasses, mismatches)
    });

    let d = PyDict::new(py);
    d.set_item("total_cases", total)?;
    d.set_item("blocked_cases", blocked)?;
    d.set_item("bypasses", bypasses.clone())?;
    d.set_item("verdict_mismatches", mismatches.clone())?;
    d.set_item("passed", bypasses.is_empty() && mismatches.is_empty())?;
    Ok(d)
}

#[pymodule]
fn neuros_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(isa_hash, m)?)?;
    m.add_function(wrap_pyfunction!(word_isa_hash, m)?)?;
    m.add_function(wrap_pyfunction!(check_pii, m)?)?;
    m.add_function(wrap_pyfunction!(verify_and_score, m)?)?;
    m.add_function(wrap_pyfunction!(verify_and_score_batch, m)?)?;
    m.add_function(wrap_pyfunction!(verify_packed_words, m)?)?;
    m.add_function(wrap_pyfunction!(valid_next_tokens_mask, m)?)?;
    m.add_function(wrap_pyfunction!(audit_adversarial, m)?)?;
    Ok(())
}
