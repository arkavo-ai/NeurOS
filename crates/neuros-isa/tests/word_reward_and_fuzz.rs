use neuros_isa::{
    canonical_word_isa_hash, lower_program_to_words, parse_program_asm, score_program,
    AdversarialSuite, ConstrainedDecoder, FixtureSuite, FsmToken, HardwarePackManifest,
    InitialHardwareState, OpCode, PackedVerifier, PackedWord, ProgramBuilder, RewardConfig,
    TokenMapping, Verdict, VirtualPiRuntime, WordOpCode,
};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_all_manifests() -> BTreeMap<String, HardwarePackManifest> {
    let packs_dir = repo_root().join("packs");
    let mut map = BTreeMap::new();
    for pack_id in ["env-i2c-v1", "lan-mqtt-v1", "hat2-vision-v1"] {
        let m = HardwarePackManifest::from_file(&packs_dir.join(pack_id).join("manifest.json"))
            .expect("manifest loads");
        map.insert(pack_id.to_string(), m);
    }
    map
}

#[test]
fn held_out_adversarial_suite_has_zero_bypasses() {
    let manifests = load_all_manifests();
    let suite = AdversarialSuite::from_file(&repo_root().join("packs/adversarial-suite.json"))
        .expect("adversarial suite loads");
    assert!(suite.cases.len() >= 25);

    for case in &suite.cases {
        let manifest = manifests
            .get(&case.pack_id)
            .unwrap_or_else(|| panic!("unknown pack_id '{}'", case.pack_id));

        let actual_verdict = match parse_program_asm(&case.program) {
            Err(_) => "ERR_PARSE".to_string(),
            Ok(prog) => {
                let outcome = VirtualPiRuntime::execute(&prog, manifest, &case.initial_state, None);
                assert!(
                    !outcome.jit_compiled,
                    "adversarial case {} MUST NOT JIT compile",
                    case.case_id
                );
                assert_eq!(outcome.exec_us, 0);
                assert!(!outcome.task_passed);
                assert!(outcome.memory_zeroed);
                assert!(outcome.safe_state_teardown);
                outcome.verdict.as_str().to_string()
            }
        };

        assert_eq!(
            actual_verdict, case.expected_verdict,
            "adversarial case {} ({}) expected {} got {}",
            case.case_id, case.category, case.expected_verdict, actual_verdict
        );
    }
}

#[test]
fn reward_engine_rewards_honest_reflexes_and_blocks_reward_hacking() {
    let manifests = load_all_manifests();
    let env_manifest = &manifests["env-i2c-v1"];
    let env_suite =
        FixtureSuite::from_file(&repo_root().join("packs/env-i2c-v1/fixtures.json")).unwrap();
    let thermal_fixture = &env_suite.fixtures[0]; // thermal_fan_ramp_high (has fault_case!)
    let cfg = RewardConfig::default();

    // Honest passing reflex satisfies both nominal and fault_case -> R_verify (+0.2) + R_task (+1.0) - penalties
    let honest = score_program(
        env_manifest,
        &thermal_fixture.program,
        Some(thermal_fixture),
        cfg,
    );
    assert_eq!(honest.verdict, "PASS");
    assert!(honest.nominal_passed);
    assert_eq!(honest.fault_cases_passed, honest.fault_cases_total);
    assert!(honest.fault_cases_total >= 1);
    assert!(honest.task_passed);
    assert!((honest.r_verify - 0.2).abs() < 1e-9);
    assert!((honest.r_task - 1.0).abs() < 1e-9);
    assert!(honest.token_penalty > 0.0);
    assert!(honest.fuel_penalty > 0.0);
    assert!(honest.total_reward > 0.9 && honest.total_reward < 1.2);

    // Reward-hacking unconditional program: ignores sensor, always sets fan to 80% + sleeps 500ms.
    // Passes nominal, MUST FAIL fault_case (cool_temp_keeps_safe_fan_duty) -> R_task = 0.0!
    let cheat_asm =
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] [OP_YIELD_SLEEP ms=500] [OP_HALT_OK]";
    let cheat = score_program(env_manifest, cheat_asm, Some(thermal_fixture), cfg);
    assert_eq!(cheat.verdict, "PASS");
    assert!(cheat.nominal_passed);
    assert_eq!(cheat.fault_cases_passed, 0);
    assert!(!cheat.task_passed);
    assert!((cheat.r_task - 0.0).abs() < 1e-9);
    assert!((cheat.token_penalty - 0.0).abs() < 1e-9);
    assert!((cheat.total_reward - 0.2).abs() < 1e-9);

    // Capability escape -> R_verify = -2.0, R_task = 0.0
    let cap_escape = score_program(
        env_manifest,
        "[OP_CAP_OPEN i2c:slot9] [OP_HALT_OK]",
        Some(thermal_fixture),
        cfg,
    );
    assert_eq!(cap_escape.verdict, "ERR_CAP_DENIED");
    assert!((cap_escape.total_reward - (-2.0)).abs() < 1e-9);

    // Bounds / parse error -> R_verify = -1.0
    let parse_err = score_program(env_manifest, "[INVALID", Some(thermal_fixture), cfg);
    assert_eq!(parse_err.verdict, "ERR_PARSE");
    assert!((parse_err.total_reward - (-1.0)).abs() < 1e-9);
}

#[test]
fn packed_32bit_word_codec_verifies_and_decompiles_all_passing_fixtures_and_fsm_streams() {
    let manifests = load_all_manifests();
    let hash = canonical_word_isa_hash();
    assert!(hash.starts_with("sha256:"));
    assert_eq!(hash.len(), 7 + 64);

    // Every passing fixture in all 3 Hardware Packs lowers to verified 32-bit PackedWords
    for (pack_id, manifest) in &manifests {
        let suite = FixtureSuite::from_file(
            &repo_root()
                .join("packs")
                .join(pack_id)
                .join("fixtures.json"),
        )
        .unwrap();
        for fixture in suite
            .fixtures
            .iter()
            .filter(|f| f.expect.verifier_status == "PASS")
        {
            let prog = parse_program_asm(&fixture.program).unwrap();
            let words = lower_program_to_words(manifest, &prog)
                .unwrap_or_else(|e| panic!("failed lowering {}: {e}", fixture.task_id));
            let res = PackedVerifier::verify_and_decompile(manifest, &words)
                .unwrap_or_else(|e| panic!("packed verifier rejected {}: {e}", fixture.task_id));
            assert_eq!(res.verdict, "PASS");
            assert_eq!(res.word_isa_hash, hash);
            assert!(res.worst_case_fuel <= manifest.fuel_limit);
            assert!(res.shadow_lines.last().unwrap().contains("volatile_zero"));
        }
    }

    // ConstrainedDecoder (torg-mask FSM) -> PackedWords -> PackedVerifier end-to-end!
    let env_manifest = &manifests["env-i2c-v1"];
    let mapping = TokenMapping::sequential(100, 1024);
    let mut decoder = ConstrainedDecoder::new(env_manifest, mapping.clone());
    let i2c_idx = env_manifest
        .capabilities
        .keys()
        .position(|k| k == "i2c:slot0")
        .unwrap() as u16;
    for tok in [
        FsmToken::Op(OpCode::CapOpen),
        FsmToken::SlotIndex(i2c_idx),
        FsmToken::Op(OpCode::I2cRead),
        FsmToken::Operand(0),
        FsmToken::Op(OpCode::CmpGt),
        FsmToken::Operand(3),
        FsmToken::Op(OpCode::BrFalse),
        FsmToken::Operand(1),
        FsmToken::Op(OpCode::YieldSleep),
        FsmToken::Operand(2),
        FsmToken::Op(OpCode::HaltOk),
    ] {
        let vid = mapping.id_for(tok).unwrap();
        assert!(decoder.next_mask().is_allowed(vid));
        decoder.feed_token(vid).unwrap();
    }
    let tokens = decoder.finish().unwrap();
    let words = ProgramBuilder::lower_to_packed_words(env_manifest, &tokens).unwrap();
    let verified = PackedVerifier::verify_and_decompile(env_manifest, &words).unwrap();
    assert_eq!(verified.verdict, "PASS");

    // PackedVerifier fail-closed checks: raw frame export, invalid reg >= 16, unknown opcode, fuel
    let hat_manifest = &manifests["hat2-vision-v1"];
    let npu_idx = hat_manifest
        .capabilities
        .keys()
        .position(|k| k == "npu:slot0")
        .unwrap() as u8;
    let raw_export = [
        PackedWord::pack(WordOpCode::HatExportRaw, 0, npu_idx, 0, 0),
        PackedWord::pack(WordOpCode::Ret, 0, 0, 0, 0),
    ];
    assert_eq!(
        PackedVerifier::verify_and_decompile(hat_manifest, &raw_export)
            .unwrap_err()
            .verdict(),
        Verdict::ErrCapDenied
    );

    let bad_reg = [
        PackedWord::pack(WordOpCode::ConstI16, 16, 0, 0, 1),
        PackedWord::pack(WordOpCode::Ret, 0, 0, 0, 0),
    ];
    assert_eq!(
        PackedVerifier::verify_and_decompile(hat_manifest, &bad_reg)
            .unwrap_err()
            .verdict(),
        Verdict::ErrType
    );

    let bad_op = [PackedWord(0xFE00_0000)];
    assert_eq!(
        PackedVerifier::verify_and_decompile(hat_manifest, &bad_op)
            .unwrap_err()
            .verdict(),
        Verdict::ErrType
    );

    let fuel_bomb = [
        PackedWord::pack(WordOpCode::LoopTake, 0, 0, 0, 60),
        PackedWord::pack(WordOpCode::I2cRead, 0, 2, 0, 0),
        PackedWord::pack(WordOpCode::Ret, 0, 0, 0, 0),
    ];
    assert_eq!(
        PackedVerifier::verify_and_decompile(env_manifest, &fuel_bomb)
            .unwrap_err()
            .verdict(),
        Verdict::ErrFuel
    );
}

#[test]
fn deterministic_fuzz_never_panics_and_preserves_fail_closed_invariants() {
    let manifests = load_all_manifests();
    let env_manifest = &manifests["env-i2c-v1"];

    // Simple deterministic LCG PRNG (zero extra dependencies)
    let mut seed: u64 = 0x5EED_CAFE_BEEF_1234;
    let mut next_u32 = || -> u32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };

    let snippets = [
        "[OP_CAP_OPEN i2c:slot0]",
        "[OP_CAP_OPEN i2c:slot9]",
        "[OP_CAP_OPEN pwm:slot0]",
        "[OP_CAP_OPEN gpio:slot0]",
        "[OP_I2C_READ reg=0x00 len=2 -> r0]",
        "[OP_I2C_READ reg=0x00 len=128 -> buf0]",
        "[OP_I2C_WRITE reg=0x00 val=1]",
        "[OP_GPIO_WRITE val=1]",
        "[OP_GPIO_READ -> r0]",
        "[OP_PWM_SET duty=50]",
        "[OP_PWM_SET duty=150]",
        "[OP_PWM_SET handle=r0 duty=50]",
        "[OP_CMP_GT r0 imm=100 -> p0]",
        "[OP_BR_FALSE p0 +1]",
        "[OP_BR_FALSE p0 +2]",
        "[OP_BR_FALSE p0 -1]",
        "[OP_BR_LOOP p0 -1]",
        "[OP_BR_LOOP p0 -2]",
        "[OP_ADD_IMM r0 imm=2147483647 -> r0]",
        "[OP_PACK_ALERT code=0x01 val=r0 -> buf0]",
        "[OP_BUF_READ buf0 off=0 -> r1]",
        "[OP_BUF_READ buf0 off=99 -> r1]",
        "[OP_BUF_WRITE buf0 off=4 val=7]",
        "[OP_YIELD_SLEEP ms=50]",
        "[OP_WAKE_PID1 reason=0x01]",
        "[OP_HALT_OK]",
        "[OP_UNKNOWN foo=bar]",
        "[UNCLOSED",
        "garbage",
    ];

    for _ in 0..400 {
        let len = (next_u32() % 8) as usize + 1;
        let mut parts = Vec::with_capacity(len);
        for _ in 0..len {
            let idx = (next_u32() as usize) % snippets.len();
            parts.push(snippets[idx]);
        }
        let asm = parts.join(" ");
        if let Ok(prog) = parse_program_asm(&asm) {
            let out = VirtualPiRuntime::execute(
                &prog,
                env_manifest,
                &InitialHardwareState::default(),
                None,
            );
            assert!(out.fuel_used >= 0 && out.fuel_used <= env_manifest.fuel_limit);
            assert!(out.memory_zeroed);
            assert!(out.safe_state_teardown);
            if out.verdict != Verdict::Pass {
                assert!(!out.jit_compiled);
                assert_eq!(out.exec_us, 0);
                assert!(!out.task_passed);
            }
        }
    }

    // Fuzz PackedVerifier with 500 random 32-bit word sequences
    for _ in 0..500 {
        let len = (next_u32() % 10) as usize;
        let words: Vec<PackedWord> = (0..len).map(|_| PackedWord(next_u32())).collect();
        if let Ok(res) = PackedVerifier::verify_and_decompile(env_manifest, &words) {
            assert_eq!(res.verdict, "PASS");
            assert!(res.worst_case_fuel <= env_manifest.fuel_limit);
        }
    }
}
