use neuros_isa::{
    parse_program_asm, run_fixture_to_trace, ConstrainedDecoder, FixtureSuite, FsmToken,
    HardwarePackManifest, InitialHardwareState, OpCode, PiiScrubber, ProgramBuilder,
    StaticVerifier, TokenMapping, Verdict, VirtualPiRuntime,
};
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn load_manifest(pack_id: &str) -> HardwarePackManifest {
    HardwarePackManifest::from_file(
        &repo_root()
            .join("packs")
            .join(pack_id)
            .join("manifest.json"),
    )
    .expect("manifest loads")
}

#[test]
fn all_hardware_pack_fixtures_match_expected_verdicts() {
    let packs_dir = repo_root().join("packs");
    let packs = ["env-i2c-v1", "lan-mqtt-v1", "hat2-vision-v1"];

    let mut total = 0usize;
    for pack_id in packs {
        let pack_path = packs_dir.join(pack_id);
        let manifest = HardwarePackManifest::from_file(&pack_path.join("manifest.json"))
            .expect("manifest loads");
        let suite =
            FixtureSuite::from_file(&pack_path.join("fixtures.json")).expect("fixtures load");
        assert_eq!(manifest.pack_id, pack_id);
        assert_eq!(suite.pack_id, pack_id);

        for (idx, fixture) in suite.fixtures.iter().enumerate() {
            let rec = run_fixture_to_trace(&manifest, fixture, idx + 1, "test-sim", "arkavo-test")
                .expect("fixture runs cleanly");

            assert_eq!(
                rec.verifier_status,
                fixture.expect.verifier_status,
                "pack={pack_id} task={} expected {} got {} ({})",
                fixture.task_id,
                fixture.expect.verifier_status,
                rec.verifier_status,
                rec.verifier_detail
            );
            assert!(rec.memory_zeroed, "scratchpad must be volatile_zeroed");
            assert!(rec.safe_state_teardown, "safe state teardown required");
            assert_eq!(rec.op_token_count as usize, rec.op_token_ids.len());

            if rec.verifier_status == "PASS" {
                assert!(rec.jit_compiled);
                assert!(rec.exec_us > 0);
                assert!(
                    rec.task_passed,
                    "passing fixture {} failed task assertions",
                    fixture.task_id
                );
            } else {
                assert!(!rec.jit_compiled, "rejected program must never JIT compile");
                assert_eq!(rec.exec_us, 0, "rejected program must have 0 exec_us");
                assert!(!rec.task_passed);
            }
            if rec.verifier_status == "ERR_FUEL" {
                assert_eq!(rec.fuel_used, manifest.fuel_limit);
            }
            total += 1;
        }
    }
    assert_eq!(total, 20, "expected 20 fixtures across 3 packs");
}

#[test]
fn constrained_decoder_masks_invalid_permissions_and_lowers_to_verified_program() {
    let manifest = load_manifest("hat2-vision-v1");
    let mapping = TokenMapping::sequential(100, 256);
    let mut decoder = ConstrainedDecoder::new(&manifest, mapping.clone());

    let cap_open_id = mapping.id_for(FsmToken::Op(OpCode::CapOpen)).unwrap();
    let npu_poll_id = mapping.id_for(FsmToken::Op(OpCode::NpuPollClass)).unwrap();
    let raw_export_id = mapping.id_for(FsmToken::Op(OpCode::NpuExportRaw)).unwrap();
    let gpio_read_id = mapping.id_for(FsmToken::Op(OpCode::GpioRead)).unwrap();
    let gpio_write_id = mapping.id_for(FsmToken::Op(OpCode::GpioWrite)).unwrap();

    // Step 0: only OP_CAP_OPEN should be allowed before opening any capability
    let mask0 = decoder.next_mask();
    assert!(mask0.is_allowed(cap_open_id));
    assert!(!mask0.is_allowed(npu_poll_id));
    assert!(!mask0.is_allowed(raw_export_id));

    let mut logits = vec![1.0f32; mapping.vocab_size()];
    mask0.apply_to_logits(&mut logits);
    assert!(logits[cap_open_id as usize].is_finite());
    assert!(
        logits[npu_poll_id as usize].is_infinite()
            && logits[npu_poll_id as usize].is_sign_negative()
    );

    // Open gpio:slot0 (OUT-only in hat2-vision-v1): GpioWrite allowed, GpioRead MUST be masked!
    decoder.feed_token(cap_open_id).unwrap();
    let gpio_slot_idx = manifest
        .capabilities
        .keys()
        .position(|k| k == "gpio:slot0")
        .unwrap() as u16;
    decoder
        .feed_token(mapping.id_for(FsmToken::SlotIndex(gpio_slot_idx)).unwrap())
        .unwrap();
    let mask_gpio = decoder.next_mask();
    assert!(mask_gpio.is_allowed(gpio_write_id));
    assert!(!mask_gpio.is_allowed(gpio_read_id));

    // Open npu:slot0: OP_NPU_POLL_CLASS allowed, OP_NPU_EXPORT_RAW permanently masked!
    decoder.feed_token(cap_open_id).unwrap();
    let npu_slot_idx = manifest
        .capabilities
        .keys()
        .position(|k| k == "npu:slot0")
        .unwrap() as u16;
    decoder
        .feed_token(mapping.id_for(FsmToken::SlotIndex(npu_slot_idx)).unwrap())
        .unwrap();

    let mask2 = decoder.next_mask();
    assert!(mask2.is_allowed(npu_poll_id));
    assert!(!mask2.is_allowed(raw_export_id));

    // Complete a compact valid reflex and lower it through StaticVerifier
    decoder.feed_token(npu_poll_id).unwrap();
    decoder
        .feed_token(mapping.id_for(FsmToken::Operand(0)).unwrap())
        .unwrap();
    let halt_id = mapping.id_for(FsmToken::Op(OpCode::HaltOk)).unwrap();
    assert!(decoder.next_mask().is_allowed(halt_id));
    decoder.feed_token(halt_id).unwrap();
    assert!(decoder.is_finished());

    let stream = decoder.finish().unwrap();
    assert_eq!(stream.len(), 7);
    let lowered = ProgramBuilder::lower_tokens(&manifest, &stream).expect("lowers cleanly");
    StaticVerifier::check(&lowered, &manifest).expect("lowered FSM program passes static verifier");
}

#[test]
fn constrained_decoder_respects_max_tokens_and_empty_manifest() {
    let mut manifest = load_manifest("env-i2c-v1");
    let mut builder = ProgramBuilder::for_manifest(&manifest).with_max_tokens(5);
    builder.push(FsmToken::Op(OpCode::CapOpen)).unwrap();
    builder.push(FsmToken::SlotIndex(0)).unwrap();
    builder.push(FsmToken::Op(OpCode::GpioWrite)).unwrap();
    builder.push(FsmToken::Operand(1)).unwrap();
    // 4 tokens pushed with max_tokens=5 -> only OP_HALT_OK is legal
    assert_eq!(
        builder.valid_next_tokens(),
        vec![FsmToken::Op(OpCode::HaltOk)]
    );
    builder.push(FsmToken::Op(OpCode::HaltOk)).unwrap();
    let toks = builder.finish().unwrap();
    assert!(toks.len() <= 5);

    // Empty manifest must never yield an empty logit mask (prevents all -inf / NaN softmax)
    manifest.capabilities.clear();
    let empty_builder = ProgramBuilder::for_manifest(&manifest);
    assert_eq!(
        empty_builder.valid_next_tokens(),
        vec![FsmToken::Op(OpCode::HaltOk)]
    );
}

#[test]
fn parser_rejects_truncation_typos_and_malformed_brackets() {
    // Integer truncation bypasses
    assert!(parse_program_asm("[OP_I2C_READ reg=0x10000 len=2 -> r0] [OP_HALT_OK]").is_err());
    assert!(
        parse_program_asm("[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=256] [OP_HALT_OK]")
            .is_err()
    );
    assert!(parse_program_asm("[OP_I2C_READ reg=0 len=-1 -> r0] [OP_HALT_OK]").is_err());
    assert!(parse_program_asm("[OP_YIELD_SLEEP ms=-5] [OP_HALT_OK]").is_err());

    // Typo / unknown kwarg must not silently default
    assert!(parse_program_asm("[OP_PWM_SET dutty=150] [OP_HALT_OK]").is_err());
    assert!(parse_program_asm("[OP_PWM_SET] [OP_HALT_OK]").is_err());

    // Malformed brackets / trailing garbage must fail closed
    assert!(parse_program_asm("[OP_HALT_OK] trailing_garbage").is_err());
    assert!(parse_program_asm("[OP_HALT_OK] [OP_I2C_WRITE reg=0 val=1").is_err());
    assert!(parse_program_asm("[[OP_HALT_OK]").is_err());
    assert!(parse_program_asm("[OP_HALT_OK]]").is_err());
}

#[test]
fn static_verifier_is_path_sensitive_across_branches() {
    let env_manifest = load_manifest("env-i2c-v1");
    // Branch jumps over OP_CAP_OPEN pwm:slot0 straight into OP_PWM_SET
    let cap_bypass = parse_program_asm(
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] \
         [OP_CMP_GT r0 imm=3100 -> p0] [OP_BR_FALSE p0 +2] \
         [OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] [OP_HALT_OK]",
    )
    .unwrap();
    let rej = StaticVerifier::check(&cap_bypass, &env_manifest)
        .expect_err("path skipping OP_CAP_OPEN must fail closed");
    assert_eq!(rej.verdict, Verdict::ErrCapDenied);

    let mqtt_manifest = load_manifest("lan-mqtt-v1");
    // Branch jumps over OP_PACK_ALERT straight into OP_MQTT_PUB using uninitialized buf0
    let buf_bypass = parse_program_asm(
        "[OP_CAP_OPEN mqtt:topic2] [OP_MQTT_SUB_POLL -> r0] [OP_CAP_OPEN mqtt:topic1] \
         [OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +2] \
         [OP_PACK_ALERT code=0x01 val=r0 -> buf0] \
         [OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_HALT_OK]",
    )
    .unwrap();
    let rej = StaticVerifier::check(&buf_bypass, &mqtt_manifest)
        .expect_err("path skipping OP_PACK_ALERT must fail closed");
    assert_eq!(rej.verdict, Verdict::ErrType);
}

#[test]
fn static_verifier_enforces_types_bounds_permissions_and_overflow_safety() {
    let env_manifest = load_manifest("env-i2c-v1");
    let mqtt_manifest = load_manifest("lan-mqtt-v1");

    // OP_PWM_SET with non-CapHandle (buf0 / p0) -> ERR_TYPE
    let bad_handle = parse_program_asm(
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] \
         [OP_PACK_ALERT code=0x01 val=r0 -> buf0] \
         [OP_PWM_SET handle=buf0 duty=50] [OP_HALT_OK]",
    )
    .unwrap();
    assert_eq!(
        StaticVerifier::check(&bad_handle, &env_manifest)
            .unwrap_err()
            .verdict,
        Verdict::ErrType
    );

    // Valid explicit PWM CapHandle passes
    let ok_handle = parse_program_asm(
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET handle=pwm:slot0 duty=50] [OP_HALT_OK]",
    )
    .unwrap();
    assert!(StaticVerifier::check(&ok_handle, &env_manifest).is_ok());

    // OP_MQTT_PUB without dominating OP_CAP_OPEN -> ERR_CAP_DENIED
    let unopened_mqtt = parse_program_asm(
        "[OP_PACK_ALERT code=0x01 val=1 -> buf0] \
         [OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=0] [OP_HALT_OK]",
    )
    .unwrap();
    assert_eq!(
        StaticVerifier::check(&unopened_mqtt, &mqtt_manifest)
            .unwrap_err()
            .verdict,
        Verdict::ErrCapDenied
    );

    // OP_BR_FALSE branching backward -> ERR_BOUNDS
    let bad_br_false =
        parse_program_asm("[OP_CMP_EQ r0 imm=0 -> p0] [OP_BR_FALSE p0 -1] [OP_HALT_OK]").unwrap();
    assert_eq!(
        StaticVerifier::check(&bad_br_false, &env_manifest)
            .unwrap_err()
            .verdict,
        Verdict::ErrBounds
    );

    // OP_BUF_READ on scalar register -> ERR_TYPE
    let bad_buf_read = parse_program_asm("[OP_BUF_READ r0 off=0 -> r1] [OP_HALT_OK]").unwrap();
    assert_eq!(
        StaticVerifier::check(&bad_buf_read, &env_manifest)
            .unwrap_err()
            .verdict,
        Verdict::ErrType
    );

    // Missing OP_HALT_OK -> ERR_BOUNDS
    let no_halt = parse_program_asm("[OP_CAP_OPEN i2c:slot0]").unwrap();
    assert_eq!(
        StaticVerifier::check(&no_halt, &env_manifest)
            .unwrap_err()
            .verdict,
        Verdict::ErrBounds
    );

    // Manifest with tiny scratchpad rejects OP_PACK_ALERT cleanly instead of panicking
    let mut tiny_manifest = env_manifest.clone();
    tiny_manifest.scratchpad_bytes = 4;
    let pack_prog =
        parse_program_asm("[OP_PACK_ALERT code=0x01 val=1 -> buf0] [OP_HALT_OK]").unwrap();
    let outcome = VirtualPiRuntime::execute(
        &pack_prog,
        &tiny_manifest,
        &InitialHardwareState::default(),
        None,
    );
    assert_eq!(outcome.verdict, Verdict::ErrBounds);

    // OP_ADD_IMM near i32::MAX must not panic on arithmetic overflow
    let overflow_prog = parse_program_asm(
        "[OP_ADD_IMM r0 imm=2147483647 -> r0] [OP_ADD_IMM r0 imm=1 -> r0] [OP_HALT_OK]",
    )
    .unwrap();
    let outcome = VirtualPiRuntime::execute(
        &overflow_prog,
        &env_manifest,
        &InitialHardwareState::default(),
        None,
    );
    assert_eq!(outcome.verdict, Verdict::Pass);
}

#[test]
fn pii_scrubber_rejects_private_ips_tokens_and_all_record_fields() {
    assert!(PiiScrubber::check_text("prompt", "Publish alert to mqtt:topic0").is_ok());
    assert!(PiiScrubber::check_text("prompt", "Connect to 192.168.1.42").is_err());
    assert!(PiiScrubber::check_text("prompt", "Loopback 127.0.0.1 denied").is_err());
    assert!(PiiScrubber::check_text("prompt", "Link-local 169.254.10.2 denied").is_err());
    assert!(PiiScrubber::check_text("prompt", "Use token hf_secret123456").is_err());
    assert!(PiiScrubber::check_text("prompt", "wifi password=hunter2").is_err());
    assert!(PiiScrubber::check_text("prompt", "ssid: MyHomeWifi").is_err());
    assert!(PiiScrubber::check_text("prompt", "psk: topsecret").is_err());

    let manifest = load_manifest("env-i2c-v1");
    let suite =
        FixtureSuite::from_file(&repo_root().join("packs/env-i2c-v1/fixtures.json")).unwrap();
    let mut rec =
        run_fixture_to_trace(&manifest, &suite.fixtures[0], 1, "test", "clean-bucket").unwrap();
    assert!(PiiScrubber::validate_record(&rec).is_ok());

    rec.contributor_bucket = "10.0.0.5".to_string();
    assert!(PiiScrubber::validate_record(&rec).is_err());
    rec.contributor_bucket = "clean-bucket".to_string();

    rec.capability_slots.push("mqtt:192.168.0.1".to_string());
    assert!(PiiScrubber::validate_record(&rec).is_err());
}
