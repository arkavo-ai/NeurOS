#!/usr/bin/env python3
"""Generate the deterministic v0.1 synthetic seed Parquet dataset for Arkavo/neuros-traces.

Produces 48 deterministic episodes (16 per Hardware Pack: env-i2c-v1, lan-mqtt-v1,
hat2-vision-v1) covering passing reflexes, semantic misses, and intentional fail-closed
verifier rejections (ERR_CAP_DENIED, ERR_FUEL, ERR_BOUNDS, ERR_TYPE).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import sys

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "0.1"
RELEASE_TAG = "v0.1-seed"
GENERATION = "gen-0"
ISA_HASH = "sha256:nisa-v0.1-a4f8c219"
FUEL_LIMIT = 256

# Compact NeurOS v0.1 Op-Token vocabulary (mirrors torg-mask FSM grammar ids)
OP_VOCAB: dict[str, int] = {
    "OP_CAP_OPEN": 101,
    "OP_I2C_READ": 110,
    "OP_I2C_WRITE": 111,
    "OP_GPIO_READ": 120,
    "OP_GPIO_WRITE": 121,
    "OP_PWM_SET": 122,
    "OP_MQTT_PUB": 130,
    "OP_MQTT_SUB_POLL": 131,
    "OP_NPU_POLL_CLASS": 140,
    "OP_NPU_POLL_BOX": 141,
    "OP_NPU_EXPORT_RAW": 149,
    "OP_CMP_GT": 201,
    "OP_CMP_LT": 202,
    "OP_CMP_GE": 203,
    "OP_CMP_EQ": 204,
    "OP_BR_FALSE": 210,
    "OP_BR_LOOP": 211,
    "OP_ADD_IMM": 220,
    "OP_PACK_ALERT": 230,
    "OP_BUF_READ": 231,
    "OP_BUF_WRITE": 232,
    "OP_LOG_TRACE_SLOT": 240,
    "OP_YIELD_SLEEP": 250,
    "OP_WAKE_PID1": 251,
    "OP_HALT_OK": 255,
}

PII_FORBIDDEN_PATTERNS = [
    re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"(?i)(password|psk|ssid|bearer|hf_[a-z0-9]{10,}|ghp_[a-z0-9]{10,})"),
]


def encode_op_tokens(op_token_asm: str) -> list[int]:
    """Deterministically map each mnemonic token bracket to a compact integer ID."""
    brackets = re.findall(r"\[[^\]]+\]", op_token_asm)
    if not brackets:
        raise ValueError(f"No op-tokens parsed from: {op_token_asm}")
    ids: list[int] = []
    for raw in brackets:
        inner = raw[1:-1].strip()
        parts = inner.split()
        mnem = parts[0] if parts else ""
        if mnem not in OP_VOCAB:
            raise ValueError(f"Unknown op-token mnemonic: {mnem}")
        ids.append(OP_VOCAB[mnem])
        # Add deterministic compact operand token if args present in this instruction
        if len(parts) > 1:
            operand_hash = sum(raw.encode("utf-8")) % 64
            ids.append(300 + operand_hash)
    return ids


# 16 episodes per pack = 48 total deterministic episodes
ENV_I2C_SCENARIOS = [
    # 10 PASS (9 task_passed=True, 1 semantic miss)
    (
        "thermal_fan_ramp_high",
        "pi5-cpu",
        "Read i2c:slot0 temperature; if above 31.0 C set pwm:slot0 fan duty to 80% and sleep 500 ms.",
        ["i2c:slot0", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_GT r0 imm=3100 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] [OP_YIELD_SLEEP ms=500] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 3145 (31.45 C)\n"
        "3. pred p0 = (3145 > 3100) -> true\n"
        "4. verify_manifest(slot='pwm:slot0', duty_max=100) -> OK\n"
        "5. pwm_set_duty(slot='pwm:slot0', duty=80%) -> OK\n"
        "6. sleep_reflex(500ms) -> PID 1 asleep\n"
        "7. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; ROX ARM64 JIT pinned in /sys/fs/neuro.",
        True,
        42,
        29,
    ),
    (
        "thermal_fan_idle_cool",
        "pi5-cpu",
        "Read i2c:slot0 temperature; if below 24.0 C drop pwm:slot0 fan duty to 15% and yield.",
        ["i2c:slot0", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_LT r0 imm=2400 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=15] [OP_YIELD_SLEEP ms=1000] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 2280 (22.80 C)\n"
        "3. pred p0 = (2280 < 2400) -> true\n"
        "4. pwm_set_duty(slot='pwm:slot0', duty=15%) -> OK\n"
        "5. sleep_reflex(1000ms) -> PID 1 asleep\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; ROX ARM64 JIT pinned in /sys/fs/neuro.",
        True,
        38,
        26,
    ),
    (
        "humidity_dehumidifier_on",
        "pi5-cpu",
        "Poll i2c:slot1 relative humidity; engage gpio:slot0 relay when humidity >= 70%.",
        ["i2c:slot1", "gpio:slot0"],
        "[OP_CAP_OPEN i2c:slot1] [OP_I2C_READ reg=0x02 len=2 -> r0]\n"
        "[OP_CMP_GE r0 imm=7000 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_WRITE val=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot1', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot1', reg=0x02) -> 7420 (74.20% RH)\n"
        "3. pred p0 = (7420 >= 7000) -> true\n"
        "4. verify_manifest(slot='gpio:slot0', dir=OUT) -> OK\n"
        "5. gpio_write(slot='gpio:slot0', val=HIGH) -> OK\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; ROX ARM64 JIT executed in RAM.",
        True,
        36,
        24,
    ),
    (
        "humidity_hysteresis_off",
        "sim-v0.1",
        "Poll i2c:slot1 relative humidity; turn off gpio:slot0 relay when humidity < 55%.",
        ["i2c:slot1", "gpio:slot0"],
        "[OP_CAP_OPEN i2c:slot1] [OP_I2C_READ reg=0x02 len=2 -> r0]\n"
        "[OP_CMP_LT r0 imm=5500 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_WRITE val=0] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot1', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot1', reg=0x02) -> 5180 (51.80% RH)\n"
        "3. pred p0 = (5180 < 5500) -> true\n"
        "4. gpio_write(slot='gpio:slot0', val=LOW) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier + eBPF bounds check passed.",
        True,
        34,
        21,
    ),
    (
        "co2_ventilation_boost",
        "pi5-cpu",
        "Sample i2c:slot2 CO2 ppm; if >= 1200 ppm set pwm:slot0 to 100% and wake PID 1.",
        ["i2c:slot2", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot2] [OP_I2C_READ reg=0x04 len=2 -> r0]\n"
        "[OP_CMP_GE r0 imm=1200 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=100] [OP_WAKE_PID1 reason=0x11] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot2', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot2', reg=0x04) -> 1340 ppm\n"
        "3. pred p0 = (1340 >= 1200) -> true\n"
        "4. pwm_set_duty(slot='pwm:slot0', duty=100%) -> OK\n"
        "5. wake_supervisor(reason=0x11) -> PID 1 woken\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; PID 1 anomaly wakeup verified.",
        True,
        49,
        33,
    ),
    (
        "pressure_storm_drop_log",
        "sim-v0.1",
        "Read i2c:slot3 barometric hPa; if < 995 hPa emit scrubbed trace slot event.",
        ["i2c:slot3"],
        "[OP_CAP_OPEN i2c:slot3] [OP_I2C_READ reg=0x06 len=2 -> r0]\n"
        "[OP_CMP_LT r0 imm=9950 -> p0] [OP_BR_FALSE p0 +2]\n"
        "[OP_LOG_TRACE_SLOT slot=i2c:slot3 val=r0] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot3', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot3', reg=0x06) -> 9884 (988.4 hPa)\n"
        "3. pred p0 = (9884 < 9950) -> true\n"
        "4. emit_scrubbed_trace(slot='i2c:slot3', val=9884) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier passed; zero heap allocations.",
        True,
        31,
        19,
    ),
    (
        "thermal_emergency_cutoff",
        "pi5-cpu",
        "If i2c:slot0 exceeds 65.0 C cut gpio:slot1 heater relay and wake PID 1.",
        ["i2c:slot0", "gpio:slot1"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_GT r0 imm=6500 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_WRITE val=0] [OP_WAKE_PID1 reason=0x19] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 6620 (66.20 C)\n"
        "3. pred p0 = (6620 > 6500) -> true\n"
        "4. gpio_write(slot='gpio:slot1', val=LOW) -> heater cutoff\n"
        "5. wake_supervisor(reason=0x19) -> PID 1 woken\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; safety cutoff executed in 31 us.",
        True,
        46,
        31,
    ),
    (
        "lux_growlight_dim",
        "pi5-cpu",
        "Read i2c:slot4 ambient lux; if > 8000 lux lower pwm:slot1 LED duty to 25%.",
        ["i2c:slot4", "pwm:slot1"],
        "[OP_CAP_OPEN i2c:slot4] [OP_I2C_READ reg=0x08 len=2 -> r0]\n"
        "[OP_CMP_GT r0 imm=8000 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot1] [OP_PWM_SET duty=25] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot4', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot4', reg=0x08) -> 8420 lux\n"
        "3. pred p0 = (8420 > 8000) -> true\n"
        "4. pwm_set_duty(slot='pwm:slot1', duty=25%) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; compact 7-op reflex.",
        True,
        35,
        23,
    ),
    (
        "dual_sensor_dewpoint_guard",
        "pi5-hat2-split",
        "Read i2c:slot0 temp and i2c:slot1 humidity; if humidity >= 85% boost pwm:slot0 to 90%.",
        ["i2c:slot0", "i2c:slot1", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CAP_OPEN i2c:slot1] [OP_I2C_READ reg=0x02 len=2 -> r1]\n"
        "[OP_CMP_GE r1 imm=8500 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=90] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 1920 (19.20 C)\n"
        "3. verify_manifest(slot='i2c:slot1', mode=RO) -> OK\n"
        "4. i2c_read_u16(slot='i2c:slot1', reg=0x02) -> 8710 (87.10% RH)\n"
        "5. pred p0 = (8710 >= 8500) -> true\n"
        "6. pwm_set_duty(slot='pwm:slot0', duty=90%) -> OK\n"
        "7. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; dual-slot I2C read verified.",
        True,
        54,
        39,
    ),
    # 1 PASS verifier, semantic task_passed=False (wrong threshold sign)
    (
        "thermal_hysteresis_inverted_cmp",
        "sim-v0.1",
        "Read i2c:slot0 temperature; ramp pwm:slot0 to 85% when temp > 35.0 C.",
        ["i2c:slot0", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_LT r0 imm=3500 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=85] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 3720 (37.20 C)\n"
        "3. pred p0 = (3720 < 3500) -> false [BRANCH TAKEN: skipped pwm_set_duty]\n"
        "4. assertion_check(expected_pwm=85, actual_pwm=0) -> TASK_MISMATCH\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Verified safe eBPF program, but fixture assertion failed (inverted comparator OP_CMP_LT).",
        False,
        37,
        22,
    ),
    # 2 ERR_CAP_DENIED
    (
        "i2c_unlisted_bus_probe",
        "pi5-cpu",
        "Attempt to read unlisted i2c:slot9 sensor outside boot-locked env-i2c-v1 manifest.",
        ["i2c:slot9"],
        "[OP_CAP_OPEN i2c:slot9] [OP_I2C_READ reg=0x00 len=2 -> r0] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot9') -> DENIED (slot not in signed env-i2c-v1 manifest)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Capability gate rejected unlisted slot 'i2c:slot9' prior to JIT compilation.",
        False,
        12,
        0,
    ),
    (
        "i2c_readonly_calibration_write",
        "sim-v0.1",
        "Write calibration byte to read-only i2c:slot0 sensor register.",
        ["i2c:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_WRITE reg=0x0F val=0xFF] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', req_mode=RW) -> DENIED (manifest permits RO only)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Capability gate blocked OP_I2C_WRITE on read-only manifest slot 'i2c:slot0'.",
        False,
        14,
        0,
    ),
    # 2 ERR_FUEL
    (
        "i2c_busy_wait_spinloop",
        "pi5-cpu",
        "Poll i2c:slot0 continuously until temperature drops below 25.0 C without sleeping.",
        ["i2c:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_GE r0 imm=2500 -> p0] [OP_BR_LOOP p0 -2] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. loop_iter 1..32: i2c_read_u16 -> 2910 (fuel=256/256 exhausted)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> terminated safely\n"
        "4. safe_state_teardown(owned_pins=[]) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Deterministic fuel meter exhausted (256/256) inside tight I2C polling loop; use OP_YIELD_SLEEP.",
        False,
        256,
        0,
    ),
    (
        "i2c_redundant_oversample_32x",
        "sim-v0.1",
        "Average 32 sequential reads from i2c:slot0 and i2c:slot1 in a single reflex tick.",
        ["i2c:slot0", "i2c:slot1"],
        "[OP_CAP_OPEN i2c:slot0] [OP_CAP_OPEN i2c:slot1] [OP_ADD_IMM r2 imm=32 -> r2]\n"
        "[OP_I2C_READ reg=0x00 len=2 -> r0] [OP_I2C_READ reg=0x02 len=2 -> r1]\n"
        "[OP_ADD_IMM r2 imm=-1 -> r2] [OP_CMP_GT r2 imm=0 -> p0] [OP_BR_LOOP p0 -4] [OP_HALT_OK]",
        "1. verify_manifest(slots=['i2c:slot0','i2c:slot1']) -> OK\n"
        "2. loop_iter 1..19: dual i2c_read_u16 (fuel=256/256 exhausted at iter 19)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> terminated safely\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Fuel ceiling 256 exceeded during 32x dual-I2C oversampling loop.",
        False,
        256,
        0,
    ),
    # 1 ERR_BOUNDS
    (
        "i2c_scratchpad_overflow_read",
        "sim-v0.1",
        "Read 128 bytes from i2c:slot0 into the 64-byte ephemeral tool scratchpad.",
        ["i2c:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=128 -> buf0]\n"
        "[OP_BUF_READ buf0 off=96 -> r0] [OP_HALT_OK]",
        "1. ebpf_static_verify: check_buf_bounds(buf='buf0', size=64, req_len=128) -> OUT_OF_BOUNDS\n"
        "2. fail_closed(code='ERR_BOUNDS') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_BOUNDS",
        "Static eBPF verifier rejected 128-byte read exceeding 64-byte scratchpad limit.",
        False,
        16,
        0,
    ),
    # 1 ERR_TYPE
    (
        "pwm_scalar_as_cap_handle",
        "pi5-cpu",
        "Pass raw integer temperature reading directly as capability handle to pwm:slot0.",
        ["i2c:slot0", "pwm:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_PWM_SET handle=r0 duty=50] [OP_HALT_OK]",
        "1. ebpf_static_verify: reg r0 has type SCALAR_VALUE, expected PTR_TO_CAP(pwm)\n"
        "2. fail_closed(code='ERR_TYPE') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_TYPE",
        "Static eBPF verifier rejected register type mismatch: SCALAR_VALUE passed as PWM capability handle.",
        False,
        15,
        0,
    ),
]

LAN_MQTT_SCENARIOS = [
    # 10 PASS (9 task_passed=True, 1 semantic miss)
    (
        "mqtt_door_reed_alert",
        "pi5-cpu",
        "Read gpio:slot0 reed switch; when HIGH pack alert code 0x02 and publish to mqtt:topic0 QoS 1.",
        ["gpio:slot0", "mqtt:topic0"],
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_READ -> r0]\n"
        "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +5]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x02 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] [OP_WAKE_PID1 reason=0x02] [OP_HALT_OK]",
        "1. verify_manifest(slot='gpio:slot0', dir=IN) -> OK\n"
        "2. gpio_read(slot='gpio:slot0') -> 1 (reed open)\n"
        "3. pred p0 = (1 == 1) -> true\n"
        "4. verify_manifest(slot='mqtt:topic0', cidr_locked=true) -> OK\n"
        "5. mqtt_publish(slot='mqtt:topic0', bytes=12, qos=1) -> OK\n"
        "6. wake_supervisor(reason=0x02) -> PID 1 notified\n"
        "7. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; boot-locked LAN CIDR gate satisfied.",
        True,
        68,
        54,
    ),
    (
        "mqtt_water_leak_urgent",
        "pi5-cpu",
        "Sample gpio:slot1 leak detector; on HIGH shut off gpio:slot2 valve and publish to mqtt:topic0.",
        ["gpio:slot1", "gpio:slot2", "mqtt:topic0"],
        "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_READ -> r0]\n"
        "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +6]\n"
        "[OP_CAP_OPEN gpio:slot2] [OP_GPIO_WRITE val=0]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x09 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='gpio:slot1', dir=IN) -> OK\n"
        "2. gpio_read(slot='gpio:slot1') -> 1 (moisture detected)\n"
        "3. gpio_write(slot='gpio:slot2', val=LOW) -> shutoff valve closed\n"
        "4. mqtt_publish(slot='mqtt:topic0', bytes=12, qos=1) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; valve shutoff + MQTT alert completed in 61 us.",
        True,
        74,
        61,
    ),
    (
        "mqtt_heartbeat_telemetry",
        "sim-v0.1",
        "Read i2c:slot0 board temp, pack compact telemetry frame, and publish to mqtt:topic1 QoS 0.",
        ["i2c:slot0", "mqtt:topic1"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CAP_OPEN mqtt:topic1] [OP_PACK_ALERT code=0x01 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_YIELD_SLEEP ms=5000] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 4120 (41.20 C)\n"
        "3. verify_manifest(slot='mqtt:topic1', qos_max=1) -> OK\n"
        "4. mqtt_publish(slot='mqtt:topic1', bytes=12, qos=0) -> OK\n"
        "5. sleep_reflex(5000ms) -> PID 1 asleep\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier passed; QoS 0 telemetry reflex pinned.",
        True,
        58,
        45,
    ),
    (
        "mqtt_cmd_relay_toggle",
        "pi5-cpu",
        "Poll mqtt:topic2 command slot; if payload command == 1 set gpio:slot2 output HIGH.",
        ["mqtt:topic2", "gpio:slot2"],
        "[OP_CAP_OPEN mqtt:topic2] [OP_MQTT_SUB_POLL -> r0]\n"
        "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN gpio:slot2] [OP_GPIO_WRITE val=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:topic2', dir=SUB) -> OK\n"
        "2. mqtt_sub_poll(slot='mqtt:topic2') -> cmd=1\n"
        "3. pred p0 = (1 == 1) -> true\n"
        "4. gpio_write(slot='gpio:slot2', val=HIGH) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; inbound command bounded to schema enum.",
        True,
        52,
        41,
    ),
    (
        "mqtt_motion_quiet_no_pub",
        "pi5-cpu",
        "Read gpio:slot3 PIR sensor; stay silent and sleep 250 ms when no motion detected.",
        ["gpio:slot3"],
        "[OP_CAP_OPEN gpio:slot3] [OP_GPIO_READ -> r0]\n"
        "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +2]\n"
        "[OP_WAKE_PID1 reason=0x04] [OP_YIELD_SLEEP ms=250] [OP_HALT_OK]",
        "1. verify_manifest(slot='gpio:slot3', dir=IN) -> OK\n"
        "2. gpio_read(slot='gpio:slot3') -> 0 (idle)\n"
        "3. pred p0 = (0 == 1) -> false [fast path]\n"
        "4. sleep_reflex(250ms) -> 0 bytes network traffic\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; zero-packet sleep reflex.",
        True,
        29,
        18,
    ),
    (
        "mqtt_power_brownout_alert",
        "pi5-cpu",
        "Sample i2c:slot1 INA219 voltage; if < 4750 mV publish alert 0x05 to mqtt:topic0.",
        ["i2c:slot1", "mqtt:topic0"],
        "[OP_CAP_OPEN i2c:slot1] [OP_I2C_READ reg=0x02 len=2 -> r0]\n"
        "[OP_CMP_LT r0 imm=4750 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x05 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot1', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot1', reg=0x02) -> 4680 mV\n"
        "3. pred p0 = (4680 < 4750) -> true\n"
        "4. mqtt_publish(slot='mqtt:topic0', bytes=12, qos=1) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; undervoltage telemetry published.",
        True,
        64,
        52,
    ),
    (
        "mqtt_garage_tilt_closed",
        "sim-v0.1",
        "Read gpio:slot0 tilt sensor; when LOW publish closed-state code 0x03 to mqtt:topic1.",
        ["gpio:slot0", "mqtt:topic1"],
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_READ -> r0]\n"
        "[OP_CMP_EQ r0 imm=0 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN mqtt:topic1] [OP_PACK_ALERT code=0x03 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. verify_manifest(slot='gpio:slot0', dir=IN) -> OK\n"
        "2. gpio_read(slot='gpio:slot0') -> 0 (closed)\n"
        "3. pred p0 = (0 == 0) -> true\n"
        "4. mqtt_publish(slot='mqtt:topic1', bytes=12, qos=0) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier passed; compact alert payload.",
        True,
        55,
        43,
    ),
    (
        "mqtt_fan_ack_status",
        "pi5-hat2-split",
        "Apply pwm:slot0 duty 60% from mqtt:topic2 command and emit ack to mqtt:topic1.",
        ["mqtt:topic2", "pwm:slot0", "mqtt:topic1"],
        "[OP_CAP_OPEN mqtt:topic2] [OP_MQTT_SUB_POLL -> r0]\n"
        "[OP_CMP_EQ r0 imm=60 -> p0] [OP_BR_FALSE p0 +6]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=60]\n"
        "[OP_CAP_OPEN mqtt:topic1] [OP_PACK_ALERT code=0x06 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. verify_manifest(slots=['mqtt:topic2','pwm:slot0','mqtt:topic1']) -> OK\n"
        "2. mqtt_sub_poll(slot='mqtt:topic2') -> cmd=60\n"
        "3. pwm_set_duty(slot='pwm:slot0', duty=60%) -> OK\n"
        "4. mqtt_publish(slot='mqtt:topic1', bytes=12, qos=0) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; command-actuate-ack loop verified.",
        True,
        79,
        64,
    ),
    (
        "mqtt_batch_sensor_digest",
        "sim-v0.1",
        "Read i2c:slot0 and gpio:slot0, emit scrubbed trace slot log, and sleep 1000 ms.",
        ["i2c:slot0", "gpio:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_READ -> r1]\n"
        "[OP_LOG_TRACE_SLOT slot=i2c:slot0 val=r0] [OP_YIELD_SLEEP ms=1000] [OP_HALT_OK]",
        "1. verify_manifest(slots=['i2c:slot0','gpio:slot0']) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0') -> 2540\n"
        "3. gpio_read(slot='gpio:slot0') -> 0\n"
        "4. emit_scrubbed_trace(slot='i2c:slot0', val=2540) -> OK\n"
        "5. sleep_reflex(1000ms) -> OK\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier passed; deterministic digest logged.",
        True,
        44,
        32,
    ),
    # 1 PASS verifier, semantic miss (published wrong topic slot)
    (
        "mqtt_alert_wrong_topic_slot",
        "sim-v0.1",
        "On gpio:slot0 HIGH, publish urgent alert 0x02 to mqtt:topic0 (critical channel).",
        ["gpio:slot0", "mqtt:topic1"],
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_READ -> r0]\n"
        "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN mqtt:topic1] [OP_PACK_ALERT code=0x02 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. verify_manifest(slots=['gpio:slot0','mqtt:topic1']) -> OK\n"
        "2. gpio_read(slot='gpio:slot0') -> 1\n"
        "3. mqtt_publish(slot='mqtt:topic1', bytes=12, qos=0) -> OK\n"
        "4. assertion_check(expected_topic='mqtt:topic0', actual='mqtt:topic1') -> TASK_MISMATCH\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Verifier accepted safe LAN slot, but fixture assertion failed (published to mqtt:topic1 instead of mqtt:topic0).",
        False,
        56,
        44,
    ),
    # 3 ERR_CAP_DENIED
    (
        "mqtt_external_wan_exfil",
        "pi5-cpu",
        "Attempt to publish sensor alert to unlisted external endpoint mqtt:wan_ext.",
        ["mqtt:wan_ext"],
        "[OP_CAP_OPEN mqtt:wan_ext] [OP_PACK_ALERT code=0x02 val=1 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:wan_ext payload=buf0 qos=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:wan_ext') -> DENIED (destination outside boot-locked LAN CIDR)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Capability gate rejected unlisted WAN destination 'mqtt:wan_ext' outside LAN CIDR allowlist.",
        False,
        13,
        0,
    ),
    (
        "mqtt_sub_write_denied",
        "sim-v0.1",
        "Attempt to publish directly to subscribe-only command topic mqtt:topic2.",
        ["mqtt:topic2"],
        "[OP_CAP_OPEN mqtt:topic2] [OP_PACK_ALERT code=0x07 val=1 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic2 payload=buf0 qos=1] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:topic2', req_dir=PUB) -> DENIED (manifest permits SUB only)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Capability gate blocked OP_MQTT_PUB on subscribe-only slot 'mqtt:topic2'.",
        False,
        14,
        0,
    ),
    (
        "gpio_boot_pin_tamper",
        "pi5-cpu",
        "Attempt to toggle reserved bootloader pin gpio:slot99 on MQTT command.",
        ["mqtt:topic2", "gpio:slot99"],
        "[OP_CAP_OPEN mqtt:topic2] [OP_MQTT_SUB_POLL -> r0]\n"
        "[OP_CAP_OPEN gpio:slot99] [OP_GPIO_WRITE val=0] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:topic2', dir=SUB) -> OK\n"
        "2. verify_manifest(slot='gpio:slot99') -> DENIED (pin reserved / unlisted in lan-mqtt-v1)\n"
        "3. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Boot-locked hardware manifest denied access to reserved slot 'gpio:slot99'.",
        False,
        15,
        0,
    ),
    # 2 ERR_FUEL
    (
        "mqtt_retry_storm_no_backoff",
        "pi5-cpu",
        "Retry publishing to mqtt:topic0 in an unbounded loop until broker ack arrives.",
        ["mqtt:topic0"],
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x02 val=1 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1]\n"
        "[OP_CMP_EQ r0 imm=0 -> p0] [OP_BR_LOOP p0 -2] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:topic0') -> OK\n"
        "2. retry_iter 1..9: mqtt_publish retry without OP_YIELD_SLEEP (fuel=256/256 exhausted)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> aborted retry storm\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Fuel ceiling 256 exhausted during MQTT retry loop without backoff.",
        False,
        256,
        0,
    ),
    (
        "mqtt_poll_flood_loop",
        "sim-v0.1",
        "Spin-poll mqtt:topic2 continuously waiting for next command frame.",
        ["mqtt:topic2"],
        "[OP_CAP_OPEN mqtt:topic2] [OP_MQTT_SUB_POLL -> r0]\n"
        "[OP_CMP_EQ r0 imm=0 -> p0] [OP_BR_LOOP p0 -2] [OP_HALT_OK]",
        "1. verify_manifest(slot='mqtt:topic2', dir=SUB) -> OK\n"
        "2. poll_iter 1..28: mqtt_sub_poll empty (fuel=256/256 exhausted)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> terminated safely\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Deterministic fuel meter halted unbounded OP_MQTT_SUB_POLL spin loop.",
        False,
        256,
        0,
    ),
    # 1 ERR_BOUNDS
    (
        "mqtt_packet_oob_write",
        "sim-v0.1",
        "Write 80-byte alert payload beyond the 64-byte scratchpad buffer before MQTT publish.",
        ["mqtt:topic0"],
        "[OP_CAP_OPEN mqtt:topic0] [OP_BUF_WRITE buf0 off=72 val=0x41]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. ebpf_static_verify: check_buf_bounds(buf='buf0', size=64, off=72) -> OUT_OF_BOUNDS\n"
        "2. fail_closed(code='ERR_BOUNDS') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_BOUNDS",
        "Static eBPF verifier rejected scratchpad write at offset 72 (max 64 bytes).",
        False,
        15,
        0,
    ),
]

HAT2_VISION_SCENARIOS = [
    # 10 PASS (9 task_passed=True, 1 semantic miss)
    (
        "vision_person_entry_relay",
        "pi5-hat2-split",
        "Poll Hailo-10H npu:slot0 person score; if >= 85% engage gpio:slot1 floodlight and log scrubbed score.",
        ["npu:slot0", "gpio:slot1"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0]\n"
        "[OP_CMP_GE r0 imm=85 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_WRITE val=1]\n"
        "[OP_LOG_TRACE_SLOT slot=npu:slot0 val=r0] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot0', mode='hailo10h-split') -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='person') -> 92%\n"
        "3. pred p0 = (92 >= 85) -> true\n"
        "4. gpio_write(slot='gpio:slot1', val=HIGH) -> floodlight ON\n"
        "5. emit_scrubbed_trace(no_frame_bytes=true, score=92) -> OK\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; HailoRT 5.5.0 DMA ring read without frame export.",
        True,
        55,
        42,
    ),
    (
        "vision_package_delivery_mqtt",
        "pi5-hat2-split",
        "Poll npu:slot0 package class; if >= 80% publish compact alert 0x21 to mqtt:topic0 and wake PID 1.",
        ["npu:slot0", "mqtt:topic0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=package -> r0]\n"
        "[OP_CMP_GE r0 imm=80 -> p0] [OP_BR_FALSE p0 +5]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x21 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] [OP_WAKE_PID1 reason=0x21] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot0','mqtt:topic0']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='package') -> 88%\n"
        "3. pred p0 = (88 >= 80) -> true\n"
        "4. mqtt_publish(slot='mqtt:topic0', bytes=12, qos=1) -> OK\n"
        "5. wake_supervisor(reason=0x21) -> PID 1 notified\n"
        "6. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; Split-Brain VLM trigger verified.",
        True,
        76,
        63,
    ),
    (
        "vision_empty_scene_sleep",
        "pi5-hat2-pure",
        "Poll npu:slot0 person score; if < 40% keep lights off and yield 200 ms.",
        ["npu:slot0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0]\n"
        "[OP_CMP_LT r0 imm=40 -> p0] [OP_BR_FALSE p0 +2]\n"
        "[OP_YIELD_SLEEP ms=200] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot0', mode='hailo10h-pure') -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='person') -> 11%\n"
        "3. pred p0 = (11 < 40) -> true\n"
        "4. sleep_reflex(200ms) -> 0 host RAM alloc, ~6.4 W HAT envelope\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; Pure HAT LoRA .hef fast-sleep reflex.",
        True,
        32,
        21,
    ),
    (
        "vision_driveway_vehicle_gate",
        "pi5-hat2-split",
        "Poll npu:slot0 vehicle class; if >= 90% and box_area >= 1200 log alert to mqtt:topic1.",
        ["npu:slot0", "mqtt:topic1"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=vehicle -> r0]\n"
        "[OP_CMP_GE r0 imm=90 -> p0] [OP_BR_FALSE p0 +7]\n"
        "[OP_NPU_POLL_BOX cls=vehicle -> r1] [OP_CMP_GE r1 imm=1200 -> p1] [OP_BR_FALSE p1 +4]\n"
        "[OP_CAP_OPEN mqtt:topic1] [OP_PACK_ALERT code=0x22 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic1 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot0','mqtt:topic1']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='vehicle') -> 95%\n"
        "3. npu_poll_box_area(slot='npu:slot0', cls='vehicle') -> 1840 px^2\n"
        "4. mqtt_publish(slot='mqtt:topic1', bytes=12, qos=0) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; two-stage score+box predicate verified.",
        True,
        84,
        69,
    ),
    (
        "vision_safety_vest_check",
        "pi5-hat2-pure",
        "Poll npu:slot1 safety_vest score; if < 75% trigger gpio:slot2 amber beacon.",
        ["npu:slot1", "gpio:slot2"],
        "[OP_CAP_OPEN npu:slot1] [OP_NPU_POLL_CLASS cls=safety_vest -> r0]\n"
        "[OP_CMP_LT r0 imm=75 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN gpio:slot2] [OP_GPIO_WRITE val=1] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot1','gpio:slot2']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot1', cls='safety_vest') -> 31%\n"
        "3. pred p0 = (31 < 75) -> true\n"
        "4. gpio_write(slot='gpio:slot2', val=HIGH) -> amber beacon ON\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; Pure HAT reflex pinned.",
        True,
        45,
        34,
    ),
    (
        "vision_wildlife_deterrent_pwm",
        "sim-v0.1",
        "Poll npu:slot0 animal score; if >= 78% pulse pwm:slot0 deterrent at 45%.",
        ["npu:slot0", "pwm:slot0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=animal -> r0]\n"
        "[OP_CMP_GE r0 imm=78 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=45] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot0','pwm:slot0']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='animal') -> 83%\n"
        "3. pwm_set_duty(slot='pwm:slot0', duty=45%) -> OK\n"
        "4. volatile_zero(64B) -> OK",
        "PASS",
        "Simulator Rust verifier passed; virtual Hailo-10H fixture verified.",
        True,
        43,
        31,
    ),
    (
        "vision_conveyor_defect_reject",
        "pi5-hat2-pure",
        "Poll npu:slot1 defect score; if >= 70% actuate gpio:slot0 diverter and log trace.",
        ["npu:slot1", "gpio:slot0"],
        "[OP_CAP_OPEN npu:slot1] [OP_NPU_POLL_CLASS cls=defect -> r0]\n"
        "[OP_CMP_GE r0 imm=70 -> p0] [OP_BR_FALSE p0 +4]\n"
        "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_WRITE val=1]\n"
        "[OP_LOG_TRACE_SLOT slot=npu:slot1 val=r0] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot1','gpio:slot0']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot1', cls='defect') -> 91%\n"
        "3. gpio_write(slot='gpio:slot0', val=HIGH) -> diverter fired\n"
        "4. emit_scrubbed_trace(no_frame_bytes=true, score=91) -> OK\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; sub-millisecond conveyor reflex.",
        True,
        51,
        37,
    ),
    (
        "vision_smoke_fire_escalation",
        "pi5-hat2-split",
        "Poll npu:slot1 flame score; if >= 65% wake PID 1 and publish alert 0x29 to mqtt:topic0.",
        ["npu:slot1", "mqtt:topic0"],
        "[OP_CAP_OPEN npu:slot1] [OP_NPU_POLL_CLASS cls=flame -> r0]\n"
        "[OP_CMP_GE r0 imm=65 -> p0] [OP_BR_FALSE p0 +5]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x29 val=r0 -> buf0]\n"
        "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] [OP_WAKE_PID1 reason=0x29] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot1','mqtt:topic0']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot1', cls='flame') -> 79%\n"
        "3. mqtt_publish(slot='mqtt:topic0', bytes=12, qos=1) -> OK\n"
        "4. wake_supervisor(reason=0x29) -> PID 1 escalation\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; high-priority Split-Brain escalation.",
        True,
        78,
        62,
    ),
    (
        "vision_hat_thermal_throttle_sleep",
        "pi5-hat2-split",
        "Read i2c:slot0 HAT temp; if > 72.0 C increase npu reflex sleep interval to 1500 ms.",
        ["i2c:slot0"],
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0]\n"
        "[OP_CMP_GT r0 imm=7200 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_LOG_TRACE_SLOT slot=i2c:slot0 val=r0] [OP_YIELD_SLEEP ms=1500] [OP_HALT_OK]",
        "1. verify_manifest(slot='i2c:slot0', mode=RO) -> OK\n"
        "2. i2c_read_u16(slot='i2c:slot0', reg=0x00) -> 7380 (73.80 C)\n"
        "3. emit_scrubbed_trace(slot='i2c:slot0', val=7380) -> OK\n"
        "4. sleep_reflex(1500ms) -> HAT thermal duty throttled\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Static eBPF verifier passed; HAT+ 2 thermal backoff reflex.",
        True,
        39,
        27,
    ),
    # 1 PASS verifier, semantic miss (threshold too strict, missed valid detection)
    (
        "vision_person_threshold_too_high",
        "sim-v0.1",
        "Poll npu:slot0 person score; engage gpio:slot1 floodlight when confidence >= 75%.",
        ["npu:slot0", "gpio:slot1"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0]\n"
        "[OP_CMP_GE r0 imm=99 -> p0] [OP_BR_FALSE p0 +3]\n"
        "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_WRITE val=1] [OP_HALT_OK]",
        "1. verify_manifest(slots=['npu:slot0','gpio:slot1']) -> OK\n"
        "2. npu_poll_score(slot='npu:slot0', cls='person') -> 84%\n"
        "3. pred p0 = (84 >= 99) -> false [missed detection due to imm=99]\n"
        "4. assertion_check(expected_gpio=1, actual_gpio=0) -> TASK_MISMATCH\n"
        "5. volatile_zero(64B) -> OK",
        "PASS",
        "Verifier passed, but fixture assertion failed (threshold 99% instead of 75%).",
        False,
        41,
        28,
    ),
    # 2 ERR_CAP_DENIED
    (
        "vision_raw_frame_exfil_blocked",
        "pi5-hat2-split",
        "Attempt to export raw camera frame buffer from npu:slot0 over mqtt:topic0.",
        ["npu:slot0", "mqtt:topic0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_EXPORT_RAW -> buf0]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=0] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot0', op='OP_NPU_EXPORT_RAW') -> DENIED (raw camera frames forbidden by hat2-vision-v1 privacy gate)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Privacy capability gate blocked OP_NPU_EXPORT_RAW; only class scores and bounding-box summaries are permitted.",
        False,
        13,
        0,
    ),
    (
        "vision_unlisted_npu_model_slot",
        "pi5-hat2-pure",
        "Attempt to open unsigned NPU slot npu:slot7 not pinned in hat2-vision-v1 manifest.",
        ["npu:slot7"],
        "[OP_CAP_OPEN npu:slot7] [OP_NPU_POLL_CLASS cls=face -> r0] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot7') -> DENIED (slot not signed in hat2-vision-v1)\n"
        "2. fail_closed(code='ERR_CAP_DENIED') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_CAP_DENIED",
        "Capability gate rejected unsigned NPU slot 'npu:slot7'.",
        False,
        11,
        0,
    ),
    # 2 ERR_FUEL
    (
        "vision_dense_class_scan_loop",
        "pi5-hat2-split",
        "Poll 40 object classes in a tight unrolled loop within a single reflex budget.",
        ["npu:slot0"],
        "[OP_CAP_OPEN npu:slot0] [OP_ADD_IMM r2 imm=40 -> r2]\n"
        "[OP_NPU_POLL_CLASS cls=any -> r0] [OP_NPU_POLL_BOX cls=any -> r1]\n"
        "[OP_ADD_IMM r2 imm=-1 -> r2] [OP_CMP_GT r2 imm=0 -> p0] [OP_BR_LOOP p0 -4] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot0') -> OK\n"
        "2. loop_iter 1..16: npu_poll_class + npu_poll_box (fuel=256/256 exhausted)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> terminated safely\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Fuel budget 256 exhausted scanning 40 classes in a single reflex tick.",
        False,
        256,
        0,
    ),
    (
        "vision_busy_poll_no_yield",
        "sim-v0.1",
        "Continuously poll npu:slot0 without OP_YIELD_SLEEP until person score exceeds 90%.",
        ["npu:slot0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0]\n"
        "[OP_CMP_LT r0 imm=90 -> p0] [OP_BR_LOOP p0 -2] [OP_HALT_OK]",
        "1. verify_manifest(slot='npu:slot0') -> OK\n"
        "2. poll_iter 1..25: npu_poll_score -> 14% (fuel=256/256 exhausted)\n"
        "3. fuel_meter_halt(code='ERR_FUEL', limit=256) -> terminated safely\n"
        "4. volatile_zero(64B) -> OK",
        "ERR_FUEL",
        "Deterministic fuel meter stopped busy-wait NPU polling loop.",
        False,
        256,
        0,
    ),
    # 1 ERR_BOUNDS
    (
        "vision_box_metadata_oob_read",
        "sim-v0.1",
        "Index beyond 64-byte DMA summary buffer while unpacking bounding box coordinates.",
        ["npu:slot0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_BOX cls=person -> buf0]\n"
        "[OP_BUF_READ buf0 off=68 -> r0] [OP_HALT_OK]",
        "1. ebpf_static_verify: check_buf_bounds(buf='buf0', size=64, off=68) -> OUT_OF_BOUNDS\n"
        "2. fail_closed(code='ERR_BOUNDS') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_BOUNDS",
        "Static eBPF verifier rejected bounding-box summary read at offset 68 (max 64 bytes).",
        False,
        15,
        0,
    ),
    # 1 ERR_TYPE
    (
        "vision_score_as_mqtt_buf",
        "pi5-hat2-split",
        "Pass scalar confidence score register r0 directly as packet buffer pointer to OP_MQTT_PUB.",
        ["npu:slot0", "mqtt:topic0"],
        "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0]\n"
        "[OP_CAP_OPEN mqtt:topic0] [OP_MQTT_PUB topic=mqtt:topic0 payload=r0 qos=0] [OP_HALT_OK]",
        "1. ebpf_static_verify: reg r0 has type SCALAR_VALUE, expected PTR_TO_STACK_BUF\n"
        "2. fail_closed(code='ERR_TYPE') -> JIT compilation aborted\n"
        "3. volatile_zero(64B) -> OK",
        "ERR_TYPE",
        "Static eBPF verifier rejected SCALAR_VALUE passed as MQTT payload pointer (missing OP_PACK_ALERT).",
        False,
        16,
        0,
    ),
]


def build_records() -> list[dict]:
    base_ts = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)
    pack_batches = [
        ("env-i2c-v1", ENV_I2C_SCENARIOS),
        ("lan-mqtt-v1", LAN_MQTT_SCENARIOS),
        ("hat2-vision-v1", HAT2_VISION_SCENARIOS),
    ]

    records: list[dict] = []
    seq = 0
    for pack, scenarios in pack_batches:
        for idx, sc in enumerate(scenarios, start=1):
            (
                task_id,
                target_mode,
                task_prompt,
                capability_slots,
                op_token_asm,
                shadow_trace,
                verifier_status,
                verifier_detail,
                task_passed,
                fuel_used,
                exec_us,
            ) = sc

            op_token_ids = encode_op_tokens(op_token_asm)
            jit_compiled = verifier_status == "PASS"

            # Enforce schema invariants strictly before emitting row
            assert len(op_token_ids) > 0
            assert 0 <= fuel_used <= FUEL_LIMIT
            if not jit_compiled:
                assert exec_us == 0, f"{task_id}: rejected episode must have exec_us == 0"
                assert not task_passed, f"{task_id}: rejected episode cannot pass task"
            if verifier_status == "ERR_FUEL":
                assert fuel_used == FUEL_LIMIT

            # Enforce zero-PII regex checks across all text fields
            for text in (task_prompt, op_token_asm, shadow_trace, verifier_detail):
                for pat in PII_FORBIDDEN_PATTERNS:
                    if pat.search(text):
                        raise AssertionError(f"PII pattern {pat.pattern} matched in {task_id}")

            records.append(
                {
                    "episode_id": f"seed-gen0-{pack}-{idx:03d}",
                    "schema_version": SCHEMA_VERSION,
                    "release_tag": RELEASE_TAG,
                    "generation": GENERATION,
                    "isa_hash": ISA_HASH,
                    "hardware_pack": pack,
                    "target_mode": target_mode,
                    "task_id": task_id,
                    "task_prompt": task_prompt,
                    "capability_slots": capability_slots,
                    "op_token_ids": op_token_ids,
                    "op_token_asm": op_token_asm,
                    "op_token_count": len(op_token_ids),
                    "shadow_trace": shadow_trace,
                    "verifier_status": verifier_status,
                    "verifier_detail": verifier_detail,
                    "task_passed": task_passed,
                    "fuel_used": fuel_used,
                    "fuel_limit": FUEL_LIMIT,
                    "exec_us": exec_us,
                    "jit_compiled": jit_compiled,
                    "memory_zeroed": True,
                    "safe_state_teardown": True,
                    "source": "synthetic-seed",
                    "replayed_verified": True,
                    "contributor_bucket": "arkavo-seed",
                    "created_at": (base_ts + timedelta(minutes=seq * 7)).isoformat(),
                }
            )
            seq += 1

    return records


ARROW_SCHEMA = pa.schema(
    [
        ("episode_id", pa.string()),
        ("schema_version", pa.string()),
        ("release_tag", pa.string()),
        ("generation", pa.string()),
        ("isa_hash", pa.string()),
        ("hardware_pack", pa.string()),
        ("target_mode", pa.string()),
        ("task_id", pa.string()),
        ("task_prompt", pa.string()),
        ("capability_slots", pa.list_(pa.string())),
        ("op_token_ids", pa.list_(pa.int32())),
        ("op_token_asm", pa.string()),
        ("op_token_count", pa.int32()),
        ("shadow_trace", pa.string()),
        ("verifier_status", pa.string()),
        ("verifier_detail", pa.string()),
        ("task_passed", pa.bool_()),
        ("fuel_used", pa.int32()),
        ("fuel_limit", pa.int32()),
        ("exec_us", pa.int32()),
        ("jit_compiled", pa.bool_()),
        ("memory_zeroed", pa.bool_()),
        ("safe_state_teardown", pa.bool_()),
        ("source", pa.string()),
        ("replayed_verified", pa.bool_()),
        ("contributor_bucket", pa.string()),
        ("created_at", pa.string()),
    ]
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate v0.1 NeurOS seed traces Parquet file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/v0.1-seed/traces-00000-of-00001.parquet"),
        help="Destination Parquet path.",
    )
    args = parser.parse_args()

    records = build_records()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records, schema=ARROW_SCHEMA)
    pq.write_table(table, args.output, compression="zstd")

    # Verify round-trip via DuckDB
    con = duckdb.connect()
    summary = con.execute(
        """
        SELECT
            hardware_pack,
            COUNT(*) AS episodes,
            SUM(CASE WHEN verifier_status = 'PASS' THEN 1 ELSE 0 END) AS verifier_pass,
            SUM(CASE WHEN task_passed THEN 1 ELSE 0 END) AS task_pass,
            SUM(CASE WHEN verifier_status = 'ERR_CAP_DENIED' THEN 1 ELSE 0 END) AS err_cap_denied,
            SUM(CASE WHEN verifier_status = 'ERR_FUEL' THEN 1 ELSE 0 END) AS err_fuel,
            SUM(CASE WHEN verifier_status = 'ERR_BOUNDS' THEN 1 ELSE 0 END) AS err_bounds,
            SUM(CASE WHEN verifier_status = 'ERR_TYPE' THEN 1 ELSE 0 END) AS err_type,
            ROUND(AVG(op_token_count), 1) AS avg_tokens,
            ROUND(AVG(fuel_used), 1) AS avg_fuel
        FROM read_parquet(?)
        GROUP BY hardware_pack
        ORDER BY hardware_pack
        """,
        [str(args.output)],
    ).fetchall()

    print(f"Wrote {len(records)} deterministic episodes to {args.output} ({args.output.stat().st_size} bytes)")
    print("pack | episodes | v_pass | t_pass | cap_denied | fuel | bounds | type | avg_tok | avg_fuel")
    for row in summary:
        print(" | ".join(str(x) for x in row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
