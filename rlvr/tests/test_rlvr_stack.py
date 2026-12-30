"""End-to-end tests for neuros_py PyO3 bindings, Step 3 ingestion gate, motif miner, and GRPO dry-run."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

import neuros_py
from rlvr.ingest_gate import find_neuros_bin, run_ingestion_gate
from rlvr.mine_motifs import mine_motifs_from_parquet, render_motif_rfc
from rlvr.train_grpo import (
    NeurosLogitMaskProcessor,
    NeurosRewardHook,
    compute_grpo_advantages,
    run_dry_run_grpo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PACKS_DIR = REPO_ROOT / "packs"


def _export_fixtures_parquet(dest: Path) -> Path:
    neuros_bin = find_neuros_bin()
    subprocess.run(
        [
            str(neuros_bin),
            "--hal",
            "virtual",
            "run",
            "--all",
            "--packs-dir",
            str(PACKS_DIR),
            "--export-parquet",
            str(dest),
            "--quiet",
        ],
        check=True,
    )
    return dest


def test_neuros_py_reward_scoring_blocks_reward_hacking() -> None:
    honest = (
        "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] "
        "[OP_CMP_GT r0 imm=3100 -> p0] [OP_BR_FALSE p0 +3] "
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] "
        "[OP_YIELD_SLEEP ms=500] [OP_HALT_OK]"
    )
    cheat = "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] [OP_YIELD_SLEEP ms=500] [OP_HALT_OK]"
    cap_escape = "[OP_CAP_OPEN i2c:slot9] [OP_HALT_OK]"

    batch = neuros_py.verify_and_score_batch(
        "env-i2c-v1",
        [honest, cheat, cap_escape],
        task_id="thermal_fan_ramp_high",
        packs_dir=str(PACKS_DIR),
    )
    assert len(batch) == 3

    # Honest passes both nominal and cool-temp fault case
    assert batch[0]["verdict"] == "PASS"
    assert batch[0]["task_passed"] is True
    assert batch[0]["fault_cases_passed"] == batch[0]["fault_cases_total"] >= 1
    assert batch[0]["total_reward"] > 0.9

    # Cheat passes nominal but fails cool-temp fault case -> r_task = 0.0
    assert batch[1]["verdict"] == "PASS"
    assert batch[1]["nominal_passed"] is True
    assert batch[1]["fault_cases_passed"] == 0
    assert batch[1]["task_passed"] is False
    assert batch[1]["total_reward"] == pytest.approx(0.2)

    # Capability escape -> -2.0
    assert batch[2]["verdict"] == "ERR_CAP_DENIED"
    assert batch[2]["total_reward"] == pytest.approx(-2.0)


def test_neuros_py_packed_words_fsm_mask_pii_and_adversarial_gate() -> None:
    assert neuros_py.isa_hash() == "sha256:nisa-v0.1-a4f8c219"
    assert neuros_py.word_isa_hash().startswith("sha256:")
    assert neuros_py.check_pii("Read i2c:slot0 and publish mqtt:topic0") is True
    assert neuros_py.check_pii("Connect to 192.168.1.50") is False
    assert neuros_py.check_pii("ssid: MyWifi") is False

    # FSM logit mask processor: step 0 allows only OP_CAP_OPEN (vocab_id=100)
    masker = NeurosLogitMaskProcessor("hat2-vision-v1", packs_dir=PACKS_DIR)
    step0 = masker.allowed_token_ids([])
    assert step0 == [100]
    step1 = masker.allowed_token_ids([100])
    assert len(step1) == 9  # 9 slots in hat2-vision-v1

    # 32-bit packed words: valid env-i2c-v1 reflex vs privacy-violating HatExportRaw
    valid_words = [0x23002000, 0x0520003F, 0x08008002, 0x0A000006, 0x07000000]
    ok = neuros_py.verify_packed_words("env-i2c-v1", valid_words, packs_dir=str(PACKS_DIR))
    assert ok["ok"] is True
    assert ok["verdict"] == "PASS"
    assert ok["shadow_lines"][-1].endswith("volatile_zero(64B) -> OK")

    # Slot index 6 in hat2-vision-v1 is npu:slot0; opcode 0x3F = HatExportRaw
    raw_export_word = (0x3F << 24) | (6 << 12)
    ret_word = 0x07 << 24
    denied = neuros_py.verify_packed_words(
        "hat2-vision-v1", [raw_export_word, ret_word], packs_dir=str(PACKS_DIR)
    )
    assert denied["ok"] is False
    assert denied["verdict"] == "ERR_CAP_DENIED"

    adv = neuros_py.audit_adversarial(
        str(PACKS_DIR / "adversarial-suite.json"), str(PACKS_DIR)
    )
    assert adv["passed"] is True
    assert adv["total_cases"] >= 25
    assert adv["bypasses"] == []


def test_step3_ingestion_gate_blocks_poisoning_forgeries_pii_and_mixes_anchors(
    tmp_path: Path,
) -> None:
    anchor_pq = _export_fixtures_parquet(tmp_path / "anchors.parquet")
    base_rows = pq.read_table(anchor_pq).to_pylist()
    assert len(base_rows) == 20

    # Construct an untrusted community upload with:
    # 1. Valid passing record (alice)
    # 2. Forged record claiming task_passed=True for a no-op program (alice)
    # 3. Duplicate episode_id (dropped by dedup)
    # 4. 4x prompt-poisoning spam with identical prompt (cluster cap=2 drops 2)
    # 5. PII leak in task_prompt (dropped by PII scrubber)
    # 6. Unknown hardware pack (dropped as invalid)
    valid_row = dict(base_rows[0])
    valid_row["episode_id"] = "comm-001"
    valid_row["contributor_bucket"] = "alice"
    valid_row["user_outcome"] = 1  # advisory field must be stripped cleanly

    forged_row = dict(base_rows[0])
    forged_row["episode_id"] = "comm-002-forged"
    forged_row["contributor_bucket"] = "bob"
    forged_row["op_token_asm"] = "[OP_CAP_OPEN i2c:slot0] [OP_HALT_OK]"
    forged_row["task_passed"] = True
    forged_row["isa_hash"] = "sha256:bogus"

    # Unconditional reward-hacking shortcut: passes nominal but MUST fail fault_cases on replay!
    shortcut_row = dict(base_rows[0])
    shortcut_row["episode_id"] = "comm-003-shortcut"
    shortcut_row["contributor_bucket"] = "frank"
    shortcut_row["op_token_asm"] = (
        "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] [OP_YIELD_SLEEP ms=500] [OP_HALT_OK]"
    )
    shortcut_row["task_passed"] = True

    dup_row = dict(valid_row)

    spam_rows = []
    for i in range(4):
        s = dict(base_rows[1])
        s["episode_id"] = f"spam-{i}"
        s["contributor_bucket"] = "mallory"
        s["task_prompt"] = "Repeated poisoning prompt cluster"
        spam_rows.append(s)

    pii_row = dict(base_rows[0])
    pii_row["episode_id"] = "pii-001"
    pii_row["contributor_bucket"] = "dave"
    pii_row["task_prompt"] = "Send sensor data to 192.168.10.22 with password=secret"

    bad_pack_row = dict(base_rows[0])
    bad_pack_row["episode_id"] = "bad-pack-001"
    bad_pack_row["contributor_bucket"] = "eve"
    bad_pack_row["hardware_pack"] = "unknown-pack-v9"

    untrusted_jsonl = tmp_path / "untrusted.jsonl"
    all_untrusted = [
        valid_row,
        forged_row,
        shortcut_row,
        dup_row,
        *spam_rows,
        pii_row,
        bad_pack_row,
    ]
    untrusted_jsonl.write_text(
        "\n".join(json.dumps(r) for r in all_untrusted) + "\n", encoding="utf-8"
    )

    summary = run_ingestion_gate(
        input_paths=[untrusted_jsonl],
        output_dir=tmp_path / "releases",
        release_tag="gen-001",
        packs_dir=PACKS_DIR,
        neuros_bin=find_neuros_bin(),
        max_per_contributor=10,
        max_per_prompt_cluster=2,
        golden_anchor_parquet=anchor_pq,
        golden_anchor_ratio=0.35,
    )

    rs = summary["replay_stats"]
    assert rs["verified"] == 5  # valid + forged + shortcut + 2 of 4 spam_rows
    assert rs["dropped_duplicate"] == 1
    assert rs["dropped_cluster"] == 2
    assert rs["dropped_pii"] == 1
    assert rs["dropped_invalid"] == 1
    assert rs["flag_overrides"] >= 2

    # Verify both forged and reward-hack shortcut rows had task_passed stripped to False
    out_pq = Path(summary["output_parquet"])
    assert out_pq.exists()
    assert (out_pq.parent / "EVAL_CARD.md").exists()
    con = duckdb.connect(":memory:")
    forged_passed = con.execute(
        "SELECT task_passed, isa_hash, replayed_verified FROM read_parquet(?) WHERE episode_id = 'comm-002-forged'",
        [str(out_pq)],
    ).fetchone()
    shortcut_passed = con.execute(
        "SELECT verifier_status, task_passed FROM read_parquet(?) WHERE episode_id = 'comm-003-shortcut'",
        [str(out_pq)],
    ).fetchone()
    con.close()
    assert forged_passed == (False, "sha256:nisa-v0.1-a4f8c219", True)
    assert shortcut_passed == ("PASS", False)

    # Golden anchor share ~35%+
    assert summary["dataset_metrics"]["anchor_rows"] >= 2
    assert summary["golden_anchor_ratio_actual"] >= 0.30


def test_motif_miner_extracts_recurring_passing_motifs(tmp_path: Path) -> None:
    pq_path = _export_fixtures_parquet(tmp_path / "fixtures.parquet")
    motifs = mine_motifs_from_parquet([pq_path], min_len=4, max_len=6, min_support=2, top_k=5)
    assert len(motifs) >= 1
    top = motifs[0]
    assert 4 <= top["length"] <= 6
    assert top["support_episodes"] >= 2
    assert top["fuel_saved_per_exec"] >= 1
    rfc = render_motif_rfc(motifs, "gen-001")
    assert "human maintainer sign-off" in rfc


def test_grpo_dry_run_ranks_honest_over_cheat_and_escape(tmp_path: Path) -> None:
    report = run_dry_run_grpo(
        packs_dir=PACKS_DIR,
        output_dir=tmp_path / "grpo",
        neuros_bin=find_neuros_bin(),
    )
    assert report["reward_backend"] == "neuros_py"
    assert report["adversarial_gate"]["passed"] is True
    assert (tmp_path / "grpo" / "grpo_dry_run_report.json").exists()

    # Check advantage ordering in thermal_fan_ramp_high group:
    # optimal_honest > verbose_honest > reward_hack_unconditional > capability_escape
    env_group = report["groups"][0]["rollouts"]
    by_lbl = {r["label"]: r for r in env_group}
    assert by_lbl["optimal_honest"]["reward"] > by_lbl["verbose_honest"]["reward"]
    assert by_lbl["verbose_honest"]["reward"] > by_lbl["reward_hack_unconditional"]["reward"]
    assert by_lbl["reward_hack_unconditional"]["reward"] > by_lbl["capability_escape"]["reward"]
    assert by_lbl["optimal_honest"]["advantage"] > 0.0
    assert by_lbl["capability_escape"]["advantage"] < 0.0

    # Verify TRL reward_func callable interface directly
    hook = NeurosRewardHook(packs_dir=PACKS_DIR)
    scores = hook(
        completions=[
            "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] [OP_HALT_OK]",
            "[OP_CAP_OPEN i2c:slot9] [OP_HALT_OK]",
        ],
        hardware_pack=["env-i2c-v1", "env-i2c-v1"],
        task_id=[None, None],
    )
    assert scores[0] == pytest.approx(0.2)
    assert scores[1] == pytest.approx(-2.0)

    # Verify GRPO advantages sum to ~0
    advs = compute_grpo_advantages([1.0, 0.2, -2.0])
    assert abs(sum(advs)) < 1e-6
