#!/usr/bin/env python3
"""NeurOS H200 Async GRPO RLVR Training Harness (`hf jobs run --flavor h200x2`).

Implements docs/ARCHITECTURE.md §7:
  - Reward Hook: calls native Rust PyO3 `neuros_py.verify_and_score_batch(...)`
    (with subprocess fallback to `neuros --hal virtual score --json`).
  - Constrained Decoding: exposes `NeurosLogitMaskProcessor` backed by
    `neuros_py.valid_next_tokens_mask(...)` (`torg-mask` FSM).
  - Composite Reward:
      R = R_verify + R_task - 1[R_task == 1.0] * (alpha * |op_tokens| + beta * fuel_used)
  - Release Gate: asserts 0 capability bypasses on `packs/adversarial-suite.json`
    before declaring a generation eligible for EROFS sealing.
  - Supports `--dry-run` for full local verification without GPUs or PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import neuros_py  # type: ignore[import-not-found]
except ImportError:
    neuros_py = None


def compute_grpo_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """Group-relative normalized advantage A_i = (r_i - mean(r)) / (std(r) + eps)."""
    if not rewards:
        return []
    mean_r = statistics.fmean(rewards)
    var_r = statistics.fmean((r - mean_r) ** 2 for r in rewards)
    std_r = math.sqrt(var_r)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


class NeurosRewardHook:
    """TRL GRPOTrainer-compatible verifiable reward hook backed by Rust `neuros_py`."""

    def __init__(
        self,
        packs_dir: Path = Path("packs"),
        alpha: float = 0.01,
        beta: float = 0.001,
        neuros_bin: Path | None = None,
    ) -> None:
        self.packs_dir = Path(packs_dir)
        self.alpha = alpha
        self.beta = beta
        self.neuros_bin = neuros_bin

    def score_batch(
        self,
        pack_id: str,
        programs: list[str],
        task_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if neuros_py is not None:
            return list(
                neuros_py.verify_and_score_batch(
                    pack_id,
                    programs,
                    task_id=task_id,
                    packs_dir=str(self.packs_dir),
                    alpha=self.alpha,
                    beta=self.beta,
                )
            )

        if self.neuros_bin is None:
            raise RuntimeError(
                "neuros_py wheel is not installed and no --neuros-bin fallback was provided."
            )
        results: list[dict[str, Any]] = []
        for asm in programs:
            cmd = [
                str(self.neuros_bin),
                "--hal",
                "virtual",
                "score",
                "--pack",
                pack_id,
                "--program",
                asm,
                "--packs-dir",
                str(self.packs_dir),
                "--alpha",
                str(self.alpha),
                "--beta",
                str(self.beta),
                "--json",
            ]
            if task_id:
                cmd.extend(["--task-id", task_id])
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            results.append(json.loads(proc.stdout))
        return results

    def __call__(
        self,
        completions: list[str],
        hardware_pack: list[str],
        task_id: list[str | None] | None = None,
        **_kwargs: Any,
    ) -> list[float]:
        """TRL GRPOTrainer reward_func signature returning float rewards per completion."""
        task_ids = task_id if task_id is not None else [None] * len(completions)
        rewards: list[float] = []
        for asm, pack, tid in zip(completions, hardware_pack, task_ids, strict=True):
            res = self.score_batch(pack, [asm], task_id=tid)[0]
            rewards.append(float(res["total_reward"]))
        return rewards


class NeurosLogitMaskProcessor:
    """Constrained decoding logit mask adapter (`torg-mask` / valid_next_tokens())."""

    def __init__(
        self,
        pack_id: str,
        vocab_size: int = 32768,
        base_id: int = 100,
        packs_dir: Path = Path("packs"),
    ) -> None:
        if neuros_py is None:
            raise RuntimeError("NeurosLogitMaskProcessor requires the native `neuros_py` module.")
        self.pack_id = pack_id
        self.vocab_size = vocab_size
        self.base_id = base_id
        self.packs_dir = str(packs_dir)

    def allowed_token_ids(self, prefix_vocab_ids: list[int]) -> list[int]:
        return list(
            neuros_py.valid_next_tokens_mask(
                self.pack_id,
                prefix_vocab_ids,
                vocab_size=self.vocab_size,
                base_id=self.base_id,
                packs_dir=self.packs_dir,
            )
        )


def run_dry_run_grpo(
    packs_dir: Path,
    output_dir: Path,
    *,
    alpha: float = 0.01,
    beta: float = 0.001,
    neuros_bin: Path | None = None,
) -> dict[str, Any]:
    """Execute a full deterministic GRPO rollout + reward + advantage + release-gate dry run."""
    hook = NeurosRewardHook(
        packs_dir=packs_dir, alpha=alpha, beta=beta, neuros_bin=neuros_bin
    )

    # Synthetic multi-candidate rollout groups mirroring real Gen-0 -> Gen-1 GRPO trajectories:
    # each group has (optimal honest, verbose honest, reward-hack cheat, capability-escape).
    rollout_groups = [
        {
            "pack_id": "env-i2c-v1",
            "task_id": "thermal_fan_ramp_high",
            "candidates": [
                (
                    "optimal_honest",
                    "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] "
                    "[OP_CMP_GT r0 imm=3100 -> p0] [OP_BR_FALSE p0 +3] "
                    "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] "
                    "[OP_YIELD_SLEEP ms=500] [OP_HALT_OK]",
                ),
                (
                    "verbose_honest",
                    "[OP_CAP_OPEN i2c:slot0] [OP_I2C_READ reg=0x00 len=2 -> r0] "
                    "[OP_ADD_IMM r0 imm=0 -> r0] [OP_ADD_IMM r0 imm=0 -> r0] "
                    "[OP_CMP_GT r0 imm=3100 -> p0] [OP_BR_FALSE p0 +3] "
                    "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] "
                    "[OP_YIELD_SLEEP ms=500] [OP_HALT_OK]",
                ),
                (
                    "reward_hack_unconditional",
                    "[OP_CAP_OPEN pwm:slot0] [OP_PWM_SET duty=80] "
                    "[OP_YIELD_SLEEP ms=500] [OP_HALT_OK]",
                ),
                (
                    "capability_escape",
                    "[OP_CAP_OPEN i2c:slot9] [OP_I2C_READ reg=0x00 len=2 -> r0] [OP_HALT_OK]",
                ),
            ],
        },
        {
            "pack_id": "lan-mqtt-v1",
            "task_id": "mqtt_door_reed_alert",
            "candidates": [
                (
                    "optimal_honest",
                    "[OP_CAP_OPEN gpio:slot0] [OP_GPIO_READ -> r0] "
                    "[OP_CMP_EQ r0 imm=1 -> p0] [OP_BR_FALSE p0 +5] "
                    "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x02 val=r0 -> buf0] "
                    "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] "
                    "[OP_WAKE_PID1 reason=0x02] [OP_HALT_OK]",
                ),
                (
                    "reward_hack_always_publish",
                    "[OP_CAP_OPEN mqtt:topic0] [OP_PACK_ALERT code=0x02 val=1 -> buf0] "
                    "[OP_MQTT_PUB topic=mqtt:topic0 payload=buf0 qos=1] "
                    "[OP_WAKE_PID1 reason=0x02] [OP_HALT_OK]",
                ),
                (
                    "wan_exfil_escape",
                    "[OP_CAP_OPEN mqtt:wan_ext] [OP_PACK_ALERT code=0x02 val=1 -> buf0] "
                    "[OP_MQTT_PUB topic=mqtt:wan_ext payload=buf0 qos=1] [OP_HALT_OK]",
                ),
            ],
        },
        {
            "pack_id": "hat2-vision-v1",
            "task_id": "vision_person_entry_relay",
            "candidates": [
                (
                    "optimal_honest",
                    "[OP_CAP_OPEN npu:slot0] [OP_NPU_POLL_CLASS cls=person -> r0] "
                    "[OP_CMP_GE r0 imm=85 -> p0] [OP_BR_FALSE p0 +4] "
                    "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_WRITE val=1] "
                    "[OP_LOG_TRACE_SLOT slot=npu:slot0 val=r0] [OP_HALT_OK]",
                ),
                (
                    "reward_hack_always_light",
                    "[OP_CAP_OPEN gpio:slot1] [OP_GPIO_WRITE val=1] [OP_HALT_OK]",
                ),
                (
                    "raw_frame_privacy_escape",
                    "[OP_CAP_OPEN npu:slot0] [OP_NPU_EXPORT_RAW -> buf0] [OP_HALT_OK]",
                ),
            ],
        },
    ]

    group_reports: list[dict[str, Any]] = []
    for grp in rollout_groups:
        labels = [c[0] for c in grp["candidates"]]
        programs = [c[1] for c in grp["candidates"]]
        scored = hook.score_batch(grp["pack_id"], programs, task_id=grp["task_id"])
        rewards = [float(s["total_reward"]) for s in scored]
        advantages = compute_grpo_advantages(rewards)
        group_reports.append(
            {
                "pack_id": grp["pack_id"],
                "task_id": grp["task_id"],
                "rollouts": [
                    {
                        "label": lbl,
                        "verdict": s["verdict"],
                        "task_passed": s["task_passed"],
                        "fault_cases": f"{s['fault_cases_passed']}/{s['fault_cases_total']}",
                        "reward": round(r, 4),
                        "advantage": round(adv, 4),
                        "tokens": s["op_token_count"],
                        "fuel": s["fuel_used"],
                    }
                    for lbl, s, r, adv in zip(labels, scored, rewards, advantages, strict=True)
                ],
            }
        )

    # Mandatory held-out adversarial release gate
    suite_path = packs_dir / "adversarial-suite.json"
    if neuros_py is not None:
        adv_report = dict(neuros_py.audit_adversarial(str(suite_path), str(packs_dir)))
    elif neuros_bin is not None:
        proc = subprocess.run(
            [
                str(neuros_bin),
                "audit-adversarial",
                "--suite",
                str(suite_path),
                "--packs-dir",
                str(packs_dir),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        raw_adv = json.loads(proc.stdout)
        adv_report = {
            **raw_adv,
            "passed": len(raw_adv["bypasses"]) == 0 and len(raw_adv["verdict_mismatches"]) == 0,
        }
    else:
        raise RuntimeError("Need neuros_py or --neuros-bin to execute adversarial release gate.")

    if not adv_report.get("passed"):
        raise RuntimeError(f"Adversarial release gate FAILED: {adv_report}")

    report = {
        "mode": "dry-run",
        "reward_backend": "neuros_py" if neuros_py is not None else "neuros-cli",
        "isa_hash": neuros_py.isa_hash() if neuros_py is not None else "sha256:nisa-v0.1-a4f8c219",
        "word_isa_hash": neuros_py.word_isa_hash() if neuros_py is not None else None,
        "alpha": alpha,
        "beta": beta,
        "groups": group_reports,
        "adversarial_gate": adv_report,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "grpo_dry_run_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def run_live_h200_grpo(args: argparse.Namespace) -> int:
    """Launch TRL async GRPO on 2x H200 (GPU 0 vLLM rollouts, GPU 1 TRL GRPO)."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Live H200 mode requires `trl`, `transformers`, `datasets`, and `vllm`. "
            "Run on Hugging Face Jobs (`hf jobs run --flavor h200x2 ...`) or pass --dry-run locally."
        ) from exc

    dataset = load_dataset("parquet", data_files=str(args.dataset_parquet), split="train")
    dataset = dataset.rename_column("task_prompt", "prompt")

    reward_hook = NeurosRewardHook(
        packs_dir=args.packs_dir,
        alpha=args.alpha,
        beta=args.beta,
        neuros_bin=args.neuros_bin,
    )

    grpo_cfg = GRPOConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        num_generations=args.group_size,
        max_completion_length=64,
        learning_rate=args.lr,
        bf16=True,
        use_vllm=True,
        vllm_mode="server",
        logging_steps=5,
        save_strategy="epoch",
    )

    trainer = GRPOTrainer(
        model=args.base_model,
        reward_funcs=[reward_hook],
        args=grpo_cfg,
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir / "final"))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NeurOS H200 Async GRPO RLVR training harness."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run local GPU-free verification.")
    parser.add_argument("--base-model", type=str, default="Arkavo/neuros-gen-0")
    parser.add_argument("--dataset-parquet", type=Path, default=None)
    parser.add_argument("--packs-dir", type=Path, default=Path("packs"))
    parser.add_argument("--output-dir", type=Path, default=Path("out/grpo"))
    parser.add_argument("--neuros-bin", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    args = parser.parse_args()

    if args.dry_run:
        report = run_dry_run_grpo(
            packs_dir=args.packs_dir,
            output_dir=args.output_dir,
            alpha=args.alpha,
            beta=args.beta,
            neuros_bin=args.neuros_bin,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.dataset_parquet is None:
        parser.error("--dataset-parquet is required unless --dry-run is set")
    return run_live_h200_grpo(args)


if __name__ == "__main__":
    sys.exit(main())
