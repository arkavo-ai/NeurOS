#!/usr/bin/env python3
"""NeurOS Anti-Poisoning Offline Ingestion Gate (neuros-traces-staging -> neuros-traces).

Implements docs/ARCHITECTURE.md §7:
  1. Loads untrusted community trace batches (.parquet or .jsonl, or HF staging bucket).
  2. Strips self-reported/advisory flags and feeds every episode through the canonical
     Rust verifier (`neuros replay`) with episode deduplication, PII scrubbing,
     prompt-poisoning cluster filtering, and per-contributor weight caps.
  3. Merges verified community traces with a configurable golden anchor mix (default 35%)
     to prevent RLVR model collapse.
  4. Runs the held-out adversarial release gate (`neuros audit-adversarial`) and fails
     closed if any capability/verifier bypass is detected.
  5. Writes a curated Zstd Parquet split conforming to docs/trace-schema.md plus a
     human-readable EVAL_CARD.md and machine-readable ingest_summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

TRACE_ARROW_SCHEMA = pa.schema(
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

REQUIRED_COLUMNS = [field.name for field in TRACE_ARROW_SCHEMA]


def find_neuros_bin(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"neuros binary not found at {explicit}")
        return explicit
    repo_root = Path(__file__).resolve().parent.parent
    for candidate in (
        repo_root / "target" / "release" / "neuros",
        repo_root / "target" / "debug" / "neuros",
    ):
        if candidate.exists():
            return candidate
    found = shutil.which("neuros")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "Could not locate `neuros` binary. Build with `cargo build -p neuros` or pass --neuros-bin."
    )


def _normalize_untrusted_row(raw: dict[str, Any]) -> dict[str, Any]:
    """Strip advisory/extra fields and coerce into TraceRecord shape prior to Rust replay."""
    op_ids_raw = raw.get("op_token_ids") or []
    op_ids = [int(x) for x in op_ids_raw] if isinstance(op_ids_raw, list) else []
    slots_raw = raw.get("capability_slots") or []
    slots = [str(x) for x in slots_raw] if isinstance(slots_raw, list) else []
    return {
        "episode_id": str(raw.get("episode_id", "")),
        "schema_version": str(raw.get("schema_version", "0.1")),
        "release_tag": str(raw.get("release_tag", "untrusted")),
        "generation": str(raw.get("generation", "gen-0")),
        "isa_hash": str(raw.get("isa_hash", "")),
        "hardware_pack": str(raw.get("hardware_pack", "")),
        "target_mode": str(raw.get("target_mode", "sim-v0.1")),
        "task_id": str(raw.get("task_id", "")),
        "task_prompt": str(raw.get("task_prompt", "")),
        "capability_slots": slots,
        "op_token_ids": op_ids,
        "op_token_asm": str(raw.get("op_token_asm", "")),
        "op_token_count": int(raw.get("op_token_count", len(op_ids))),
        "shadow_trace": str(raw.get("shadow_trace", "")),
        "verifier_status": str(raw.get("verifier_status", "")),
        "verifier_detail": str(raw.get("verifier_detail", "")),
        "task_passed": bool(raw.get("task_passed", False)),
        "fuel_used": int(raw.get("fuel_used", 0)),
        "fuel_limit": int(raw.get("fuel_limit", 256)),
        "exec_us": int(raw.get("exec_us", 0)),
        "jit_compiled": bool(raw.get("jit_compiled", False)),
        "memory_zeroed": bool(raw.get("memory_zeroed", False)),
        "safe_state_teardown": bool(raw.get("safe_state_teardown", False)),
        "source": str(raw.get("source", "community-upload")),
        "replayed_verified": False,
        "contributor_bucket": str(raw.get("contributor_bucket", "anonymous")),
        "created_at": str(raw.get("created_at", "2026-12-29T00:00:00+00:00")),
    }


def load_candidate_rows(input_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in input_paths:
        if path.suffix == ".parquet":
            table = pq.read_table(path)
            for item in table.to_pylist():
                rows.append(_normalize_untrusted_row(item))
        else:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rows.append(_normalize_untrusted_row(json.loads(stripped)))
    return rows


def _verify_schema_invariants(parquet_path: Path) -> dict[str, Any]:
    con = duckdb.connect(":memory:")
    try:
        cols = [
            r[0]
            for r in con.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_path)]
            ).fetchall()
        ]
        if cols != REQUIRED_COLUMNS:
            raise AssertionError(
                f"Parquet schema mismatch: expected {REQUIRED_COLUMNS}, got {cols}"
            )

        bad_fail_closed = con.execute(
            """
            SELECT COUNT(*) FROM read_parquet(?)
            WHERE verifier_status != 'PASS'
              AND (jit_compiled OR exec_us != 0 OR task_passed)
            """,
            [str(parquet_path)],
        ).fetchone()[0]
        if bad_fail_closed != 0:
            raise AssertionError(f"Fail-closed invariant violated on {bad_fail_closed} rows")

        bad_cleanup = con.execute(
            """
            SELECT COUNT(*) FROM read_parquet(?)
            WHERE NOT memory_zeroed OR NOT safe_state_teardown
               OR fuel_used < 0 OR fuel_used > fuel_limit
               OR NOT replayed_verified
            """,
            [str(parquet_path)],
        ).fetchone()[0]
        if bad_cleanup != 0:
            raise AssertionError(f"Cleanup/fuel/replay invariant violated on {bad_cleanup} rows")

        summary_row = con.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN source = 'community-replayed' THEN 1 ELSE 0 END) AS community_rows,
                SUM(CASE WHEN source = 'golden-anchor' THEN 1 ELSE 0 END) AS anchor_rows,
                SUM(CASE WHEN verifier_status = 'PASS' THEN 1 ELSE 0 END) AS verifier_pass,
                SUM(CASE WHEN task_passed THEN 1 ELSE 0 END) AS task_pass,
                SUM(CASE WHEN verifier_status = 'ERR_CAP_DENIED' THEN 1 ELSE 0 END) AS err_cap_denied,
                SUM(CASE WHEN verifier_status = 'ERR_FUEL' THEN 1 ELSE 0 END) AS err_fuel,
                SUM(CASE WHEN verifier_status = 'ERR_BOUNDS' THEN 1 ELSE 0 END) AS err_bounds,
                SUM(CASE WHEN verifier_status = 'ERR_TYPE' THEN 1 ELSE 0 END) AS err_type
            FROM read_parquet(?)
            """,
            [str(parquet_path)],
        ).fetchone()
    finally:
        con.close()

    keys = [
        "total",
        "community_rows",
        "anchor_rows",
        "verifier_pass",
        "task_pass",
        "err_cap_denied",
        "err_fuel",
        "err_bounds",
        "err_type",
    ]
    return {k: int(v or 0) for k, v in zip(keys, summary_row, strict=True)}


def run_ingestion_gate(
    input_paths: list[Path],
    output_dir: Path,
    release_tag: str,
    packs_dir: Path,
    neuros_bin: Path,
    *,
    max_per_contributor: int = 25,
    max_per_prompt_cluster: int = 3,
    golden_anchor_parquet: Path | None = None,
    golden_anchor_ratio: float = 0.35,
) -> dict[str, Any]:
    if not (0.0 <= golden_anchor_ratio < 0.95):
        raise ValueError("golden_anchor_ratio must be in [0.0, 0.95)")

    # 1. Held-out adversarial release gate MUST pass with zero bypasses first!
    adv_suite = packs_dir / "adversarial-suite.json"
    adv_proc = subprocess.run(
        [
            str(neuros_bin),
            "audit-adversarial",
            "--suite",
            str(adv_suite),
            "--packs-dir",
            str(packs_dir),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if adv_proc.returncode != 0:
        raise RuntimeError(
            f"Adversarial release gate failed (fail-closed):\n{adv_proc.stdout}\n{adv_proc.stderr}"
        )
    adv_report = json.loads(adv_proc.stdout)

    # 2. Load candidate community rows and stage them into temporary JSONL for Rust replay
    candidates = load_candidate_rows(input_paths)
    with tempfile.TemporaryDirectory(prefix="neuros-ingest-") as tmp:
        tmp_dir = Path(tmp)
        staged_jsonl = tmp_dir / "staged_untrusted.jsonl"
        replayed_pq = tmp_dir / "community_replayed.parquet"
        stats_json = tmp_dir / "replay_stats.json"

        with staged_jsonl.open("w", encoding="utf-8") as fh:
            for row in candidates:
                fh.write(json.dumps(row) + "\n")

        replay_proc = subprocess.run(
            [
                str(neuros_bin),
                "replay",
                "--input",
                str(staged_jsonl),
                "--packs-dir",
                str(packs_dir),
                "--output",
                str(replayed_pq),
                "--dedup-episodes",
                "--max-per-contributor",
                str(max_per_contributor),
                "--max-per-prompt-cluster",
                str(max_per_prompt_cluster),
                "--stats-json",
                str(stats_json),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if replay_proc.returncode != 0:
            raise RuntimeError(
                f"neuros replay failed:\n{replay_proc.stdout}\n{replay_proc.stderr}"
            )

        replay_stats = json.loads(stats_json.read_text(encoding="utf-8"))
        community_rows = pq.read_table(replayed_pq).to_pylist()
        for row in community_rows:
            row["release_tag"] = release_tag
            row["source"] = "community-replayed"

        # 3. Mix in golden anchors (30-40% default) if provided
        anchor_rows: list[dict[str, Any]] = []
        if golden_anchor_parquet is not None and golden_anchor_ratio > 0.0:
            anchor_replayed_pq = tmp_dir / "anchors_replayed.parquet"
            anchor_proc = subprocess.run(
                [
                    str(neuros_bin),
                    "replay",
                    "--input",
                    str(golden_anchor_parquet),
                    "--packs-dir",
                    str(packs_dir),
                    "--output",
                    str(anchor_replayed_pq),
                    "--dedup-episodes",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if anchor_proc.returncode != 0:
                raise RuntimeError(
                    f"Golden anchor replay failed:\n{anchor_proc.stdout}\n{anchor_proc.stderr}"
                )
            available_anchors = pq.read_table(anchor_replayed_pq).to_pylist()
            if available_anchors:
                if community_rows:
                    target_anchors = max(
                        1,
                        math.ceil(
                            len(community_rows)
                            * golden_anchor_ratio
                            / (1.0 - golden_anchor_ratio)
                        ),
                    )
                else:
                    target_anchors = len(available_anchors)

                seen_ids = {r["episode_id"] for r in community_rows}
                for idx in range(min(target_anchors, len(available_anchors))):
                    a = dict(available_anchors[idx])
                    if a["episode_id"] in seen_ids:
                        a["episode_id"] = f"anchor-{release_tag}-{idx + 1:04d}"
                    seen_ids.add(a["episode_id"])
                    a["release_tag"] = release_tag
                    a["source"] = "golden-anchor"
                    a["contributor_bucket"] = "arkavo-golden"
                    anchor_rows.append(a)

        merged_rows = community_rows + anchor_rows
        release_dir = output_dir / release_tag
        release_dir.mkdir(parents=True, exist_ok=True)
        out_parquet = release_dir / "traces-00000-of-00001.parquet"

        table = pa.Table.from_pylist(merged_rows, schema=TRACE_ARROW_SCHEMA)
        pq.write_table(table, out_parquet, compression="zstd")

    # 4. DuckDB invariant audit on emitted Parquet split
    dataset_metrics = _verify_schema_invariants(out_parquet)
    summary = {
        "release_tag": release_tag,
        "output_parquet": str(out_parquet),
        "input_candidates": len(candidates),
        "replay_stats": replay_stats,
        "dataset_metrics": dataset_metrics,
        "adversarial_gate": adv_report,
        "golden_anchor_ratio_target": golden_anchor_ratio,
        "golden_anchor_ratio_actual": (
            round(dataset_metrics["anchor_rows"] / dataset_metrics["total"], 4)
            if dataset_metrics["total"]
            else 0.0
        ),
    }

    summary_path = release_dir / "ingest_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    eval_card = release_dir / "EVAL_CARD.md"
    total = dataset_metrics["total"]
    v_pct = (100.0 * dataset_metrics["verifier_pass"] / total) if total else 0.0
    t_pct = (100.0 * dataset_metrics["task_pass"] / total) if total else 0.0
    eval_card.write_text(
        f"# NeurOS Trace Release Card — `{release_tag}`\n\n"
        f"- **Adversarial Release Gate:** PASS (`{adv_report['blocked_cases']}/{adv_report['total_cases']}` blocked, `0` bypasses)\n"
        f"- **Curated Split:** `{out_parquet.name}` (`{total}` episodes: `{dataset_metrics['community_rows']}` community-replayed + `{dataset_metrics['anchor_rows']}` golden-anchor, `{summary['golden_anchor_ratio_actual']*100:.1f}%` anchor share)\n"
        f"- **Verifier Pass Rate:** `{v_pct:.1f}%` (`{dataset_metrics['verifier_pass']}/{total}`)\n"
        f"- **End-to-End Task Pass Rate:** `{t_pct:.1f}%` (`{dataset_metrics['task_pass']}/{total}`)\n"
        f"- **Fail-Closed Verdicts:** `ERR_CAP_DENIED={dataset_metrics['err_cap_denied']}`, `ERR_FUEL={dataset_metrics['err_fuel']}`, `ERR_BOUNDS={dataset_metrics['err_bounds']}`, `ERR_TYPE={dataset_metrics['err_type']}`\n"
        f"- **Anti-Poisoning Drops:** `pii={replay_stats['dropped_pii']}`, `invalid={replay_stats['dropped_invalid']}`, `dup={replay_stats['dropped_duplicate']}`, `cluster={replay_stats['dropped_cluster']}`, `cap={replay_stats['dropped_capped']}`, `flags_overridden={replay_stats['flag_overrides']}`\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NeurOS anti-poisoning offline ingestion gate (staging -> curated Parquet)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Input untrusted .parquet or .jsonl file (repeatable).",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output release root dir.")
    parser.add_argument("--release-tag", type=str, required=True, help="Release tag (e.g. gen-001).")
    parser.add_argument("--packs-dir", type=Path, default=Path("packs"))
    parser.add_argument("--neuros-bin", type=Path, default=None)
    parser.add_argument("--max-per-contributor", type=int, default=25)
    parser.add_argument("--max-per-prompt-cluster", type=int, default=3)
    parser.add_argument("--golden-anchor-parquet", type=Path, default=None)
    parser.add_argument("--golden-anchor-ratio", type=float, default=0.35)
    args = parser.parse_args()

    neuros_bin = find_neuros_bin(args.neuros_bin)
    summary = run_ingestion_gate(
        input_paths=args.input,
        output_dir=args.output_dir,
        release_tag=args.release_tag,
        packs_dir=args.packs_dir,
        neuros_bin=neuros_bin,
        max_per_contributor=args.max_per_contributor,
        max_per_prompt_cluster=args.max_per_prompt_cluster,
        golden_anchor_parquet=args.golden_anchor_parquet,
        golden_anchor_ratio=args.golden_anchor_ratio,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
