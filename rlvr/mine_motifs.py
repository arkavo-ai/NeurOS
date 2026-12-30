#!/usr/bin/env python3
"""ISA Co-Evolution Motif Miner (`docs/ARCHITECTURE.md` §7).

Mines recurring 4-to-6-op passing bytecode motifs across curated Parquet traces and
produces an RFC proposal for fused Ring-0 kernel primitives.

Per architectural invariants, mined motifs are strictly proposals requiring formal
verification and human maintainer sign-off before bumping `isa_hash`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import duckdb

OP_FUEL: dict[str, int] = {
    "OP_CAP_OPEN": 4,
    "OP_I2C_READ": 8,
    "OP_I2C_WRITE": 10,
    "OP_GPIO_READ": 5,
    "OP_GPIO_WRITE": 6,
    "OP_PWM_SET": 6,
    "OP_MQTT_PUB": 18,
    "OP_MQTT_SUB_POLL": 10,
    "OP_NPU_POLL_CLASS": 12,
    "OP_NPU_POLL_BOX": 14,
    "OP_NPU_EXPORT_RAW": 20,
    "OP_CMP_GT": 2,
    "OP_CMP_LT": 2,
    "OP_CMP_GE": 2,
    "OP_CMP_EQ": 2,
    "OP_BR_FALSE": 2,
    "OP_BR_LOOP": 3,
    "OP_ADD_IMM": 1,
    "OP_PACK_ALERT": 6,
    "OP_BUF_READ": 4,
    "OP_BUF_WRITE": 4,
    "OP_LOG_TRACE_SLOT": 5,
    "OP_YIELD_SLEEP": 3,
    "OP_WAKE_PID1": 8,
    "OP_HALT_OK": 1,
}

BRACKET_OP_RE = re.compile(r"\[([A-Z0-9_]+)(?:\s+[^\]]*)?\]")


def extract_opcodes(op_token_asm: str) -> list[str]:
    return BRACKET_OP_RE.findall(op_token_asm or "")


def mine_motifs_from_parquet(
    parquet_paths: list[Path],
    *,
    min_len: int = 4,
    max_len: int = 6,
    min_support: int = 2,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    con = duckdb.connect(":memory:")
    try:
        quoted = ", ".join("'" + str(p).replace("'", "''") + "'" for p in parquet_paths)
        rows = con.execute(
            f"""
            SELECT hardware_pack, task_id, op_token_asm
            FROM read_parquet([{quoted}])
            WHERE verifier_status = 'PASS'
            """
        ).fetchall()
    finally:
        con.close()

    counts: Counter[tuple[str, ...]] = Counter()
    packs_by_motif: dict[tuple[str, ...], set[str]] = defaultdict(set)

    for pack, _task_id, asm in rows:
        ops = extract_opcodes(asm)
        seen_in_episode: set[tuple[str, ...]] = set()
        for n in range(min_len, max_len + 1):
            for i in range(0, len(ops) - n + 1):
                motif = tuple(ops[i : i + n])
                if motif not in seen_in_episode:
                    counts[motif] += 1
                    packs_by_motif[motif].add(str(pack))
                    seen_in_episode.add(motif)

    candidates: list[dict[str, Any]] = []
    for motif, freq in counts.items():
        if freq < min_support:
            continue
        raw_fuel = sum(OP_FUEL.get(op, 2) for op in motif)
        # Fused Ring-0 primitive saves per-op dispatch & comparison overhead (~35% conservative)
        fused_fuel = max(2, int(round(raw_fuel * 0.65)))
        fuel_saved_per_exec = max(1, raw_fuel - fused_fuel)
        tokens_saved_per_exec = len(motif) - 1
        impact_score = freq * fuel_saved_per_exec
        candidates.append(
            {
                "motif": list(motif),
                "length": len(motif),
                "support_episodes": freq,
                "hardware_packs": sorted(packs_by_motif[motif]),
                "raw_fuel": raw_fuel,
                "estimated_fused_fuel": fused_fuel,
                "fuel_saved_per_exec": fuel_saved_per_exec,
                "tokens_saved_per_exec": tokens_saved_per_exec,
                "impact_score": impact_score,
            }
        )

    candidates.sort(
        key=lambda c: (-c["impact_score"], -c["support_episodes"], -c["length"], c["motif"])
    )
    return candidates[:top_k]


def render_motif_rfc(motifs: list[dict[str, Any]], release_tag: str) -> str:
    lines = [
        f"# NeurOS ISA Co-Evolution Motif Proposal (`{release_tag}`)",
        "",
        "> **Security Gate:** Proposed fused Ring-0 primitives require automated formal verifier checks and human maintainer sign-off before bumping `isa_hash`.",
        "",
        "| Rank | Motif (`4–6` ops) | Support | Packs | Raw → Fused Fuel | Tokens Saved | Impact |",
        "| :---: | :--- | :---: | :--- | :---: | :---: | :---: |",
    ]
    for rank, m in enumerate(motifs, start=1):
        seq = " → ".join(f"`{op}`" for op in m["motif"])
        packs = ", ".join(m["hardware_packs"])
        lines.append(
            f"| {rank} | {seq} | {m['support_episodes']} | {packs} | "
            f"{m['raw_fuel']} → {m['estimated_fused_fuel']} (-{m['fuel_saved_per_exec']}) | "
            f"-{m['tokens_saved_per_exec']} | **{m['impact_score']}** |"
        )
    if not motifs:
        lines.append("| — | *(no motifs reached minimum support threshold)* | 0 | — | — | — | 0 |")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine 4-6 op passing motifs from NeurOS Parquet traces.")
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--release-tag", type=str, default="gen-001")
    parser.add_argument("--min-len", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=6)
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    args = parser.parse_args()

    motifs = mine_motifs_from_parquet(
        args.input,
        min_len=args.min_len,
        max_len=args.max_len,
        min_support=args.min_support,
        top_k=args.top_k,
    )
    rfc = render_motif_rfc(motifs, args.release_tag)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(motifs, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(rfc, encoding="utf-8")
    print(rfc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
