"""NeurOS Shadow-Trace Inspector — live DuckDB viewer over Arkavo/neuros-traces."""

from __future__ import annotations

import html
import re
import threading
import time
from typing import Any

import duckdb
import gradio as gr
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

DATASET_REPO = "Arkavo/neuros-traces"
GEN1_TARGET_EPISODES = 500
CACHE_TTL_SECONDS = 300

_STATE_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {
    "loaded_at": 0.0,
    "parquet_paths": [],
    "remote_files": [],
    "error": None,
}

PRESET_QUERIES: dict[str, str] = {
    "All Fail-Closed Capability Denials (ERR_CAP_DENIED)": (
        "SELECT episode_id, hardware_pack, task_id, capability_slots, verifier_detail\n"
        "FROM traces\n"
        "WHERE verifier_status = 'ERR_CAP_DENIED'\n"
        "ORDER BY hardware_pack, episode_id;"
    ),
    "Fuel Exhaustion Hotspots (ERR_FUEL)": (
        "SELECT episode_id, hardware_pack, target_mode, task_id, op_token_count, fuel_used, fuel_limit\n"
        "FROM traces\n"
        "WHERE verifier_status = 'ERR_FUEL'\n"
        "ORDER BY hardware_pack, episode_id;"
    ),
    "Most Compact Passing Reflexes (<= 16 op-tokens)": (
        "SELECT episode_id, hardware_pack, task_id, op_token_count, fuel_used, exec_us\n"
        "FROM traces\n"
        "WHERE verifier_status = 'PASS' AND task_passed = TRUE AND op_token_count <= 16\n"
        "ORDER BY op_token_count ASC, fuel_used ASC;"
    ),
    "Verifier Pass Rate by Hardware Pack & Target Mode": (
        "SELECT hardware_pack, target_mode, COUNT(*) AS episodes,\n"
        "       ROUND(100.0 * AVG(CASE WHEN verifier_status = 'PASS' THEN 1 ELSE 0 END), 1) AS verifier_pass_pct,\n"
        "       ROUND(100.0 * AVG(CASE WHEN task_passed THEN 1 ELSE 0 END), 1) AS task_pass_pct,\n"
        "       ROUND(AVG(fuel_used), 1) AS avg_fuel\n"
        "FROM traces\n"
        "GROUP BY hardware_pack, target_mode\n"
        "ORDER BY hardware_pack, target_mode;"
    ),
}

FORBIDDEN_SQL = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|"
    r"PRAGMA|CALL|LOAD|INSTALL|SET|RESET|USE|EXECUTE|PREPARE|DEALLOCATE|"
    r"BEGIN|COMMIT|ROLLBACK|TRANSACTION|VACUUM|CHECKPOINT|"
    r"READ_TEXT|READ_BLOB|READ_CSV|READ_CSV_AUTO|READ_JSON|READ_JSON_AUTO|"
    r"READ_PARQUET|PARQUET_SCAN|PARQUET_METADATA|PARQUET_SCHEMA|GLOB|SNIFF_CSV|"
    r"GETENV|CURRENT_SETTING|DUCKDB_SECRETS|DUCKDB_SETTINGS|DUCKDB_EXTENSIONS|"
    r"DUCKDB_DATABASES|DUCKDB_TABLES|WHICH_SECRET"
    r")\b",
    re.IGNORECASE,
)

MAX_USER_SQL_ROWS = 1000


def _refresh_parquet_files(force: bool = False) -> tuple[list[str], list[str], str | None]:
    now = time.time()
    with _STATE_LOCK:
        if (
            not force
            and _CACHE["parquet_paths"]
            and (now - _CACHE["loaded_at"]) < CACHE_TTL_SECONDS
        ):
            return _CACHE["parquet_paths"], _CACHE["remote_files"], _CACHE["error"]

        try:
            api = HfApi()
            repo_files = api.list_repo_files(repo_id=DATASET_REPO, repo_type="dataset")
            parquet_remote = sorted(f for f in repo_files if f.endswith(".parquet"))
            if not parquet_remote:
                raise RuntimeError(f"No Parquet files found in {DATASET_REPO}")
            local_paths = [
                hf_hub_download(
                    repo_id=DATASET_REPO,
                    repo_type="dataset",
                    filename=fname,
                    force_download=force,
                )
                for fname in parquet_remote
            ]
            _CACHE["parquet_paths"] = local_paths
            _CACHE["remote_files"] = parquet_remote
            _CACHE["loaded_at"] = now
            _CACHE["error"] = None
        except Exception as exc:  # noqa: BLE001
            _CACHE["error"] = str(exc)

        return _CACHE["parquet_paths"], _CACHE["remote_files"], _CACHE["error"]


def _connect(
    force: bool = False, *, sandboxed: bool = False
) -> tuple[duckdb.DuckDBPyConnection | None, list[str], str | None]:
    paths, remote_files, err = _refresh_parquet_files(force=force)
    if not paths:
        return None, remote_files, err or "No Parquet files available."
    con = duckdb.connect(database=":memory:")
    quoted = ", ".join("'" + p.replace("'", "''") + "'" for p in paths)
    if sandboxed:
        # Materialize into RAM before disabling external access so user SQL cannot
        # invoke filesystem/HTTP table functions, read environment secrets, or exhaust memory.
        con.execute(f"CREATE TABLE traces AS SELECT * FROM read_parquet([{quoted}]);")
        con.execute("SET enable_external_access = false;")
        con.execute("SET memory_limit = '256MB';")
        con.execute("SET threads = 1;")
        con.execute("SET lock_configuration = true;")
    else:
        con.execute(f"CREATE OR REPLACE VIEW traces AS SELECT * FROM read_parquet([{quoted}]);")
    return con, remote_files, err


def render_progress_banner(force: bool = False) -> str:
    con, remote_files, err = _connect(force=force)
    if con is None:
        return (
            f"<div style='padding:14px;border:1px solid #ef4444;border-radius:10px;'>"
            f"<b>Unable to load Parquet traces from {DATASET_REPO}:</b> {html.escape(str(err))}"
            f"</div>"
        )

    try:
        row = con.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN verifier_status = 'PASS' THEN 1 ELSE 0 END) AS v_pass,
                SUM(CASE WHEN task_passed THEN 1 ELSE 0 END) AS t_pass,
                SUM(CASE WHEN verifier_status != 'PASS' OR NOT task_passed THEN 1 ELSE 0 END) AS rlvr_failures,
                ROUND(AVG(CASE WHEN verifier_status = 'PASS' THEN op_token_count END), 1) AS avg_pass_tokens,
                ROUND(AVG(CASE WHEN verifier_status = 'PASS' THEN fuel_used END), 1) AS avg_pass_fuel,
                STRING_AGG(DISTINCT release_tag, ', ' ORDER BY release_tag) AS releases
            FROM traces
            """
        ).fetchone()
    finally:
        con.close()

    total, v_pass, t_pass, rlvr_failures, avg_tok, avg_fuel, releases = row
    v_pct = round(100.0 * v_pass / total, 1) if total else 0.0
    t_pct = round(100.0 * t_pass / total, 1) if total else 0.0
    progress_pct = min(100.0, round(100.0 * total / GEN1_TARGET_EPISODES, 1))
    file_list = ", ".join(html.escape(f) for f in remote_files)

    return f"""
    <div style="border:1px solid #4338ca;border-radius:12px;padding:16px 20px;background:linear-gradient(135deg,#1e1b4b 0%,#0f172a 100%);color:#f8fafc;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>
          <div style="font-size:0.8rem;text-transform:uppercase;letter-spacing:0.08em;color:#a5b4fc;">
            Gen-0 → Gen-1 Dual-H200 RLVR Flywheel Progress
          </div>
          <div style="font-size:1.25rem;font-weight:700;margin-top:2px;">
            {total} / {GEN1_TARGET_EPISODES} Verified Episodes ({progress_pct}%)
          </div>
        </div>
        <div style="font-size:0.82rem;color:#cbd5e1;">
          Releases loaded: <code style="color:#e0e7ff;">{html.escape(str(releases))}</code> ·
          Source: <code style="color:#e0e7ff;">{file_list}</code>
        </div>
      </div>
      <div style="margin-top:10px;height:12px;background:#1e293b;border-radius:999px;overflow:hidden;border:1px solid #334155;">
        <div style="height:100%;width:{max(progress_pct, 3.0)}%;background:linear-gradient(90deg,#818cf8,#38bdf8);border-radius:999px;"></div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:14px;">
        <div style="background:rgba(30,41,59,0.75);padding:10px 12px;border-radius:8px;">
          <div style="font-size:0.75rem;color:#94a3b8;">Kernel Verifier Pass</div>
          <div style="font-size:1.15rem;font-weight:700;color:#4ade80;">{v_pct}% ({v_pass}/{total})</div>
        </div>
        <div style="background:rgba(30,41,59,0.75);padding:10px 12px;border-radius:8px;">
          <div style="font-size:0.75rem;color:#94a3b8;">End-to-End Task Pass</div>
          <div style="font-size:1.15rem;font-weight:700;color:#38bdf8;">{t_pct}% ({t_pass}/{total})</div>
        </div>
        <div style="background:rgba(30,41,59,0.75);padding:10px 12px;border-radius:8px;">
          <div style="font-size:0.75rem;color:#94a3b8;">RLVR Failure Signal</div>
          <div style="font-size:1.15rem;font-weight:700;color:#fbbf24;">{rlvr_failures} episodes</div>
        </div>
        <div style="background:rgba(30,41,59,0.75);padding:10px 12px;border-radius:8px;">
          <div style="font-size:0.75rem;color:#94a3b8;">Avg Passing Reflex</div>
          <div style="font-size:1.15rem;font-weight:700;color:#c084fc;">{avg_tok} tok · {avg_fuel} fuel</div>
        </div>
      </div>
    </div>
    """


def get_filter_options() -> tuple[list[str], list[str], list[str]]:
    con, _, _ = _connect()
    if con is None:
        return ["All"], ["All"], ["All"]
    try:
        packs = ["All"] + [
            r[0] for r in con.execute("SELECT DISTINCT hardware_pack FROM traces ORDER BY 1").fetchall()
        ]
        statuses = ["All"] + [
            r[0]
            for r in con.execute("SELECT DISTINCT verifier_status FROM traces ORDER BY 1").fetchall()
        ]
        modes = ["All"] + [
            r[0] for r in con.execute("SELECT DISTINCT target_mode FROM traces ORDER BY 1").fetchall()
        ]
    finally:
        con.close()
    return packs, statuses, modes


def query_filtered_episodes(pack: str, status: str, mode: str) -> tuple[list[str], pd.DataFrame]:
    con, _, _ = _connect()
    if con is None:
        return [], pd.DataFrame()
    clauses = []
    params: list[Any] = []
    if pack and pack != "All":
        clauses.append("hardware_pack = ?")
        params.append(pack)
    if status and status != "All":
        clauses.append("verifier_status = ?")
        params.append(status)
    if mode and mode != "All":
        clauses.append("target_mode = ?")
        params.append(mode)
    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    try:
        df = con.execute(
            f"""
            SELECT
                episode_id,
                hardware_pack,
                target_mode,
                verifier_status,
                task_passed,
                task_id,
                op_token_count,
                fuel_used,
                exec_us
            FROM traces
            {where_sql}
            ORDER BY hardware_pack, episode_id
            """,
            params,
        ).df()
    finally:
        con.close()

    choices = [
        f"[{r.verifier_status}] {r.episode_id} · {r.task_id} ({r.op_token_count} tok, {r.fuel_used} fuel)"
        for r in df.itertuples(index=False)
    ]
    return choices, df


def inspect_episode(choice_label: str | None) -> tuple[str, str, str, str]:
    if not choice_label:
        return "Select an episode to inspect.", "", "", ""
    m = re.search(r"\]\s+(\S+)\s+·", choice_label)
    episode_id = m.group(1) if m else choice_label
    con, _, _ = _connect()
    if con is None:
        return "Dataset unavailable.", "", "", ""
    try:
        row = con.execute(
            """
            SELECT
                episode_id, release_tag, generation, isa_hash, hardware_pack, target_mode,
                task_id, task_prompt, capability_slots, op_token_ids, op_token_asm,
                op_token_count, shadow_trace, verifier_status, verifier_detail,
                task_passed, fuel_used, fuel_limit, exec_us, jit_compiled,
                memory_zeroed, safe_state_teardown, source
            FROM traces
            WHERE episode_id = ?
            LIMIT 1
            """,
            [episode_id],
        ).fetchone()
    finally:
        con.close()

    if not row:
        return f"Episode `{episode_id}` not found.", "", "", ""

    (
        ep_id,
        rel,
        gen,
        isa_hash,
        pack,
        mode,
        task_id,
        prompt,
        slots,
        tok_ids,
        op_asm,
        tok_cnt,
        shadow,
        v_status,
        v_detail,
        t_pass,
        fuel,
        fuel_lim,
        exec_us,
        jit,
        zeroed,
        teardown,
        source,
    ) = row

    status_badge = "✅ PASS" if v_status == "PASS" else f"🛑 {v_status} (Fail-Closed)"
    task_badge = "✅ Task Passed" if t_pass else "⚠️ Task Failed (RLVR Signal)"
    slots_fmt = ", ".join(f"`{s}`" for s in (slots or []))
    meta = (
        f"### `{ep_id}` · {status_badge} · {task_badge}\n\n"
        f"**Task (`{task_id}`):** {prompt}\n\n"
        f"- **Pack / Target:** `{pack}` (`{mode}`) · **Generation:** `{gen}` (`{rel}`) · **ISA Hash:** `{isa_hash}`\n"
        f"- **Capability Slots:** {slots_fmt}\n"
        f"- **Metering:** `{tok_cnt} op-tokens` · `{fuel} / {fuel_lim} fuel` · "
        f"`{exec_us} µs ARM64 ROX JIT` (`jit_compiled={jit}`)\n"
        f"- **Cleanup Proofs:** `volatile_zero={zeroed}` · `safe_state_teardown={teardown}` · `source={source}`"
    )
    token_view = f"{op_asm}\n\n# Compact Op-Token IDs ({tok_cnt} tokens)\n{list(tok_ids)}"
    return meta, token_view, shadow, f"[{v_status}] {v_detail}"


def build_leaderboards(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    con, _, _ = _connect(force=force)
    if con is None:
        return pd.DataFrame(), pd.DataFrame()
    try:
        pack_df = con.execute(
            """
            SELECT
                generation AS Generation,
                release_tag AS Release,
                hardware_pack AS "Hardware Pack",
                COUNT(*) AS Episodes,
                ROUND(100.0 * AVG(CASE WHEN verifier_status = 'PASS' THEN 1 ELSE 0 END), 1) AS "Verifier Pass %",
                ROUND(100.0 * AVG(CASE WHEN task_passed THEN 1 ELSE 0 END), 1) AS "Task Pass %",
                ROUND(AVG(CASE WHEN verifier_status = 'PASS' THEN op_token_count END), 1) AS "Avg Pass Tokens",
                ROUND(AVG(CASE WHEN verifier_status = 'PASS' THEN fuel_used END), 1) AS "Avg Pass Fuel",
                CAST(QUANTILE_CONT(CASE WHEN verifier_status = 'PASS' THEN fuel_used END, 0.95) AS INTEGER) AS "P95 Pass Fuel",
                ROUND(AVG(CASE WHEN verifier_status = 'PASS' THEN exec_us END), 1) AS "Avg ARM64 µs",
                SUM(CASE WHEN verifier_status = 'ERR_CAP_DENIED' THEN 1 ELSE 0 END) AS "ERR_CAP_DENIED",
                SUM(CASE WHEN verifier_status = 'ERR_FUEL' THEN 1 ELSE 0 END) AS "ERR_FUEL"
            FROM traces
            GROUP BY generation, release_tag, hardware_pack
            ORDER BY generation, hardware_pack
            """
        ).df()

        verdict_df = con.execute(
            """
            SELECT
                verifier_status AS Verdict,
                COUNT(*) AS Episodes,
                ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS "Share %",
                SUM(CASE WHEN jit_compiled THEN 1 ELSE 0 END) AS "JIT Compiled",
                ROUND(AVG(op_token_count), 1) AS "Avg Tokens",
                ROUND(AVG(fuel_used), 1) AS "Avg Fuel"
            FROM traces
            GROUP BY verifier_status
            ORDER BY Episodes DESC, verifier_status
            """
        ).df()
    finally:
        con.close()
    return pack_df, verdict_df


def _strip_sql_comments(sql: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", " ", no_block)


def run_readonly_sql(sql_text: str) -> tuple[str, pd.DataFrame]:
    cleaned = (sql_text or "").strip()
    if not cleaned:
        return "Enter a SELECT or WITH query against the `traces` view.", pd.DataFrame()

    # Strip at most one trailing semicolon, then forbid any remaining semicolons (multi-statement SQL).
    body = cleaned[:-1].strip() if cleaned.endswith(";") else cleaned
    comment_free = _strip_sql_comments(body).strip()
    if (
        not comment_free
        or ";" in comment_free
        or not re.match(r"^(SELECT|WITH)\b", comment_free, re.IGNORECASE)
        or FORBIDDEN_SQL.search(comment_free)
    ):
        return (
            "Only single-statement, read-only SELECT / WITH queries against `traces` are allowed.",
            pd.DataFrame(),
        )

    con, _, err = _connect(sandboxed=True)
    if con is None:
        return f"Dataset unavailable: {err}", pd.DataFrame()
    try:
        wrapped = f"SELECT * FROM ({body}) AS _neuros_q LIMIT {MAX_USER_SQL_ROWS}"
        df = con.execute(wrapped).df()
        cap_note = f" (capped at {MAX_USER_SQL_ROWS})" if len(df) == MAX_USER_SQL_ROWS else ""
        return (
            f"Returned **{len(df)}** rows{cap_note} from sandboxed DuckDB table `traces` (`{DATASET_REPO}`).",
            df,
        )
    except Exception as exc:  # noqa: BLE001
        return f"Query error: `{exc}`", pd.DataFrame()
    finally:
        con.close()


def on_filter_change(pack: str, status: str, mode: str):
    choices, df = query_filtered_episodes(pack, status, mode)
    first = choices[0] if choices else None
    meta, tok, shadow, diag = inspect_episode(first)
    return (
        gr.update(choices=choices, value=first),
        df,
        meta,
        tok,
        shadow,
        diag,
    )


def on_refresh_hub(pack: str, status: str, mode: str):
    banner = render_progress_banner(force=True)
    choices, df = query_filtered_episodes(pack, status, mode)
    first = choices[0] if choices else None
    meta, tok, shadow, diag = inspect_episode(first)
    pack_lb, verdict_lb = build_leaderboards(force=False)
    return (
        banner,
        gr.update(choices=choices, value=first),
        df,
        meta,
        tok,
        shadow,
        diag,
        pack_lb,
        verdict_lb,
    )


# Initial data load at startup
INIT_BANNER = render_progress_banner()
INIT_PACKS, INIT_STATUSES, INIT_MODES = get_filter_options()
INIT_CHOICES, INIT_EP_DF = query_filtered_episodes("All", "All", "All")
INIT_FIRST = INIT_CHOICES[0] if INIT_CHOICES else None
INIT_META, INIT_TOK, INIT_SHADOW, INIT_DIAG = inspect_episode(INIT_FIRST)
INIT_PACK_LB, INIT_VERDICT_LB = build_leaderboards()
INIT_PRESET_NAME = list(PRESET_QUERIES.keys())[0]
INIT_SQL = PRESET_QUERIES[INIT_PRESET_NAME]
INIT_SQL_STATUS, INIT_SQL_DF = run_readonly_sql(INIT_SQL)

with gr.Blocks(title="NeurOS Shadow-Trace Inspector") as demo:
    gr.Markdown(
        """
        # 🧠 NeurOS Shadow-Trace Inspector

        **Live DuckDB explorer over [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) — 1:1 decompiled shadow traces, fail-closed eBPF rejections, and weekly Gen-N RLVR progress.**

        [GitHub (`arkavo-ai/NeurOS`)](https://github.com/arkavo-ai/NeurOS) ·
        [Zero-Parser Logit Masking (`arkavo-ai/torg`)](https://github.com/arkavo-ai/torg) ·
        [Pinned Collection (`Arkavo / NeurOS`)](https://huggingface.co/collections/Arkavo/neuros-raspberry-pi-5-6b3475e3d587dcc5107f998a) ·
        [Model (`Arkavo/neuros-gen-0`)](https://huggingface.co/Arkavo/neuros-gen-0) ·
        [Dataset (`Arkavo/neuros-traces`)](https://huggingface.co/datasets/Arkavo/neuros-traces)
        """
    )

    progress_html = gr.HTML(INIT_BANNER)
    refresh_btn = gr.Button("↻ Refresh live Parquet from Arkavo/neuros-traces", size="sm")

    with gr.Tabs():
        with gr.Tab("1:1 Shadow-Trace Inspector"):
            with gr.Row():
                pack_dd = gr.Dropdown(
                    choices=INIT_PACKS, value="All", label="Hardware Pack"
                )
                status_dd = gr.Dropdown(
                    choices=INIT_STATUSES, value="All", label="Kernel Verifier Status"
                )
                mode_dd = gr.Dropdown(
                    choices=INIT_MODES, value="All", label="Target Mode"
                )

            episode_dd = gr.Dropdown(
                choices=INIT_CHOICES,
                value=INIT_FIRST,
                label="Select Episode (filtered live via DuckDB)",
            )
            meta_md = gr.Markdown(INIT_META)
            diag_box = gr.Textbox(
                value=INIT_DIAG,
                label="Kernel Verifier / Runtime Diagnostic",
                interactive=False,
            )
            with gr.Row():
                op_code = gr.Code(
                    value=INIT_TOK,
                    label="Compact Op-Token Stream (/dev/neuro0 RAM Ring)",
                    interactive=False,
                )
                shadow_code = gr.Code(
                    value=INIT_SHADOW,
                    label="Deterministic 1:1 Decompiled Shadow Trace",
                    interactive=False,
                )

            episodes_table = gr.Dataframe(
                value=INIT_EP_DF,
                interactive=False,
                label="Matching Episodes",
            )

        with gr.Tab("Token & Fuel Leaderboard"):
            gr.Markdown(
                """
                ### Hardware Pack Efficiency & Fail-Closed Safety Summary
                Computed live with DuckDB over all Parquet splits published in [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces).
                """
            )
            pack_lb_df = gr.Dataframe(
                value=INIT_PACK_LB,
                interactive=False,
                label="Generation × Hardware Pack Leaderboard",
            )
            verdict_lb_df = gr.Dataframe(
                value=INIT_VERDICT_LB,
                interactive=False,
                label="Verifier Verdict Distribution (Zero JIT Execution on Failures)",
            )

        with gr.Tab("DuckDB SQL Explorer"):
            gr.Markdown(
                """
                Query the live `traces` view backed by `Arkavo/neuros-traces` Parquet releases.
                Try a preset or write any read-only `SELECT` / `WITH` SQL query.
                """
            )
            preset_dd = gr.Dropdown(
                choices=list(PRESET_QUERIES.keys()),
                value=INIT_PRESET_NAME,
                label="Preset Query",
            )
            sql_box = gr.Code(
                value=INIT_SQL,
                language="sql",
                label="Read-Only DuckDB SQL",
                interactive=True,
            )
            run_sql_btn = gr.Button("Run DuckDB Query", variant="primary")
            sql_status_md = gr.Markdown(INIT_SQL_STATUS)
            sql_out_df = gr.Dataframe(value=INIT_SQL_DF, interactive=False, label="Query Results")

    for ctrl in (pack_dd, status_dd, mode_dd):
        ctrl.change(
            fn=on_filter_change,
            inputs=[pack_dd, status_dd, mode_dd],
            outputs=[episode_dd, episodes_table, meta_md, op_code, shadow_code, diag_box],
        )

    episode_dd.change(
        fn=inspect_episode,
        inputs=[episode_dd],
        outputs=[meta_md, op_code, shadow_code, diag_box],
    )

    refresh_btn.click(
        fn=on_refresh_hub,
        inputs=[pack_dd, status_dd, mode_dd],
        outputs=[
            progress_html,
            episode_dd,
            episodes_table,
            meta_md,
            op_code,
            shadow_code,
            diag_box,
            pack_lb_df,
            verdict_lb_df,
        ],
    )

    preset_dd.change(
        fn=lambda name: PRESET_QUERIES[name],
        inputs=[preset_dd],
        outputs=[sql_box],
    )
    run_sql_btn.click(
        fn=run_readonly_sql,
        inputs=[sql_box],
        outputs=[sql_status_md, sql_out_df],
    )


if __name__ == "__main__":
    demo.launch()
