# Contributing to NeurOS

Thank you for helping spin the NeurOS community RLVR flywheel! You do **not** need a Raspberry Pi 5, an AI HAT+ 2, or membership in the `Arkavo` Hugging Face organization to contribute.

## 1. Run `neuros` with the Virtual HAL (`--hal virtual`)

`neuros` is the single canonical binary with a pluggable hardware backend (`--hal virtual` on desktop/CI/H200, `--hal pi5` on Raspberry Pi 5 hardware).

### Via Container (No Rust Toolchain Required)

```bash
docker run --rm ghcr.io/arkavo-ai/neuros:latest --hal virtual run --all
```

Export verified Parquet traces locally:

```bash
mkdir -p "$PWD/out"
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" ghcr.io/arkavo-ai/neuros:latest \
  --hal virtual run --all --export-parquet /out/traces.parquet
```

Run the offline deterministic replay gate (strips self-reported flags, enforces per-contributor caps, and scrubs PII):

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" ghcr.io/arkavo-ai/neuros:latest \
  replay --input /out/traces.parquet --output /out/verified.parquet --max-per-contributor 25
```

### From Source (Rust)

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p neuros -- list-packs
cargo run -p neuros -- --hal virtual run --all
cargo run -p neuros -- --hal virtual mask-demo
```

## 2. Contribute a Hardware Pack or Challenge Fixture

Hardware Pack manifests and deterministic fixtures live under [`./packs/`](./packs/):

- `packs/<pack-id>/manifest.json` — boot-locked capability table (`i2c`, `pwm`, `gpio`, `mqtt`, `npu`), `fuel_limit`, and `scratchpad_bytes`.
- `packs/<pack-id>/fixtures.json` — virtual hardware states, candidate op-token streams, and expected verifier/task outcomes (including intentional `ERR_CAP_DENIED`, `ERR_FUEL`, `ERR_BOUNDS`, and `ERR_TYPE` edge cases).

Open a Pull Request on [`arkavo-ai/NeurOS`](https://github.com/arkavo-ai/NeurOS) with your new pack or challenge fixture and ensure formatting, Clippy, and workspace tests pass.

## 3. Submit Community RLVR Traces (No Org Membership Required)

To protect internal `Arkavo` org assets and keep ingestion isolated:

1. Generate or export locally scrubbed Parquet traces conforming to [`docs/trace-schema.md`](./docs/trace-schema.md). Never include raw sensor payloads, IP addresses, Wi-Fi credentials, or camera frames.
2. Upload your Parquet batch to your **own personal Hugging Face dataset** (e.g., `<your-username>/neuros-traces`).
3. Open a Pull Request or Discussion on [`Arkavo/neuros-traces`](https://huggingface.co/datasets/Arkavo/neuros-traces) pointing to your dataset revision.

Every community upload is treated as untrusted: our offline replay gate strips self-reported flags, enforces per-contributor weight caps, runs PII checks across all fields, and replays every op-token stream inside an isolated `neuros` verifier container before merging into weekly releases (`gen-001`, `gen-002`, ...).

## 4. Security & Verifier Red-Teaming

If you find a way to bypass capability checks, escape fuel/memory bounds, or poison the RLVR ingestion gate, please open a GitHub Security Advisory on `arkavo-ai/NeurOS` rather than a public issue.
