# NeurOS RLVR Pipeline (`rlvr/`)

Offline anti-poisoning trace ingestion gate (Step 3), ISA co-evolution motif miner, and 2× H200 async GRPO training harness (M3) wired to the native Rust PyO3 reward engine (`crates/neuros-py`).

## Quick Local Verification

```bash
# Build native Rust binary + PyO3 extension
cargo build -p neuros
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r rlvr/requirements.txt
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --manifest-path crates/neuros-py/Cargo.toml

# Run full RLVR + PyO3 test suite
.venv/bin/pytest rlvr/tests -v

# Run local GPU-free GRPO dry-run (scores rollouts, computes advantages, runs adversarial release gate)
.venv/bin/python rlvr/train_grpo.py --dry-run --output-dir out/grpo-dry-run
```

## Step 3 — Offline Anti-Poisoning Ingestion Gate

```bash
.venv/bin/python rlvr/ingest_gate.py \
  --input staging/community-batch.parquet \
  --golden-anchor-parquet data/v0.1-seed/traces-00000-of-00001.parquet \
  --golden-anchor-ratio 0.35 \
  --max-per-contributor 25 \
  --max-per-prompt-cluster 3 \
  --release-tag gen-001 \
  --output-dir out/releases
```

## ISA Co-Evolution Motif Mining

```bash
.venv/bin/python rlvr/mine_motifs.py \
  --input out/releases/gen-001/traces-00000-of-00001.parquet \
  --release-tag gen-001 \
  --output-md out/releases/gen-001/MOTIF_RFC.md
```

## M3 — Dual-H200 Async GRPO (Hugging Face Jobs)

```bash
hf jobs run --flavor h200x2 -- \
  python3 rlvr/train_grpo.py \
    --base-model Arkavo/neuros-gen-0 \
    --dataset-parquet data/gen-001/traces-00000-of-00001.parquet \
    --output-dir /outputs/neuros-gen-1
```
