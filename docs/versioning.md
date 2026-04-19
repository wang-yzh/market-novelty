# Versioning Plan

This repository started with manual version snapshots under `versions/`.

Those snapshots are valuable historical checkpoints, but from now on the
project should use git as the primary versioning system.

## Historical Snapshot Folders

Existing frozen lines:

- `versions/v1_baseline`
- `versions/v2_specialist`
- `versions/v2_2_explorer`
- `versions/v2_3_synergy`
- `versions/v3_prudent`

These should remain read-only references unless a specific migration requires
copying logic out of them.

## What To Track

- source code in `src/`
- runnable scripts in `scripts/`
- configs in `configs/`
- written conclusions in `docs/`
- dependency files:
  - `pyproject.toml`
  - `uv.lock`
  - `uv.toml`

## What Not To Track

- `.venv/`
- `.uv-cache/`
- generated reports and checkpoints in `outputs/`
- Python cache folders

## Suggested Workflow

Use small, explicit checkpoints:

1. stabilize or fix one mechanism;
2. run a focused benchmark or smoke test;
3. write what the result means;
4. commit that coherent state.

## First Practical Rule

Do not create another market algorithm branch until the current benchmark
baseline:

- runs end to end;
- writes contract-shaped rows;
- saves checkpoints cleanly;
- has at least one reproducible smoke command documented in `README.md`.

## Current Active Scope

At the moment, the active engineering scope is intentionally narrower than the
full repository.

Use this scope for quality checks and checkpoint decisions:

- `src/agents.py`
- `src/evolution.py`
- `src/market/`
- `scripts/train_market_v3.py`
- `tests/`

Treat the remaining training scripts and `versions/` snapshots as historical or
secondary until the baseline line is stable.
