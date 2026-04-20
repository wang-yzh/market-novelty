# Market Novelty

## Archive Notice

This project was archived on 2026-04-20.

It remains a historical market-domain stress-test reference for novelty,
ecology, motif replay, and regime-aware evaluation. It is no longer the active
research line. The next project should not begin from finance; it should begin
from a cleaner artificial-life world with persistent populations, inheritance,
and lineage history.

Closure note:

- `docs/project_closure_2026-04-20.md`
- `docs/archive/README.md`

Market Novelty is an experimental research repo for novelty, replay, ecology,
and evolutionary adaptation in synthetic financial markets.

This project is the market-side continuation of the broader Maze research line:

```text
not "solve one environment"
but "discover training cycles that create reusable structure"
```

Here the target domain is no longer GridWorld or MiniGrid. It is a controlled
financial simulator with regime shifts, volatility clustering, and position
management.

## Current Goal

The immediate goal is to establish a disciplined benchmark loop for market
agents:

```text
train
-> evaluate across held-out seeds
-> report profit, drawdown, sharpe-like quality, turnover
-> compare exploration and ecology variants
```

The long-term goal is more ambitious:

```text
find evolutionary training cycles that can pretrain useful market behavior
and keep adapting under changing regimes
```

## Repository Layout

```text
src/
  market/         market environments and state encoders
  ecology*.py     ecology-style behavioral archives and variants
  novelty.py      novelty archive
  replay.py       replay bank
  agents.py       tabular agent and rollout object
  evolution.py    population evolution

scripts/
  train_*         benchmark and variant entrypoints
  visualize_*     quick market visualizations

docs/
  benchmark contracts and repo discipline

versions/
  pre-git frozen snapshots of older version lines
```

## Current Main Entry Points

The two most relevant training scripts right now are:

- `scripts/train_market_v3.py`
  Baseline cyclic novelty / replay market benchmark runner.
- `scripts/train_ecology_v3_main.py`
  Newer ecology-style market branch.

At the moment, `train_market_v3.py` is the better candidate for the first
stable benchmark baseline because it is closer to the reporting contract.

## Environment

The current v3 market environment is defined in:

- `src/market/env_v3.py`
- `src/market/encoders_v3.py`

The environment includes:

- multiple regimes (`BULL`, `BEAR`, `SHAKE`, `STABLE`);
- volatility clustering;
- jump shocks;
- position-aware transaction costs;
- success defined as finishing above an equity threshold.

## Benchmark Contract

Unified reporting is defined in:

- `docs/market_benchmark_contract.md`

Important fields:

- `profit`
- `drawdown`
- `sharpe_like`
- `turnover`
- `motif_count`
- `niche_count`
- `score`

This contract is the bridge between the earlier Maze-style analysis framework
and the current market domain.

## Quick Start

Install dependencies:

```bash
uv sync
```

Run the current market v3 baseline:

```bash
uv run python scripts/train_market_v3.py --seed 7
```

Run the ecology v3 branch:

```bash
uv run python scripts/train_ecology_v3_main.py --seed 7
```

Run the aligned active-v3 comparison probe:

```bash
.venv/bin/python scripts/run_active_v3_benchmark.py \
  --seeds 7 \
  --generations 2 \
  --population 6 \
  --max-steps 200 \
  --eval-seeds 5 \
  --summary-name active_v3_benchmark_probe
```

## Quality Checks

The full repository still contains older exploratory scripts and frozen version
branches. For now, the clean quality-check target is the active market-v3
baseline slice:

```bash
.venv/bin/ruff check src/agents.py src/evolution.py src/market scripts/train_market_v3.py tests
.venv/bin/pyright src/agents.py src/evolution.py src/market scripts/train_market_v3.py
.venv/bin/python -m pytest tests/test_reproducibility.py
```

The broader repo can be widened later after the archived scripts are either
cleaned or explicitly quarantined.

## Versioning

This repo now uses git for version discipline.

Earlier manual snapshots remain under:

- `versions/v1_baseline`
- `versions/v2_specialist`
- `versions/v2_2_explorer`
- `versions/v2_3_synergy`
- `versions/v3_prudent`

Those snapshots should be treated as historical references, not the primary
future workflow.

The new workflow should be:

```text
small coherent mechanism change
-> checks
-> focused benchmark
-> written conclusion
-> commit
```

More detail:

- `docs/active_v3_benchmark_probe.md`
- `docs/version_history.md`
- `docs/versioning.md`
- `docs/archive/README.md`

## Archive Map

Use these files when reopening the repository after a break:

- `docs/project_closure_2026-04-20.md`
  Final closure note and why the market line is now historical only.
- `docs/market_benchmark_contract.md`
  The reporting contract for the active market-v3 slice.
- `docs/version_history.md`
  Short history of the major version line changes.
- `docs/archive/README.md`
  Archive navigation guide and links to older material.
- `versions/`
  Pre-git frozen snapshots that should be treated as historical references.

## Current Status

What is true now:

- the market project has multiple promising algorithm branches;
- the reporting contract exists;
- the engineering surface is still rough;
- the next useful work is to stabilize one benchmark baseline before adding
  more market-specific algorithm complexity.

What should not be assumed yet:

- that the current ecology v3 branch is already the canonical mainline;
- that all scripts are contract-compliant;
- that the repo is already ready for large-scale benchmark claims.
