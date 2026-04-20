# Project Closure 2026-04-20

## Status

This project is archived.

Final active branch:

```text
experiment/active-v3-benchmark
```

Final local closure commit before this document:

```text
337fdd3 Align lockfile for shared environment
```

The project remains a useful market-domain reference, but it should not continue
as the primary research line.

## Why It Stopped

This repo tried to carry the Maze novelty/ecology ideas into a synthetic market
domain. It built useful pieces:

- a regime-shifting synthetic market;
- market state encoders;
- cyclic replay and motif variants;
- ecology-style niche archives;
- benchmark reporting contracts.

However, the project inherited the same mismatch as Maze:

```text
the research object became algorithm performance,
while the original goal was persistent population evolution.
```

The market setting also added high noise, regime complexity, and reward
ambiguity before the life-system architecture was mature.

## Final Research Answer

The final honest answer is:

```text
The market project produced useful stress tests and failure lessons.
It did not establish a stable general evolutionary population system.
It is too domain-specific to be the foundation of the next project.
```

Important final observations:

- market novelty without survival pressure is too easy to overstate;
- regime-aware niches are valuable but not sufficient;
- motif-fast logic can fail when high-quality fast successes are rare;
- ecology-style models can produce interesting population behavior, but the
  evaluation remained benchmark-first;
- financial experiments should not be the next starting point.

## What Should Be Preserved

Useful pieces for future projects:

- regime-aware environment design;
- market benchmark reporting contract;
- drawdown, turnover, and survival-style metrics;
- cautionary examples of noisy reward interpretation;
- active v3 script alignment patterns.

Ideas to carry into the artificial-life project:

```text
habitats can have regimes
selection pressure must include survival cost
lineage success should not be reduced to one reward curve
specialists and generalists should coexist in the population record
```

## What Should Not Be Carried Forward Unchanged

Do not use this repo as the starting architecture for artificial life.

Avoid carrying over:

- finance-first optimization;
- profit as the primary organizing metric;
- branch proliferation before the core population ontology exists;
- legacy scripts as active entrypoints;
- claims based on small market-simulator wins.

The next project should begin in a lower-noise world where life-history
mechanics are visible before domain complexity is added.

## Final Verification

After moving both existing projects to a shared virtual environment:

```text
uv run pytest
```

Result:

```text
pytest: 3 passed
```

Focused dependency imports also passed.

Known existing issue:

```text
repo-wide ruff and pyright still fail on legacy scripts and old exploratory code
```

Those failures were not introduced by the shared environment change and were
left untouched because the project is being archived rather than cleaned for
active development.

The project environment now points at the shared playground environment:

```text
/Users/qlqwpy/Documents/游乐园/.venv
```

Local project symlink:

```text
market_novelty/.venv -> ../.venv
```

## Future Use

If this repo is reopened, use it as a market stress-test reference after the new
artificial-life project has a working population, inheritance, and lineage
system.

Recommended read order:

```text
docs/version_history.md
docs/market_benchmark_contract.md
docs/active_v3_benchmark_probe.md
```

The next active research line should not start from finance. It should start
from a clean artificial-life world where organism, inheritance, and lineage are
first-class concepts.
