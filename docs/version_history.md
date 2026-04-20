# Version History

This document records the current understanding of the market project's version
line.

Unlike the Maze project, this repo did not begin with git checkpoints. The
early history was preserved manually under `versions/`. The recent history now
starts to be recorded by normal git commits.

## Phase 1: Manual Snapshot Era

These version folders predate git history in this repository.

### `v1_baseline`

Source:

- `versions/v1_baseline/ecology.py`

Idea:

```text
basic niche archive + motif bank in a synthetic market setting
```

What it introduced:

- market-specific behavioral descriptors;
- a first niche archive for direction, activity, and volatility;
- a simple motif bank for successful short patterns.

Lesson:

The project successfully translated the Maze ecology idea into a market domain,
but the market objective was still crude and the project had not yet separated
benchmarking from algorithm exploration.

### `v2_specialist`

Source:

- `versions/v2_specialist/ecology_v2_v1_frozen.py`

Idea:

```text
save regime specialists instead of only generic profitable agents
```

What it introduced:

- regime-aware niches;
- regime-specific retrieval of experts;
- crowding penalties to reduce overpopulation in easy niches.

Lesson:

The project recognized that market generality is not only "one agent performs
well on average," but also "useful specialists survive in different weather."

### `v2_2_explorer`

Source:

- `versions/v2_2_explorer/ecology_v2_2_quest_failed.py`

Idea:

```text
let curiosity keep weak but novel agents alive longer
```

What it introduced:

- novelty-score blending;
- stagnation tracking by niche age;
- mutation pressure driven by exploration failure.

Lesson:

Pure specialization was not enough. The project started testing whether the
market needed a more explicit exploration branch rather than only better niche
sorting.

### `v2_3_synergy`

Source:

- `versions/v2_3_synergy/ecology_v2_3.py`

Idea:

```text
teachers and scouts should coexist
```

What it introduced:

- teacher-student sampling roles;
- trajectory retention for successful elites;
- discovery bonus and metabolic pressure.

Lesson:

The repo moved closer to the same research question that later dominated Maze:

```text
how can successful structure be preserved and reused instead of only selected?
```

### `v3_prudent`

Source:

- `versions/v3_prudent/ecology_v3.py`

Idea:

```text
profit must dominate curiosity
```

What it introduced:

- "merchant" bias;
- survival-instinct style blended scoring;
- eviction of niches that cannot maintain profitable elites.

Lesson:

This was the clearest market-specific correction so far. In the market domain,
novelty cannot be allowed to outrank survival for very long.

## Phase 2: Git Era

The repository was later initialized with git and the active v3 lines were
brought under version discipline.

### `b12e147 Initialize market novelty repo and stabilize v3 baseline`

Added:

- git initialization and repo discipline;
- `README.md`, `.gitignore`, `docs/versioning.md`, `outputs/README.md`;
- corrected project metadata in `pyproject.toml`;
- deterministic agent cloning fix;
- repaired `scripts/train_market_v3.py` benchmark output path and row handling;
- first reproducibility tests in `tests/test_reproducibility.py`.

Smoke result:

```text
train_market_v3.py ran end to end
and wrote contract-shaped CSV plus checkpoint output
```

Lesson:

Before serious market research could continue, the project needed to become a
real repository instead of a loose local experiment folder.

### `37efaca Align active market v3 scripts to benchmark contract`

Added:

- shared report helpers in `src/market/reporting.py`;
- aligned output and metadata handling for:
  - `scripts/train_market_v3.py`
  - `scripts/train_bootstrap_v3.py`
  - `scripts/train_motif_fast_replay_v3.py`
  - `scripts/train_ecology_v3.py`
  - `scripts/train_ecology_v3_main.py`
- focused quality-check scope for the active v3 baseline family.

Smoke result:

The following active scripts were run in small smoke form and completed:

- `train_market_v3.py`
- `train_motif_fast_replay_v3.py`
- `train_ecology_v3.py`
- `train_ecology_v3_main.py`

They now write:

- `reports/*.csv`
- `reports/*_meta.json`
- method-specific checkpoints

Lesson:

The repo is still not fully cleaned, but the active v3 family now speaks one
engineering language. That is enough to begin disciplined market comparison.

### `337fdd3 Align lockfile for shared environment`

Added:

- corrected `uv.lock` for the market project itself;
- shared playground virtualenv compatibility;
- `.venv` symlink ignore handling.

Lesson:

The project can remain runnable as an archived reference without carrying a
separate duplicated virtual environment.

### Untagged: `project closure`

Recorded:

- the decision to archive this repo as a market-domain stress-test reference;
- the final project-closure document;
- the decision not to continue market-first algorithm development as the active
  research line.

Final answer:

```text
Market Novelty produced useful domain lessons.
It did not establish a persistent artificial-life population system.
It should not be the foundation of the next project.
```

Lesson:

Finance should return later as a difficult habitat, not as the starting point.
The next project should first make organism, inheritance, and lineage mechanics
visible in a cleaner world.

## Current State

Current branch:

```text
experiment/active-v3-benchmark
```

Current latest archived commit before closure docs:

```text
337fdd3 Align lockfile for shared environment
```

Current active comparison set:

- `market_cyclic_replay_v3`
- `market_motif_bootstrap_replay_v3`
- `market_motif_fast_replay_v3`
- `market_cyclic_ecology_v3`
- `market_ecology_v3_instinct`

## Strategic Lessons So Far

1. Market agents need explicit reporting discipline earlier than maze agents
   did, because profit claims are too easy to overstate.
2. Curiosity matters, but in markets it must stay subordinate to survival and
   profit for long.
3. Regime structure is central. Specialist logic and niche logic are not
   optional embellishments here.
4. The current repo was too fragmented to support serious iteration until the
   active v3 scripts were aligned.

Archive document:

```text
docs/project_closure_2026-04-20.md
```

## Recommended Next Direction

Do not continue optimizing this repo as the main research line.

Keep it as a reference for:

```text
regime-aware habitats
survival-pressure metrics
market reporting contracts
failure cases where novelty and profit conflict
```

The next active project should begin with artificial-life population ontology,
not financial reward optimization.
