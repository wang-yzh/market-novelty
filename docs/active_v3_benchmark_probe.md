# Active V3 Benchmark Probe

## Purpose

This probe is the first aligned comparison pass across the active market v3
family after the repository and reporting cleanup.

It is intentionally small.

The goal is not to make a strong market-performance claim yet. The goal is to
answer a narrower question:

```text
Can the active v3 family now be run under the same external budget
and produce comparable contract-shaped outputs?
```

## Comparison Set

The active methods in this probe are:

- `market_cyclic_replay_v3`
- `market_motif_bootstrap_replay_v3`
- `market_motif_fast_replay_v3`
- `market_cyclic_ecology_v3`
- `market_ecology_v3_instinct`

## Aligned Budget

Command:

```bash
.venv/bin/python scripts/run_active_v3_benchmark.py \
  --seeds 7 \
  --generations 2 \
  --population 6 \
  --max-steps 200 \
  --eval-seeds 5 \
  --summary-name active_v3_benchmark_probe
```

The runner now enforces a shared external budget:

- same `seed`
- same `generations`
- same `population`
- same `max_steps`
- same `eval_seeds`

## Result

Summary file:

- `outputs/reports/active_v3_benchmark_probe_summary.csv`

Per-run detail:

- `outputs/reports/active_v3_benchmark_probe.csv`

Probe summary:

| Method | Profit | Drawdown | Sharpe-like | Turnover | Niches | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `market_cyclic_ecology_v3` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `11` | `0.1000` |
| `market_ecology_v3_instinct` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `14` | `0.0000` |
| `market_motif_bootstrap_replay_v3` | `-0.1391` | `0.1391` | `-0.1600` | `0.0328` | `0` | `-0.1391` |
| `market_motif_fast_replay_v3` | `-0.2889` | `0.2889` | `-0.3265` | `0.1114` | `0` | `0.2471` |
| `market_cyclic_replay_v3` | `-0.3488` | `0.3488` | `-0.3513` | `0.1251` | `0` | `-0.1488` |

## Interpretation

This probe succeeded as an engineering alignment check:

1. all five active v3 methods ran successfully under one external budget;
2. all five wrote contract-shaped rows;
3. all five wrote metadata files;
4. all five wrote checkpoints into method-specific checkpoint directories.

That is a real improvement over the earlier state of the repo.

But the probe also exposed the next alignment issue:

```text
the reporting budget is aligned
the row schema is aligned
the `score` field is still not fully semantically aligned
```

Why:

- some methods report score very close to raw profit;
- some ecology methods include niche/survival bonus terms;
- `market_motif_fast_replay_v3` currently reports a positive score despite
  negative profit because its internal fitness function is different.

So for now, cross-method comparison should prioritize:

- `profit`
- `drawdown`
- `sharpe_like`
- `turnover`
- `niche_count`
- `motif_count`

and treat `score` as:

```text
method-local fitness, not yet a fully comparable benchmark number
```

## Next Step

The next alignment pass should unify one of these:

1. define a benchmark-facing external composite score shared by all active
   methods; or
2. formally downgrade `score` to a method-local diagnostic and stop using it as
   a cross-method ranking column.

Only after that should larger market benchmark claims be taken seriously.
