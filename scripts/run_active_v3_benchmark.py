from __future__ import annotations
# ruff: noqa: E402

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))


METHODS = {
    "market_cyclic_replay_v3": {
        "script": "train_market_v3.py",
        "stem": "benchmark_v3_seed{seed}",
    },
    "market_motif_bootstrap_replay_v3": {
        "script": "train_bootstrap_v3.py",
        "stem": "bootstrap_v3_seed{seed}",
    },
    "market_motif_fast_replay_v3": {
        "script": "train_motif_fast_replay_v3.py",
        "stem": "motif_fast_v3_seed{seed}",
    },
    "market_cyclic_ecology_v3": {
        "script": "train_ecology_v3.py",
        "stem": "ecology_v3_seed{seed}",
    },
    "market_ecology_v3_instinct": {
        "script": "train_ecology_v3_main.py",
        "stem": "ecology_v3_main_seed{seed}",
    },
}

SUMMARY_METRICS = [
    "profit",
    "drawdown",
    "sharpe_like",
    "turnover",
    "motif_count",
    "niche_count",
    "score",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the active market v3 family under a unified budget.")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--seeds", default="7")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--encoder-window-size", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-seeds", type=int, default=5)
    parser.add_argument("--summary-name", default="active_v3_benchmark")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    methods = [method.strip() for method in args.methods.split(",") if method.strip()]
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]

    rows: list[dict[str, Any]] = []
    for method in methods:
        config = METHODS[method]
        script_path = ROOT / "scripts" / config["script"]
        for seed in seeds:
            stem = config["stem"].format(seed=seed)
            csv_path = ROOT / "outputs" / "reports" / f"{stem}.csv"
            meta_path = ROOT / "outputs" / "reports" / f"{stem}_meta.json"
            if not (args.skip_existing and csv_path.exists() and meta_path.exists()):
                command = [
                    sys.executable,
                    str(script_path),
                    "--generations",
                    str(args.generations),
                    "--population",
                    str(args.population),
                    "--seed",
                    str(seed),
                    "--window-size",
                    str(args.window_size),
                    "--encoder-window-size",
                    str(args.encoder_window_size),
                    "--max-steps",
                    str(args.max_steps),
                    "--eval-seeds",
                    str(args.eval_seeds),
                ]
                subprocess.run(command, check=True, cwd=ROOT)

            rows.append(_load_final_row(csv_path, meta_path, method, seed))

    summary_rows = _summarize(rows)
    report_dir = ROOT / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    detail_path = report_dir / f"{args.summary_name}.csv"
    summary_path = report_dir / f"{args.summary_name}_summary.csv"
    _write_csv(detail_path, rows)
    _write_csv(summary_path, summary_rows)
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")


def _load_final_row(csv_path: Path, meta_path: Path, method: str, seed: int) -> dict[str, Any]:
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    final_row = dict(rows[-1])
    with meta_path.open() as handle:
        metadata = json.load(handle)
    final_row["method"] = method
    final_row["seed"] = seed
    final_row["state_space"] = metadata.get("state_space", "")
    final_row["eval_seeds"] = metadata.get("eval_seeds", "")
    final_row["env_max_steps"] = metadata.get("env_max_steps", "")
    final_row["window_size"] = metadata.get("window_size", "")
    final_row["encoder_window_size"] = metadata.get("encoder_window_size", "")
    final_row["report_file"] = csv_path.name
    return final_row


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = sorted({str(row["method"]) for row in rows})
    output = []
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        summary: dict[str, Any] = {
            "method": method,
            "runs": len(method_rows),
            "state_space": method_rows[0].get("state_space", "") if method_rows else "",
            "eval_seeds": method_rows[0].get("eval_seeds", "") if method_rows else "",
            "env_max_steps": method_rows[0].get("env_max_steps", "") if method_rows else "",
        }
        for metric in SUMMARY_METRICS:
            values = [_to_float(row.get(metric, "")) for row in method_rows if row.get(metric, "") != ""]
            summary[f"{metric}_mean"] = mean(values) if values else ""
            summary[f"{metric}_std"] = pstdev(values) if len(values) > 1 else 0.0 if values else ""
        output.append(summary)
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_fieldnames(rows))
        writer.writeheader()
        writer.writerows(rows)


def _fieldnames(rows: list[dict[str, Any]]) -> list[str]:
    ordered = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in ordered:
                ordered.append(key)
    return ordered


def _to_float(value: object) -> float:
    if not isinstance(value, int | float | str):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


if __name__ == "__main__":
    main()
