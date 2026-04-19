from __future__ import annotations

import csv
import json
import pickle
from pathlib import Path
from typing import Any


def write_market_report(
    output_root: Path,
    stem: str,
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / f"{stem}.csv"
    meta_path = output_root / f"{stem}_meta.json"

    if rows:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with meta_path.open("w") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)

    return csv_path, meta_path


def save_agent_checkpoint(output_root: Path, filename: str, agent: Any) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_root / filename
    with checkpoint_path.open("wb") as handle:
        pickle.dump(agent, handle)
    return checkpoint_path
