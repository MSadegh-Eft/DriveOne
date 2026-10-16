#!/usr/bin/env python3
"""Evaluate deterministic controls on the exact Qwen group smoke subset.

The Qwen runner selects rankable groups in a log-balanced order and then caps
each candidate pool while preserving known positives and negatives.  This
script reuses those functions so the controls and Qwen receive identical rows.
Unknown candidates stay in the ranking pool and are never relabeled.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from driveone.eval.refav_metrics import run_control_suite

from train_qwen_refav_scorer import (  # noqa: E402
    limit_group_candidates,
    rankable,
    read_groups,
    select_groups,
)


def max_projected_area(candidate: dict[str, Any]) -> float:
    areas = []
    for box in candidate.get("projected_boxes", []):
        if not box:
            continue
        try:
            x0, y0, x1, y1 = [float(value) for value in box]
        except (TypeError, ValueError):
            continue
        areas.append(max(0.0, x1 - x0) * max(0.0, y1 - y0))
    return max(areas, default=0.0)


def as_control_rows(groups: list[dict[str, Any]], train_groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert group candidates to the flat row shape used by control metrics."""
    category_frequency = Counter(
        str(candidate.get("name", ""))
        for group in train_groups
        for candidate in group["candidates"]
    )
    rows: list[dict[str, Any]] = []
    for group in groups:
        for candidate in group["candidates"]:
            row = dict(candidate)
            row.update(
                {
                    "log_id": group["log_id"],
                    "prompt": group["prompt"],
                    "timestamp_ns": group["timestamp_ns"],
                    "projected_box": [
                        0.0,
                        0.0,
                        math.sqrt(max_projected_area(candidate)),
                        math.sqrt(max_projected_area(candidate)),
                    ]
                    if max_projected_area(candidate) > 0
                    else None,
                    "category_frequency": category_frequency.get(str(candidate.get("name", "")), 0),
                }
            )
            rows.append(row)
    return rows


def selected_rows(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    all_groups = read_groups(
        args.groups,
        max_groups_per_split=args.max_groups,
        rankable_only=args.rankable_only,
        read_all_for_cap=args.read_all_for_cap,
    )
    selected: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "validation", "test"):
        values = select_groups(all_groups, split, None)
        if args.rankable_only:
            values = [group for group in values if rankable(group)]
        values = select_groups(values, split, args.max_groups)
        selected[split] = [limit_group_candidates(group, args.max_candidates_per_group) for group in values]
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-groups", type=int, default=100)
    parser.add_argument("--max-candidates-per-group", type=int, default=4)
    parser.add_argument("--rankable-only", action="store_true")
    parser.add_argument("--read-all-for-cap", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    args = parser.parse_args()

    selected = selected_rows(args)
    result: dict[str, Any] = {
        "protocol": "qwen-group-controls-v1",
        "selection": {
            "max_groups": args.max_groups,
            "max_candidates_per_group": args.max_candidates_per_group,
            "rankable_only": args.rankable_only,
            "read_all_for_cap": args.read_all_for_cap,
            "source_groups": [str(path.resolve()) for path in args.groups],
        },
        "splits": {},
    }
    for split, groups in selected.items():
        # Fit category frequencies only on the training rows, never on the
        # validation or test labels.
        train_for_frequency = selected["train"]
        rows = as_control_rows(groups, train_for_frequency)
        control_result = run_control_suite(rows, seeds=args.seeds)
        result["splits"][split] = {
            "selected_group_count": len(groups),
            "rankable_group_count": sum(rankable(group) for group in groups),
            "candidate_count": sum(len(group["candidates"]) for group in groups),
            "positive_count": sum(candidate.get("label") == 0 for group in groups for candidate in group["candidates"]),
            "negative_count": sum(candidate.get("label") in (1, 2) for group in groups for candidate in group["candidates"]),
            "unknown_count": sum(candidate.get("label") is None for group in groups for candidate in group["candidates"]),
            "controls": control_result,
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
