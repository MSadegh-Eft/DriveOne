#!/usr/bin/env python3
"""Demonstrate existing ranking controls on synthetic, distributable inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from driveone.eval.refav_metrics import run_control_suite  # noqa: E402


def main() -> int:
    records = json.loads((ROOT / "examples" / "ranking_candidates.json").read_text())
    result = run_control_suite(records, seeds=[0])
    print("SYNTHETIC DEMO — these are not RefAV or model results.\n")
    print("Labels: 0 = referred, 1 = related, 2 = other, null = unknown.")
    print(f"Rows: {len(records)}; unknown labels retained: {sum(r['label'] is None for r in records)}\n")
    print(f"{'Control':<23} {'Operational mAP':>16} {'Known-only mAP':>16} {'Recall@1':>10}")
    for name in ("random", "tracker_score", "candidate_distance", "projected_box_area", "oracle"):
        metrics = result["results"][f"{name}:seed_0"]
        print(f"{name:<23} {metrics['mean_average_precision']:16.4f} "
              f"{metrics['labeled_only_mean_average_precision']:16.4f} "
              f"{metrics['recall_at_1']:10.4f}")
    print("\nIn synthetic-a the tracker puts an unknown object first. It stays in the")
    print("operational ranking; the known-only diagnostic excludes it. Neither")
    print("calculation establishes the unknown object's true relevance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
