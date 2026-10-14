#!/usr/bin/env python3
"""Export the official RefAV causal pool with all seven camera views."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from driveone.data.refav_multiview_export import (  # noqa: E402
    RING_CAMERAS,
    build_multiview_groups,
    load_source_rows,
    load_tracker_index,
    read_groups,
    sha256_file,
    write_multiview_export,
)
from driveone.data.refav_baseline_export import BaselineExportError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--sensor-root", type=Path, required=True)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--split-plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    args = parser.parse_args()
    start = time.perf_counter()
    groups = read_groups(args.audit_dir / "groups.jsonl", "le3de2e_causal")
    if not groups:
        raise SystemExit("No causal groups found")
    split_plan = json.loads(args.split_plan.read_text(encoding="utf-8"))
    owners = {str(log): str(split) for split, logs in split_plan["splits"].items() for log in logs}
    if len(owners) != len({str(group["log_id"]) for group in groups}):
        raise SystemExit("Split plan does not cover exactly the selected logs")
    if any(owners.get(str(group["log_id"])) != str(group["split"]) for group in groups):
        raise SystemExit("Group split disagrees with split plan")
    logs = sorted({str(group["log_id"]) for group in groups})
    source_rows = load_source_rows(args.audit_dir, logs, "le3de2e_causal")
    tracker_index = load_tracker_index(args.tracker, logs)
    exported, details = build_multiview_groups(
        groups=groups, source_rows=source_rows, sensor_root=args.sensor_root,
        tracker_index=tracker_index, shuffle_seed=args.shuffle_seed,
    )
    output_paths = write_multiview_export(exported, args.output_dir)
    manifest = {
        "protocol": "refav-frozen-pooled-multiview-v1",
        "source": "le3de2e_causal",
        "audit_dir": str(args.audit_dir.resolve()),
        "audit_report": str((args.audit_dir / "candidate_source_audit.json").resolve()),
        "audit_report_sha256": sha256_file(args.audit_dir / "candidate_source_audit.json"),
        "groups_path": str((args.audit_dir / "groups.jsonl").resolve()),
        "groups_sha256": sha256_file(args.audit_dir / "groups.jsonl"),
        "tracker": str(args.tracker.resolve()),
        "tracker_sha256": sha256_file(args.tracker),
        "split_plan": str(args.split_plan.resolve()),
        "split_plan_sha256": sha256_file(args.split_plan),
        "sensor_root": str(args.sensor_root.resolve()),
        "camera_names": list(RING_CAMERAS),
        "camera_tolerance_ms": 100,
        "candidate_pool": {
            "construction": "read causal pool before prompt labels and camera features",
            "hash_checked_before_attachment": True,
            "candidate_membership_changed": False,
            "candidate_order": "stable per-group shuffle after all fields are attached",
        },
        "unknown_labels": "retained as null; omitted from BCE loss",
        "details": details,
        "outputs": output_paths,
        "adapter_elapsed_seconds": time.perf_counter() - start,
    }
    path = args.output_dir / "refav_multiview_export_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaselineExportError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
