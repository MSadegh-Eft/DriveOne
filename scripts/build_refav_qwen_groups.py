#!/usr/bin/env python3
"""Convert repaired RefAV rows into Qwen-compatible group JSONL files.

This step does not change candidate membership.  It only groups the already
repaired candidate rows by ``(log_id, prompt, timestamp_ns)`` and attaches the
fixed seven-camera frame manifest.  Unknown labels remain JSON ``null``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from driveone.data.refav_expansion import RING_CAMERAS, sha256_file  # noqa: E402


def json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if hasattr(value, "tolist"):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    return str(value)


def parse_projections(value: Any) -> dict[str, dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    # pandas/pyarrow may materialize a nested Feather list as a NumPy array.
    # Normalize it before validating the camera records.
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise ValueError("camera_projections is not a list")
    result = {str(item["camera_name"]): json_value(item) for item in value}
    missing = [camera for camera in RING_CAMERAS if camera not in result]
    if missing:
        raise ValueError(f"camera_projections misses {missing}")
    return result


def frame_timestamp_ns(frame: dict[str, Any]) -> int | None:
    """Return the exact frame timestamp, avoiding float precision loss."""
    path = frame.get("image_path")
    if path:
        try:
            return int(Path(str(path)).stem)
        except ValueError:
            pass
    value = frame.get("image_timestamp_ns")
    return None if value is None else int(value)


def canonical_pool_hash(rows: list[dict[str, Any]]) -> str:
    fields = []
    for row in rows:
        fields.append({
            "log_id": str(row["log_id"]),
            "timestamp_ns": int(row["timestamp_ns"]),
            "track_id": str(row["track_id"]),
            "name": str(row["name"]),
            "translation_m": json_value(row.get("translation_m")),
            "size": json_value(row.get("size")),
            "yaw": json_value(row.get("yaw")),
            "score": json_value(row.get("score", row.get("tracker_score"))),
        })
    fields.sort(key=lambda item: (item["log_id"], item["timestamp_ns"], item["track_id"]))
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_group(key: tuple[str, str, int], frame) -> dict[str, Any]:
    log_id, prompt, timestamp_ns = key
    rows = [row for row in frame.to_dict("records")]
    rows.sort(key=lambda row: (int(row.get("candidate_ordinal", 0)), str(row["track_id"])))
    projections = parse_projections(rows[0]["camera_projections"])
    camera_frames = []
    for camera in RING_CAMERAS:
        first = projections[camera]
        for row in rows[1:]:
            other = parse_projections(row["camera_projections"])[camera]
            if str(other.get("image_path")) != str(first.get("image_path")):
                raise ValueError(f"Camera frame differs within group {key}: {camera}")
        camera_frames.append({
            "camera_name": camera,
            "image_path": (
                None if first.get("image_path") is None else str(first.get("image_path"))
            ),
            "image_timestamp_ns": frame_timestamp_ns(first),
            "timestamp_delta_ns": (
                None
                if first.get("timestamp_delta_ns") is None
                else int(first.get("timestamp_delta_ns"))
            ),
        })

    candidates = []
    for row in rows:
        row_projections = parse_projections(row["camera_projections"])
        boxes = [json_value(row_projections[camera].get("projected_box")) for camera in RING_CAMERAS]
        label = row.get("label")
        label = None if label is None or (isinstance(label, float) and math.isnan(label)) else int(label)
        name = str(row.get("name", ""))
        candidates.append({
            "track_id": str(row["track_id"]),
            "label": label,
            "match_status": str(row.get("match_status", "UNKNOWN")),
            "name": name,
            "raw_tracker_label": int(row.get("tracker_label", row.get("raw_tracker_label", -1))),
            "score": float(row.get("score", row.get("tracker_score", 0.0))),
            "distance_m": float(row.get("distance_m", 0.0)),
            "size": json_value(row.get("size")),
            "city_translation_m": json_value(row.get("translation_m")),
            "translation_m": json_value(row.get("ego_translation_m")),
            "synthetic_ego": name == "EGO_VEHICLE",
            "projected_boxes": boxes,
            "projection_masks": [box is not None for box in boxes],
            "match_distance_m": json_value(row.get("match_distance_m")),
        })
    return {
        "log_id": log_id,
        "timestamp_ns": timestamp_ns,
        "prompt": prompt,
        "candidate_ids": [candidate["track_id"] for candidate in candidates],
        "candidate_labels": [candidate["label"] for candidate in candidates],
        "candidate_count": len(candidates),
        "candidate_pool_hash": canonical_pool_hash(rows),
        "standard_split": "",
        "prompt_split": "",
        "camera_names": list(RING_CAMERAS),
        "camera_frames": camera_frames,
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repaired", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--logs", nargs="*", help="Optional subset; defaults to every log in the plan")
    args = parser.parse_args()

    import pandas as pd
    from rich.console import Console
    from tqdm import tqdm

    console = Console()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    owners = {str(log): split for split, logs in plan["splits"].items() for log in logs}
    logs = sorted(set(args.logs or owners))
    missing = sorted(set(logs) - set(owners))
    if missing:
        raise SystemExit(f"Logs are absent from the selected plan: {missing}")
    console.print(f"[cyan]Reading repaired rows for {len(logs)} logs[/cyan]")
    required = [
        "log_id", "prompt", "timestamp_ns", "track_id", "candidate_ordinal",
        "name", "tracker_label", "tracker_score", "score", "translation_m",
        "ego_translation_m", "size", "yaw", "distance_m", "label",
        "match_status", "camera_projections", "match_distance_m",
    ]
    frame = pd.read_feather(args.repaired, columns=required)
    frame = frame[frame["log_id"].astype(str).isin(logs)].copy()
    if frame.empty:
        raise SystemExit("No repaired rows remain after log filtering")
    if frame.duplicated(["log_id", "prompt", "timestamp_ns", "track_id"]).any():
        raise SystemExit("Duplicate candidate keys found in repaired rows")

    grouped = list(frame.groupby(["log_id", "prompt", "timestamp_ns"], sort=True))
    groups: list[dict[str, Any]] = []
    for key, rows in tqdm(grouped, desc="Build Qwen groups", unit="group"):
        group = build_group((str(key[0]), str(key[1]), int(key[2])), rows)
        group["standard_split"] = owners[group["log_id"]]
        groups.append(group)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for split in ("train", "validation", "test"):
        values = [group for group in groups if group["standard_split"] == split]
        path = args.output_dir / f"refav_qwen_{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for value in values:
                handle.write(json.dumps(json_value(value), sort_keys=True, separators=(",", ":")) + "\n")
        outputs[split] = {"path": str(path), "group_count": len(values), "sha256": sha256_file(path)}
        console.print(f"[green]{split}[/green]: {len(values):,} groups -> {path}")

    manifest = {
        "version": "driveone-refav-qwen-groups-v1",
        "repaired": str(args.repaired.resolve()),
        "repaired_sha256": sha256_file(args.repaired),
        "plan": str(args.plan.resolve()),
        "plan_sha256": sha256_file(args.plan),
        "logs": logs,
        "group_count": len(groups),
        "unknown_candidate_count": sum(candidate["label"] is None for group in groups for candidate in group["candidates"]),
        "candidate_pool_hashes_label_independent": True,
        "outputs": outputs,
        "camera_policy": {"camera_names": list(RING_CAMERAS), "out_of_view_candidates_retained": True},
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    console.print(f"[green]Wrote group manifest:[/green] {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
