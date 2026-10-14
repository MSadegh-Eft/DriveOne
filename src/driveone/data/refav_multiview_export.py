"""Build a seven-camera, prompt-expanded RefAV export.

The source candidate pool is checked before prompts, labels, camera frames, or
model fields are attached.  This keeps the all-camera experiment comparable to
the earlier fixed-front-camera baseline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from .refav_baseline_export import (
    BaselineExportError,
    _ego_translation,
    _json,
    _pose_table,
    load_source_rows,
    load_tracker_index,
    read_groups,
    sha256_file,
    stable_group_seed,
)
from .refav_candidate_sources import pool_hash


RING_CAMERAS = (
    "ring_front_center", "ring_front_left", "ring_front_right",
    "ring_rear_left", "ring_rear_right", "ring_side_left", "ring_side_right",
)
MAX_CAMERA_DELTA_NS = 100_000_000


def _camera_entries(row: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    value = row.get("camera_projections")
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise BaselineExportError("camera_projections must be a list or JSON list")
    entries = {str(item.get("camera_name")): item for item in value}
    missing = [name for name in RING_CAMERAS if name not in entries]
    if missing:
        raise BaselineExportError(f"Missing ring cameras: {missing}")
    for name in RING_CAMERAS:
        item = entries[name]
        if not item.get("image_path"):
            raise BaselineExportError(f"Missing image path for {name}")
        if abs(int(item.get("timestamp_delta_ns", 0))) > MAX_CAMERA_DELTA_NS:
            raise BaselineExportError(f"{name} frame is outside the 100 ms policy")
        if not Path(str(item["image_path"])).is_file():
            raise BaselineExportError(f"Missing camera image: {item['image_path']}")
    return {name: entries[name] for name in RING_CAMERAS}


def _frame_manifest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first = _camera_entries(rows[0])
    output = []
    for name in RING_CAMERAS:
        item = first[name]
        for row in rows[1:]:
            other = _camera_entries(row)[name]
            if (str(other["image_path"]), int(other["image_timestamp_ns"])) != (str(item["image_path"]), int(item["image_timestamp_ns"])):
                raise BaselineExportError(f"Camera frame differs within a timestamp for {name}")
        output.append({
            "camera_name": name,
            "image_path": str(item["image_path"]),
            "image_timestamp_ns": int(item["image_timestamp_ns"]),
            "timestamp_delta_ns": int(item["timestamp_delta_ns"]),
        })
    return output


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(_json(value), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_source_group(rows: list[dict[str, Any]], group: Mapping[str, Any]) -> None:
    expected = int(group["candidate_count"])
    if len(rows) != expected or len(group["labels"]) != expected:
        raise BaselineExportError("Candidate and label lengths disagree")
    keys = [(str(row["log_id"]), int(row["timestamp_ns"]), str(row["track_id"])) for row in rows]
    if keys != sorted(keys, key=lambda value: value[2]) or len(set(keys)) != len(keys):
        raise BaselineExportError("Source candidates are not unique and sorted")
    digest = pool_hash(rows)
    if digest != str(group["pool_hash"]):
        raise BaselineExportError(f"Pool hash mismatch: {digest} != {group['pool_hash']}")


def build_multiview_groups(
    *,
    groups: list[dict[str, Any]],
    source_rows: Mapping[str, list[dict[str, Any]]],
    sensor_root: Path,
    tracker_index: Mapping[tuple[str, int, str], Mapping[str, Any]],
    shuffle_seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach all seven camera frames without changing candidate membership."""
    by_time: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for log_id, rows in source_rows.items():
        for row in rows:
            by_time[(str(log_id), int(row["timestamp_ns"]))] = []
        for row in rows:
            by_time[(str(log_id), int(row["timestamp_ns"]))].append(row)
    poses: dict[str, Any] = {}
    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for group in groups:
        log_id = str(group["log_id"])
        timestamp = int(group["timestamp_ns"])
        prompt = str(group["prompt"])
        group_key = (log_id, prompt, timestamp)
        if group_key in seen:
            raise BaselineExportError(f"Duplicate group: {group_key}")
        seen.add(group_key)
        rows = list(by_time.get((log_id, timestamp), ()))
        _validate_source_group(rows, group)
        if log_id not in poses:
            poses[log_id] = _pose_table(sensor_root / log_id)
        if timestamp not in poses[log_id].index:
            raise BaselineExportError(f"Missing pose for {log_id}/{timestamp}")
        frame_manifest = _frame_manifest(rows)
        pose = poses[log_id].loc[timestamp]
        candidates = []
        for source_row, label in zip(rows, group["labels"]):
            key = (log_id, timestamp, str(source_row["track_id"]))
            tracker = tracker_index.get(key)
            if tracker is None:
                raise BaselineExportError(f"Missing tracker row: {key}")
            if tracker["tracker_name"] != str(source_row["name"]) or abs(float(tracker["tracker_score"]) - float(source_row["score"])) > 1e-5:
                raise BaselineExportError(f"Tracker/source mismatch: {key}")
            projections = _camera_entries(source_row)
            boxes = [projections[name].get("box") for name in RING_CAMERAS]
            candidate = {
                "track_id": str(source_row["track_id"]),
                "label": None if label is None else int(label),
                "match_status": "UNKNOWN" if label is None else "MATCHED_ANNOTATED",
                "name": str(source_row["name"]),
                "raw_tracker_label": int(tracker["raw_tracker_label"]),
                "score": float(source_row["score"]),
                "distance_m": float(source_row["distance_m"]),
                "size": list(source_row["size"]),
                "city_translation_m": list(source_row["translation_m"]),
                "translation_m": _ego_translation(source_row["translation_m"], pose),
                "synthetic_ego": bool(source_row.get("synthetic_ego", False)),
                "projected_boxes": boxes,
                "projection_masks": [box is not None for box in boxes],
            }
            candidates.append(candidate)
        order = __import__("numpy").random.default_rng(stable_group_seed(shuffle_seed, group_key)).permutation(len(candidates))
        candidates = [candidates[int(index)] for index in order]
        output.append({
            "log_id": log_id,
            "timestamp_ns": timestamp,
            "prompt": prompt,
            "standard_split": str(group["split"]),
            "prompt_split": str(group.get("prompt_split", "")),
            "joint_holdout_eligible": bool(group.get("joint_holdout_eligible", False)),
            "pool_hash": str(group["pool_hash"]),
            "candidate_count": len(candidates),
            "camera_names": list(RING_CAMERAS),
            "camera_frames": frame_manifest,
            "camera_frame_hash": _canonical_hash(frame_manifest),
            "candidates": candidates,
        })
    output.sort(key=lambda value: (value["log_id"], value["timestamp_ns"], value["prompt"]))
    details = {
        "source": "le3de2e_causal",
        "camera_names": list(RING_CAMERAS),
        "group_count": len(output),
        "source_pool_hashes_unchanged": True,
        "candidate_membership_changed": False,
        "camera_frame_hash": _canonical_hash([
            {"log_id": value["log_id"], "timestamp_ns": value["timestamp_ns"], "hash": value["camera_frame_hash"]}
            for value in output
        ]),
    }
    return output, details


def write_multiview_export(groups: Iterable[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for group in groups:
        by_split.setdefault(str(group["standard_split"]), []).append(group)
    outputs = {}
    for split, values in by_split.items():
        path = output_dir / f"refav_multiview_{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for value in values:
                handle.write(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
        outputs[split] = {"path": str(path), "sha256": sha256_file(path), "group_count": len(values)}
    return outputs
