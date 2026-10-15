"""Planning and inventory helpers for a selected-log RefAV expansion.

The expansion deliberately works at log level.  A log is either assigned to
train, validation, or test, and the assignment is saved before any model run.
The prompt strings may still overlap between log splits; the later prompt
holdout solver must report and handle that explicitly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

RING_CAMERAS = (
    "ring_front_center", "ring_front_left", "ring_front_right",
    "ring_rear_left", "ring_rear_right", "ring_side_left", "ring_side_right",
)
SPLITS = ("train", "validation", "test")
REQUIRED_METADATA = (
    "city_SE3_egovehicle.feather",
    "calibration/intrinsics.feather",
    "calibration/egovehicle_SE3_sensor.feather",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(seed: int, split: str, log_id: str) -> str:
    return hashlib.sha256(f"{seed}:{split}:{log_id}".encode("utf-8")).hexdigest()


def normalize_prompt(value: str) -> str:
    return " ".join(str(value).casefold().split())


def annotation_log_ids(annotation_path: Path) -> tuple[list[str], dict[str, set[str]]]:
    """Return sorted logs and their exact prompt sets from the official Feather."""
    import pandas as pd

    frame = pd.read_feather(annotation_path, columns=["log_id", "prompt"])
    frame = frame.drop_duplicates()
    prompt_sets = {
        str(log_id): {str(prompt) for prompt in rows["prompt"].tolist()}
        for log_id, rows in frame.groupby("log_id", sort=True)
    }
    return sorted(prompt_sets), prompt_sets


def tracker_log_ids(tracker_path: Path) -> list[str]:
    """Read only the top-level log keys from the pinned local tracker pickle."""
    import pickle

    with tracker_path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, Mapping):
        raise ValueError("Tracker pickle must contain a mapping keyed by log_id")
    return sorted(str(key) for key in value)


def _complete_metadata(log_root: Path) -> bool:
    return all((log_root / relative).is_file() for relative in REQUIRED_METADATA)


def inventory_log(log_root: Path, log_id: str, *, hash_images: bool = False) -> dict[str, Any]:
    """Inventory one local sensor log without opening image pixels."""
    camera_counts: dict[str, int] = {}
    image_bytes = 0
    image_records: list[dict[str, Any]] = []
    for camera in RING_CAMERAS:
        paths = sorted((log_root / "sensors" / "cameras" / camera).glob("*.jpg"))
        camera_counts[camera] = len(paths)
        for path in paths:
            stat = path.stat()
            record: dict[str, Any] = {
                "path": str(path.relative_to(log_root)),
                "size_bytes": stat.st_size,
            }
            image_bytes += stat.st_size
            if hash_images:
                record["sha256"] = sha256_file(path)
            image_records.append(record)
    metadata: dict[str, Any] = {}
    for relative in REQUIRED_METADATA:
        path = log_root / relative
        metadata[relative] = {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
        }
    map_files = sorted((log_root / "map").glob("*"))
    map_records = [
        {
            "path": str(path.relative_to(log_root)),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in map_files
        if path.is_file()
    ]
    image_payload = json.dumps(image_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "log_id": log_id,
        "root": str(log_root.resolve()),
        "camera_counts": camera_counts,
        "all_seven_cameras": all(camera_counts[name] > 0 for name in RING_CAMERAS),
        "metadata_complete": _complete_metadata(log_root),
        "map_file_count": len(map_records),
        "map_files": map_records,
        "metadata": metadata,
        "image_count": sum(camera_counts.values()),
        "image_bytes": image_bytes,
        "image_inventory_sha256": hashlib.sha256(image_payload).hexdigest(),
        "images_hashed": hash_images,
        "complete_for_refav_projection": (
            all(camera_counts[name] > 0 for name in RING_CAMERAS)
            and _complete_metadata(log_root)
            and bool(map_records)
        ),
        "image_records": image_records if hash_images else None,
    }


def _preserved_assignments(preserved_plan: Mapping[str, Any] | None) -> dict[str, str]:
    assignments: dict[str, str] = {}
    if not preserved_plan:
        return assignments
    for split in SPLITS:
        for log_id in preserved_plan.get("splits", {}).get(split, []):
            log = str(log_id)
            if log in assignments and assignments[log] != split:
                raise ValueError(f"Preserved plan assigns {log} to multiple splits")
            assignments[log] = split
    return assignments


def build_log_plan(
    *,
    annotation_logs: Iterable[str],
    tracker_logs: Iterable[str],
    local_inventory: Mapping[str, Mapping[str, Any]],
    preserved_plan: Mapping[str, Any] | None = None,
    counts: Mapping[str, int] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Select a deterministic log-disjoint 24/8/8-style expansion plan.

    Existing preserved logs keep their old split.  Remaining complete local
    logs are consumed before missing logs, so rerunning the plan does not
    discard already downloaded data.  Prompt overlap is measured and reported;
    it is not silently treated as a valid language holdout.
    """
    target = {split: int((counts or {}).get(split, value)) for split, value in {
        "train": 24, "validation": 8, "test": 8,
    }.items()}
    if sum(target.values()) <= 0 or any(value <= 0 for value in target.values()):
        raise ValueError("Each split target must be positive")
    annotation_set = {str(value) for value in annotation_logs}
    tracker_set = {str(value) for value in tracker_logs}
    eligible = sorted(annotation_set & tracker_set)
    preserved = _preserved_assignments(preserved_plan)
    if any(log not in eligible for log in preserved):
        missing = sorted(log for log in preserved if log not in eligible)
        raise ValueError(f"Preserved logs are absent from the official sources: {missing}")

    assignment: dict[str, str] = {}
    for split in SPLITS:
        for log in sorted(log for log, owner in preserved.items() if owner == split):
            if len([x for x, owner in assignment.items() if owner == split]) < target[split]:
                assignment[log] = split
    remaining = [log for log in eligible if log not in assignment]

    def add_to_split(split: str, candidates: list[str]) -> None:
        needed = target[split] - sum(owner == split for owner in assignment.values())
        available = [log for log in candidates if log not in assignment]
        for log in sorted(available, key=lambda value: stable_key(seed, split, value))[:needed]:
            assignment[log] = split

    local_complete = [
        log for log in remaining
        if bool(local_inventory.get(log, {}).get("complete_for_refav_projection", False))
    ]
    local_missing = [log for log in remaining if log not in set(local_complete)]
    # Fill each split with local logs first, then source-available logs.  This
    # preserves the old pilot while making the extra download set explicit.
    for split in SPLITS:
        add_to_split(split, local_complete)
    for split in SPLITS:
        add_to_split(split, local_missing)
    if len(assignment) != sum(target.values()):
        raise ValueError(
            f"Could select {len(assignment)} logs but need {sum(target.values())}; "
            f"official eligible logs={len(eligible)}"
        )

    split_logs = {split: sorted(log for log, owner in assignment.items() if owner == split) for split in SPLITS}
    selected_local_complete = sorted(
        log for log in assignment
        if bool(local_inventory.get(log, {}).get("complete_for_refav_projection", False))
    )
    prompt_sets: dict[str, set[str]] = {}
    # The caller may add prompt sets after planning.  Keep this field explicit
    # so later scripts cannot mistake log disjointness for prompt holdout.
    overlap: dict[str, int] = {}
    return {
        "version": "driveone-refav-selected-logs-v1",
        "seed": seed,
        "target_counts": target,
        "splits": split_logs,
        "all_selected_logs": sorted(assignment),
        "source_eligible_log_count": len(eligible),
        "source_eligible_logs": eligible,
        "preserved_assignments": preserved,
        "local_complete_logs_used": selected_local_complete,
        "logs_to_download": sorted(set(assignment) - set(selected_local_complete)),
        "prompt_holdout": {
            "status": "PENDING_GROUP_EXPORT",
            "log_split_is_not_prompt_holdout": True,
            "normalized_prompt_overlap": overlap,
            "prompt_sets": prompt_sets,
        },
    }
