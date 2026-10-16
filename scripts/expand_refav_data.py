#!/usr/bin/env python3
"""Plan, download, and verify a selected RefAV sensor-log expansion.

The default operation is planning only.  Pass ``download --execute`` when the
plan has been reviewed.  The downloader copies camera, pose, calibration, and
map files for selected logs.  It does not copy LiDAR unless
``--include-lidar`` is explicitly supplied.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from driveone.data.refav_expansion import (  # noqa: E402
    RING_CAMERAS,
    SPLITS,
    annotation_log_ids,
    build_log_plan,
    inventory_log,
    sha256_file,
    tracker_log_ids,
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def console_and_tqdm():
    from rich.console import Console
    from rich.table import Table
    from tqdm import tqdm
    return Console(), Table, tqdm


def collect_inventory(sensor_root: Path, log_ids: list[str], *, hash_images: bool = False) -> dict[str, Any]:
    console, _, tqdm = console_and_tqdm()
    inventory: dict[str, Any] = {}
    for log_id in tqdm(log_ids, desc="Inventory sensor logs", unit="log"):
        value = inventory_log(sensor_root / log_id, log_id, hash_images=hash_images)
        inventory[log_id] = value
        state = "complete" if value["complete_for_refav_projection"] else "incomplete"
        console.print(
            f"[cyan]{log_id}[/cyan] {state}; "
            f"images={value['image_count']} bytes={value['image_bytes']:,}"
        )
    return inventory


def print_plan(plan: dict[str, Any], inventory: dict[str, Any]) -> None:
    console, Table, _ = console_and_tqdm()
    table = Table(title="RefAV selected-log expansion")
    for column in ("split", "target", "selected", "already complete", "to download"):
        table.add_column(column)
    for split in SPLITS:
        logs = plan["splits"][split]
        local = sum(
            bool(inventory.get(log, {}).get("complete_for_refav_projection", False))
            for log in logs
        )
        table.add_row(
            split,
            str(plan["target_counts"][split]),
            str(len(logs)),
            str(local),
            str(len(logs) - local),
        )
    console.print(table)
    console.print(
        f"Eligible official logs: {plan['source_eligible_log_count']}; "
        f"selected: {len(plan['all_selected_logs'])}"
    )
    console.print(
        "[yellow]This is log-disjoint planning. Prompt holdout is checked only "
        "after group export.[/yellow]"
    )


def make_plan(args: argparse.Namespace) -> int:
    console, _, _ = console_and_tqdm()
    annotation_logs, _ = annotation_log_ids(args.annotations)
    tracker_logs = tracker_log_ids(args.tracker)
    candidate_logs = sorted(set(annotation_logs) & set(tracker_logs))
    inventory = collect_inventory(args.sensor_root, candidate_logs, hash_images=args.hash_images)
    preserved = read_json(args.preserve_plan) if args.preserve_plan else None
    plan = build_log_plan(
        annotation_logs=annotation_logs,
        tracker_logs=tracker_logs,
        local_inventory=inventory,
        preserved_plan=preserved,
        counts={"train": args.train, "validation": args.validation, "test": args.test},
        seed=args.seed,
    )
    plan.update({
        "annotation_path": str(args.annotations.resolve()),
        "annotation_sha256": sha256_file(args.annotations),
        "tracker_path": str(args.tracker.resolve()),
        "tracker_sha256": sha256_file(args.tracker),
        "sensor_root": str(args.sensor_root.resolve()),
        "inventory": {log: inventory[log] for log in plan["all_selected_logs"]},
        "download_policy": {
            "s3_sensor_prefix": args.s3_prefix,
            "s3_split": args.s3_split,
            "camera_names": list(RING_CAMERAS),
            "copies_lidar": bool(args.include_lidar),
            "copies_pose_calibration_map": True,
        },
    })
    write_json(args.output, plan)
    print_plan(plan, inventory)
    console.print(f"[green]Wrote plan:[/green] {args.output.resolve()}")
    return 0


def s5cmd_patterns(log_id: str, s3_prefix: str, s3_split: str, local_root: Path, include_lidar: bool) -> list[tuple[str, Path]]:
    source_root = f"{s3_prefix.rstrip('/')}/{s3_split.strip('/')}/{log_id}"
    local_log = local_root / log_id
    patterns: list[tuple[str, Path]] = [
        (f"{source_root}/city_SE3_egovehicle.feather", local_log),
        (f"{source_root}/calibration/*", local_log / "calibration"),
        (f"{source_root}/map/*", local_log / "map"),
    ]
    for camera in RING_CAMERAS:
        patterns.append((f"{source_root}/sensors/cameras/{camera}/*.jpg", local_log / "sensors" / "cameras" / camera))
    if include_lidar:
        patterns.append((f"{source_root}/sensors/lidar/*", local_log / "sensors" / "lidar"))
    return patterns


def run_copy(source: str, destination: Path, *, backend: str, aws: str, s5cmd: str) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if backend == "aws":
        if "*" in source:
            source_prefix = source.rsplit("/", 1)[0]
            command = [aws, "s3", "sync", "--no-sign-request", "--only-show-errors", source_prefix, str(destination) + "/"]
        else:
            command = [aws, "s3", "cp", "--no-sign-request", "--only-show-errors", source, str(destination) + "/"]
    else:
        command = [s5cmd, "--no-sign-request", "cp", source, str(destination) + "/"]
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=backend == "aws", text=True)
    if result.returncode == 0:
        return
    # The /ehsan CIFS mount rejects utime/chmod metadata updates.  AWS CLI
    # returns exit code 2 even though the bytes are already present.  Accept
    # that specific filesystem behavior only when the destination has data;
    # real transfer failures still stop the run.
    downloaded = [path for path in destination.rglob("*") if path.is_file() and path.stat().st_size > 0]
    if backend == "aws" and result.returncode == 2 and downloaded:
        print(f"CIFS metadata warning accepted; downloaded files present under {destination}", flush=True)
        return
    if result.returncode != 0 and backend == "aws" and result.stderr:
        print(result.stderr[-4000:], flush=True)
    raise subprocess.CalledProcessError(result.returncode, command)


def download_plan(args: argparse.Namespace) -> int:
    console, _, tqdm = console_and_tqdm()
    plan = read_json(args.plan)
    if not args.execute:
        console.print("[yellow]Dry run: no files will be downloaded. Use --execute to start.[/yellow]")
    backend = args.backend
    executable = args.aws if backend == "aws" else args.s5cmd
    if args.execute and shutil.which(executable) is None and not Path(executable).is_file():
        raise SystemExit(f"Could not find downloader executable: {executable}")
    s3_split = args.s3_split or plan.get("download_policy", {}).get("s3_split", "val")
    selected = list(plan["all_selected_logs"])
    initial_inventory = collect_inventory(args.sensor_root, selected, hash_images=False)
    pending = [
        log_id for log_id in selected
        if not initial_inventory.get(log_id, {}).get("complete_for_refav_projection", False)
    ]
    console.print(f"[cyan]Complete logs to keep:[/cyan] {len(selected) - len(pending)}")
    console.print(f"[cyan]Logs requiring download or repair:[/cyan] {len(pending)}")
    def download_one(log_id: str) -> str:
        patterns = s5cmd_patterns(log_id, args.s3_prefix, s3_split, args.sensor_root, args.include_lidar)
        print(f"START {log_id}", flush=True)
        for source, destination in patterns:
            if not args.execute:
                print(f"DRY RUN: {source} -> {destination}")
                continue
            run_copy(source, destination, backend=backend, aws=args.aws, s5cmd=args.s5cmd)
        print(f"FINISH {log_id}", flush=True)
        return log_id

    progress = tqdm(total=len(pending), desc="Download selected logs", unit="log")
    workers = max(1, int(args.workers))
    if not args.execute or workers == 1:
        for log_id in pending:
            download_one(log_id)
            progress.update(1)
            progress.set_postfix_str(log_id[:8])
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="refav-download") as pool:
            futures = {pool.submit(download_one, log_id): log_id for log_id in pending}
            for future in as_completed(futures):
                log_id = futures[future]
                future.result()
                progress.update(1)
                progress.set_postfix_str(log_id[:8])
    progress.close()

    inventory = collect_inventory(args.sensor_root, selected, hash_images=args.hash_images)
    manifest = {
        "version": "driveone-refav-download-manifest-v1",
        "plan": str(args.plan.resolve()),
        "plan_sha256": sha256_file(args.plan),
        "sensor_root": str(args.sensor_root.resolve()),
        "s3_prefix": args.s3_prefix,
        "s3_split": s3_split,
        "backend": backend,
        "aws": args.aws,
        "s5cmd": args.s5cmd,
        "executed": bool(args.execute),
        "include_lidar": bool(args.include_lidar),
        "inventory": inventory,
        "complete_log_count": sum(value["complete_for_refav_projection"] for value in inventory.values()),
    }
    write_json(args.manifest, manifest)
    console.print(f"[green]Wrote manifest:[/green] {args.manifest.resolve()}")
    return 0


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--tracker", type=Path, required=True)
    parser.add_argument("--sensor-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261015)
    parser.add_argument("--hash-images", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan = subparsers.add_parser("plan", help="inventory and write a deterministic log plan")
    add_common(plan)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--preserve-plan", type=Path)
    plan.add_argument("--train", type=int, default=24)
    plan.add_argument("--validation", type=int, default=8)
    plan.add_argument("--test", type=int, default=8)
    plan.add_argument("--s3-prefix", default="s3://argoverse/datasets/av2/sensor")
    plan.add_argument("--s3-split", default="val")
    plan.add_argument("--include-lidar", action="store_true")
    plan.set_defaults(function=make_plan)

    download = subparsers.add_parser("download", help="download a reviewed plan and verify it")
    download.add_argument("--plan", type=Path, required=True)
    download.add_argument("--sensor-root", type=Path, required=True)
    download.add_argument("--manifest", type=Path, required=True)
    download.add_argument("--s3-prefix", default="s3://argoverse/datasets/av2/sensor")
    download.add_argument("--s3-split")
    download.add_argument("--backend", choices=("aws", "s5cmd"), default="aws")
    download.add_argument("--aws", default="/usr/local/bin/aws")
    download.add_argument("--s5cmd", default="s5cmd")
    download.add_argument("--workers", type=int, default=4)
    download.add_argument("--include-lidar", action="store_true")
    download.add_argument("--hash-images", action="store_true")
    download.add_argument("--execute", action="store_true")
    download.set_defaults(function=download_plan)

    args = parser.parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
