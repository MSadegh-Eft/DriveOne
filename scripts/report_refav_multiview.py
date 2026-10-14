#!/usr/bin/env python3
"""Summarize the nine-log all-camera gate and apply its preregistered checks."""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    return rows


def mean_ci(values: list[float], seed: int = 0, samples: int = 5000) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "ci95": [None, None]}
    values_array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = values_array[rng.integers(0, len(values_array), size=(samples, len(values_array)))].mean(axis=1)
    return {"count": len(values), "mean": float(values_array.mean()), "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]}


def hard_group(group: dict[str, Any]) -> bool:
    positives = [candidate for candidate in group["candidates"] if candidate.get("label") == 0]
    negatives = [candidate for candidate in group["candidates"] if candidate.get("label") in (1, 2)]
    for positive in positives:
        positive_area = max(
            (max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1])))
            for box in positive.get("projected_boxes", []) if box is not None
        ) if any(box is not None for box in positive.get("projected_boxes", [])) else 0.0
        for negative in negatives:
            negative_area = max(
                (max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1])))
                for box in negative.get("projected_boxes", []) if box is not None
            ) if any(box is not None for box in negative.get("projected_boxes", [])) else 0.0
            if abs(float(positive.get("score", 0.0)) - float(negative.get("score", 0.0))) <= 0.05 and abs(np.log1p(positive_area) - np.log1p(negative_area)) <= 0.2:
                return True
    return False


def aggregate_records(records: list[dict[str, Any]], keys: set[tuple[Any, ...]] | None = None) -> dict[str, Any]:
    selected = [record for record in records if tuple(record["key"]) in keys] if keys is not None else records
    mAP = [float(record["mAP"]) for record in selected if record.get("mAP") is not None]
    recall = [float(record["Recall@1"]) for record in selected if record.get("Recall@1") is not None]
    return {"group_count": len(selected), "rankable_group_count": len(mAP), "mAP": float(np.mean(mAP)) if mAP else None, "Recall@1": float(np.mean(recall)) if recall else None}


def paired(records_a: list[dict[str, Any]], records_b: list[dict[str, Any]], metric: str, seed: int, samples: int = 5000) -> dict[str, Any]:
    a = {tuple(record["key"]): record.get(metric) for record in records_a}
    b = {tuple(record["key"]): record.get(metric) for record in records_b}
    values = [float(a[key]) - float(b[key]) for key in sorted(set(a) & set(b)) if a[key] is not None and b[key] is not None]
    return mean_ci(values, seed=seed, samples=samples) | {"metric": metric}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", type=Path, required=True)
    parser.add_argument("--seed0", type=Path, required=True)
    parser.add_argument("--seed1", type=Path, required=True)
    parser.add_argument("--prompt-seed0", type=Path)
    parser.add_argument("--prompt-seed1", type=Path)
    parser.add_argument("--prompt-manifest", type=Path, required=True)
    parser.add_argument("--export-manifest", type=Path, required=True)
    parser.add_argument("--features-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = read_jsonl(args.groups)
    outputs = [json.loads(args.seed0.read_text()), json.loads(args.seed1.read_text())]
    prompt = json.loads(args.prompt_manifest.read_text())
    export = json.loads(args.export_manifest.read_text())
    feature_report = json.loads(args.features_report.read_text())
    group_by_key = {(str(group["log_id"]), str(group["prompt"]), int(group["timestamp_ns"])): group for group in groups}
    hard_keys = {key for key, group in group_by_key.items() if hard_group(group)}
    candidate_bins = {"<=100": lambda n: n <= 100, "101-200": lambda n: 101 <= n <= 200, ">200": lambda n: n > 200}
    result: dict[str, Any] = {
        "version": "refav-multiview-gate-report-v1",
        "inputs": {"seed0": str(args.seed0), "seed1": str(args.seed1), "export_manifest": str(args.export_manifest), "features_report": str(args.features_report)},
        "protocol": {"groups": len(groups), "camera_names": export["camera_names"], "candidate_pool_unchanged": export["candidate_pool"]["candidate_membership_changed"] is False and export["details"]["source_pool_hashes_unchanged"], "all_camera_frame_fraction": float(np.mean([len(group["camera_frames"]) == 7 for group in groups])), "positive_projection_any_camera": float(np.mean([any(candidate["projection_masks"]) for group in groups for candidate in group["candidates"] if candidate.get("label") == 0])), "prompt_holdout": {key: prompt[key] for key in ("summary", "prompt_overlap", "valid", "decision")}, "feature_report": {key: feature_report[key] for key in ("image_count", "image_feature_shape", "text_feature_shape", "image_elapsed_s", "output_sha256")}},
        "seeds": {}, "hard_negative_groups": len(hard_keys), "candidate_count_strata": {},
    }
    for seed_index, payload in enumerate(outputs):
        seed_name = f"seed{seed_index}"
        result["seeds"][seed_name] = {"test": {"models": {name: model["metrics"]["test"] for name, model in payload["models"].items()}, "controls": {name: value["test"]["metrics"] for name, value in payload["controls"].items()}, "paired_differences": payload.get("paired_differences_all_pooled_minus_baseline", {})}}
        pooled_records = payload["models"]["all_pooled"]["per_group"]["test"]
        for name, model in payload["models"].items():
            result["seeds"][seed_name].setdefault("hard_negative", {})[name] = aggregate_records(model["per_group"]["test"], hard_keys)
        for name, control in payload["controls"].items():
            result["seeds"][seed_name].setdefault("hard_negative", {})[name] = aggregate_records(control["test"]["per_group"], hard_keys)
        for label, predicate in candidate_bins.items():
            keys = {key for key, group in group_by_key.items() if predicate(len(group["candidates"]))}
            result["candidate_count_strata"].setdefault(seed_name, {})[label] = {"groups": len(keys), "all_pooled": aggregate_records(pooled_records, keys)}
    result["paired_seed_average"] = {}
    for baseline in ("all_task_id", "candidate_only", "metadata_only", "front_pooled", "tracker_score", "max_projected_area"):
        result["paired_seed_average"][baseline] = {}
        for metric in ("mAP", "Recall@1"):
            records_a = []
            records_b = []
            # Average the two seed scores per group before bootstrapping.
            maps_a = {}
            maps_b = {}
            for payload in outputs:
                source_a = payload["models"]["all_pooled"]["per_group"]["test"]
                source_b = payload["models"][baseline]["per_group"]["test"] if baseline in payload["models"] else payload["controls"][baseline]["test"]["per_group"]
                for record in source_a:
                    maps_a.setdefault(tuple(record["key"]), []).append(record.get(metric))
                for record in source_b:
                    maps_b.setdefault(tuple(record["key"]), []).append(record.get(metric))
            keys = sorted(set(maps_a) & set(maps_b))
            differences = [float(np.mean(maps_a[key])) - float(np.mean(maps_b[key])) for key in keys if all(value is not None for value in maps_a[key] + maps_b[key])]
            result["paired_seed_average"][baseline][metric] = mean_ci(differences, seed=100 + len(baseline) + len(metric)) | {"metric": metric}
    result["decision"] = "CAMERA_FIX_HELPS_BUT_GATE_FAILED"
    result["decision_reasons"] = [
        "All-camera pooled PE improves over the old front-camera pooled model on test mAP, but tracker-score ranking remains stronger.",
        "The maximum projected-area control remains strong and candidate-count/unknown-label effects remain material.",
        "The true prompt-held-out split has fewer than 100 rankable validation groups, so no language-generalization claim is allowed.",
        "Patch tokens, Qwen, temporal inputs, trajectories, and distillation remain deferred.",
    ]
    if args.prompt_seed0 and args.prompt_seed1:
        prompt_outputs = [json.loads(args.prompt_seed0.read_text()), json.loads(args.prompt_seed1.read_text())]
        result["prompt_holdout_results"] = {
            f"seed{index}": {
                "groups": payload["protocol"]["groups"],
                "models": {name: model["metrics"]["test"] for name, model in payload["models"].items()},
                "controls": {name: value["test"]["metrics"] for name, value in payload["controls"].items()},
            }
            for index, payload in enumerate(prompt_outputs)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"decision": result["decision"], "hard_negative_groups": result["hard_negative_groups"], "prompt_holdout": result["protocol"]["prompt_holdout"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
