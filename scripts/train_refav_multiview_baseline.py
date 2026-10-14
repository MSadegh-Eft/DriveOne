#!/usr/bin/env python3
"""Train matched front-view and all-camera frozen-PE RefAV scorers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from driveone.data.refav_multiview_export import RING_CAMERAS  # noqa: E402
from build_refav_prompt_split import normalize_prompt
from train_refav_baselines import average_precision, ranking_metrics  # noqa: E402


POSITIVE = 0
NEGATIVES = {1, 2}
IMAGE_WIDTH = 1550.0
IMAGE_HEIGHT = 2048.0


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_groups(paths: list[Path]) -> list[dict[str, Any]]:
    groups = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            groups.extend(json.loads(line) for line in handle if line.strip())
    return groups


def group_key(group: dict[str, Any]) -> tuple[str, str, int]:
    return (str(group["log_id"]), str(group["prompt"]), int(group["timestamp_ns"]))


def box_features(box: list[float] | None, width=IMAGE_WIDTH, height=IMAGE_HEIGHT) -> list[float]:
    if box is None:
        return [0.0] * 6
    x1, y1, x2, y2 = [float(value) for value in box]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return [x1 / width, y1 / height, x2 / width, y2 / height, 1.0, area / (width * height)]


def candidate_base(candidate: dict[str, Any]) -> list[float]:
    size = [float(value) / 10.0 for value in candidate.get("size", [0.0, 0.0, 0.0])[:3]]
    translation = [float(value) / 50.0 for value in candidate.get("translation_m", [0.0, 0.0, 0.0])[:3]]
    return [float(candidate.get("distance_m", 0.0)) / 50.0, *size, *translation, float(bool(candidate.get("synthetic_ego", False)))]


def metadata_features(candidate: dict[str, Any]) -> list[float]:
    return [float(candidate.get("score", 0.0)), float(candidate.get("raw_tracker_label", 0.0)) / 10.0, float(candidate.get("distance_m", 0.0)) / 50.0]


class CameraScorer(nn.Module):
    """Identical front/all architecture; only the allowed camera mask changes."""
    def __init__(self, mode: str, category_count: int, prompt_count: int):
        super().__init__()
        self.mode = mode
        self.category = nn.Embedding(category_count, 16)
        if mode == "metadata_only":
            self.metadata = nn.Sequential(nn.Linear(3, 64), nn.LayerNorm(64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 1))
        elif mode == "candidate_only":
            self.candidate = nn.Sequential(nn.Linear(8 + 7 * 6, 64), nn.LayerNorm(64), nn.GELU())
            self.head = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 1))
        elif mode.startswith(("front_", "all_")):
            self.base = nn.Sequential(nn.Linear(8, 64), nn.LayerNorm(64), nn.GELU())
            if "task_id" in mode:
                self.prompt = nn.Embedding(prompt_count, 64)
            else:
                self.text = nn.Linear(1024, 64)
            self.image_view = nn.Linear(1024, 64)
            self.geometry_view = nn.Linear(6, 32)
            self.camera = nn.Embedding(7, 8)
            self.query = nn.Linear(64 + 16 + 64, 64)
            self.key = nn.Linear(64 + 32 + 8, 64)
            self.value = nn.Linear(64 + 32 + 8, 64)
            self.no_view = nn.Parameter(torch.zeros(64))
            self.head = nn.Sequential(nn.Linear(64 + 16 + 64 + 64, 64), nn.GELU(), nn.Linear(64, 1))
        else:
            raise ValueError(mode)

    def forward(self, base, metadata, category, view_geometry, images, text, prompt_id):
        category_value = self.category(category)
        if self.mode == "candidate_only":
            values = self.candidate(torch.cat([base, view_geometry.flatten(1)], dim=1))
            return self.head(torch.cat([values, category_value], dim=1)).squeeze(-1)
        if self.mode == "metadata_only":
            return self.head(torch.cat([self.metadata(metadata), category_value], dim=1)).squeeze(-1)
        context = self.prompt(prompt_id) if "task_id" in self.mode else self.text(text).expand(base.shape[0], -1)
        candidate_value = self.base(base)
        query = self.query(torch.cat([candidate_value, category_value, context], dim=1)).unsqueeze(1)
        image_value = self.image_view(images).unsqueeze(0).expand(base.shape[0], -1, -1)
        geometry_value = self.geometry_view(view_geometry)
        camera_ids = torch.arange(7, device=base.device).view(1, 7).expand(base.shape[0], -1)
        inputs = torch.cat([image_value, geometry_value, self.camera(camera_ids)], dim=-1)
        keys = self.key(inputs)
        values = self.value(inputs)
        projected = view_geometry[:, :, 4].bool().clone()
        if self.mode.startswith("front_"):
            projected[:, 1:] = False
        none_projected = ~projected.any(dim=1)
        # Avoid softmax([-inf,...,-inf]) and NaN gradients for out-of-view rows.
        safe_mask = projected.clone()
        safe_mask[none_projected, 0] = True
        logits = ((query * keys).sum(dim=-1) / math.sqrt(64)).masked_fill(~safe_mask, -torch.inf)
        weights = torch.softmax(logits, dim=1)
        pooled = (weights.unsqueeze(-1) * values).sum(dim=1)
        pooled = torch.where(none_projected[:, None], self.no_view[None, :], pooled)
        return self.head(torch.cat([candidate_value, category_value, context, pooled], dim=1)).squeeze(-1)


def tensors_for_group(group, category_ids, prompt_ids, image_lookup, text_lookup):
    images = torch.stack([image_lookup[frame["image_path"]] for frame in group["camera_frames"]])
    text = text_lookup[group["prompt"]]
    candidates = group["candidates"]
    base = torch.tensor([candidate_base(candidate) for candidate in candidates], dtype=torch.float32)
    metadata = torch.tensor([metadata_features(candidate) for candidate in candidates], dtype=torch.float32)
    category = torch.tensor([category_ids.get(str(candidate["raw_tracker_label"]), 0) for candidate in candidates], dtype=torch.long)
    geometry = torch.tensor([[value for camera_index, box in enumerate(candidate["projected_boxes"]) for value in box_features(box, *(group["camera_image_sizes"][camera_index]))] for candidate in candidates], dtype=torch.float32).view(len(candidates), 7, 6)
    prompt_id = torch.tensor([prompt_ids.get(group["prompt"], 0)] * len(candidates), dtype=torch.long)
    return base, metadata, category, geometry, images, text, prompt_id


def move_tensors(tensors, device):
    return tuple(value.to(device) for value in tensors)


def score_group(model, group, tensors):
    with torch.inference_mode():
        scores = model(*move_tensors(tensors, next(model.parameters()).device)).detach().cpu().tolist()
    return {id(candidate): float(score) for candidate, score in zip(group["candidates"], scores)}


def train_model(model, groups, tensor_cache, epochs, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    order = list(range(len(groups)))
    rng = random.Random(seed)
    for _ in range(epochs):
        rng.shuffle(order)
        model.train()
        for index in order:
            group = groups[index]
            candidates = group["candidates"]
            labeled = [i for i, candidate in enumerate(candidates) if candidate.get("label") in (0, 1, 2)]
            if not any(candidates[i].get("label") == 0 for i in labeled) or not any(candidates[i].get("label") in NEGATIVES for i in labeled):
                continue
            base, metadata, category, geometry, images, text, prompt_id = tensor_cache[index]
            tensors = (base[labeled], metadata[labeled], category[labeled], geometry[labeled], images, text, prompt_id[labeled])
            tensors = move_tensors(tensors, next(model.parameters()).device)
            scores = model(*tensors)
            target = torch.tensor([1.0 if candidates[i]["label"] == 0 else 0.0 for i in labeled], device=scores.device)
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite training scores")
            loss = F.binary_cross_entropy_with_logits(scores, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


def evaluate(model, groups, tensor_cache):
    scores = {}
    for index, group in enumerate(groups):
        scores.update(score_group(model, group, tensor_cache[index]))
    rows = []
    groups_map = {}
    for group in groups:
        candidates = group["candidates"]
        rows_for_metric = [{"label": candidate.get("label")} for candidate in candidates]
        groups_map[group_key(group)] = rows_for_metric
        for row, candidate in zip(rows_for_metric, candidates):
            scores[id(row)] = scores[id(candidate)]
        rows.append((group, rows_for_metric))
    metric_scores = {id(row): scores[id(candidate)] for group, metric_rows in rows for candidate, row in zip(group["candidates"], metric_rows)}
    metrics = ranking_metrics(groups_map, metric_scores)
    per_group = []
    for key, rows_for_metric in groups_map.items():
        labels = [row.get("label") for row in rows_for_metric]
        scores_for_group = [metric_scores[id(row)] for row in rows_for_metric]
        ap = average_precision(labels, scores_for_group)
        order = sorted(range(len(scores_for_group)), key=lambda index: (-scores_for_group[index], index))
        per_group.append({"key": list(key), "mAP": ap, "Recall@1": float(labels[order[0]] == POSITIVE) if order and ap is not None else None, "labels": labels, "scores": scores_for_group})
    per_log = {}
    for log in sorted({group["log_id"] for group in groups}):
        subset = {key: value for key, value in groups_map.items() if key[0] == log}
        subset_scores = {id(row): metric_scores[id(row)] for key, value in groups_map.items() if key[0] == log for row in value}
        per_log[log] = ranking_metrics(subset, subset_scores)
    return metrics, per_log, per_group


def deterministic_score(candidate: dict[str, Any], method: str, category_frequency: dict[str, float], rng: random.Random) -> float:
    if method == "random":
        return rng.random()
    if method == "tracker_score":
        return float(candidate.get("score", 0.0))
    if method == "distance":
        return -float(candidate.get("distance_m", 0.0))
    if method == "category_frequency":
        return float(category_frequency.get(str(candidate.get("raw_tracker_label")), 0.0))
    if method == "max_projected_area":
        areas = []
        for box in candidate.get("projected_boxes", []):
            if box is None:
                continue
            x1, y1, x2, y2 = [float(value) for value in box]
            areas.append(max(0.0, x2 - x1) * max(0.0, y2 - y1))
        return max(areas, default=0.0)
    raise ValueError(method)


def evaluate_deterministic(groups, method: str, category_frequency: dict[str, float], seed: int):
    rng = random.Random(seed)
    groups_map = {}
    score_map = {}
    for group in groups:
        rows = [{"label": candidate.get("label")} for candidate in group["candidates"]]
        groups_map[group_key(group)] = rows
        for row, candidate in zip(rows, group["candidates"]):
            score_map[id(row)] = deterministic_score(candidate, method, category_frequency, rng)
    metrics = ranking_metrics(groups_map, score_map)
    per_group = []
    for key, rows in groups_map.items():
        values = [score_map[id(row)] for row in rows]
        labels = [row.get("label") for row in rows]
        ap = average_precision(labels, values)
        order = sorted(range(len(values)), key=lambda index: (-values[index], index))
        per_group.append({"key": list(key), "mAP": ap, "Recall@1": float(labels[order[0]] == POSITIVE) if order and ap is not None else None, "labels": labels, "scores": values})
    return metrics, per_group


def bootstrap_difference(records_a, records_b, metric: str, seed: int, samples: int = 5000):
    by_key_a = {tuple(record["key"]): record[metric] for record in records_a if record.get(metric) is not None}
    by_key_b = {tuple(record["key"]): record[metric] for record in records_b if record.get(metric) is not None}
    keys = sorted(set(by_key_a) & set(by_key_b))
    if not keys:
        return {"group_count": 0, "mean_difference": None, "ci95": [None, None]}
    differences = np.asarray([float(by_key_a[key]) - float(by_key_b[key]) for key in keys], dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    means = differences[indices].mean(axis=1)
    return {"group_count": len(differences), "mean_difference": float(differences.mean()), "ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}


def select_split(groups, split_name, prompt_manifest=None):
    if prompt_manifest is None:
        return [group for group in groups if group["standard_split"] == split_name]
    if not prompt_manifest.get("valid"):
        raise ValueError("Prompt manifest does not pass the required split counts")
    return [g for g in groups if g["standard_split"] == split_name and prompt_manifest["prompt_owners"].get(normalize_prompt(g["prompt"])) == split_name]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, nargs="+", required=True)
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    seed_everything(args.seed)
    device = torch.device(args.device)
    load_start = time.perf_counter()
    all_groups = read_groups(args.groups)
    input_loading_seconds = time.perf_counter() - load_start
    from PIL import Image
    image_sizes = {}
    for group in all_groups:
        if tuple(group["camera_names"]) != RING_CAMERAS:
            raise ValueError("Camera order mismatch")
        for frame in group["camera_frames"]:
            path = frame["image_path"]
            if abs(int(frame["timestamp_delta_ns"])) > 100_000_000:
                raise ValueError("Image outside 100 ms policy")
            if path not in image_sizes:
                with Image.open(path) as image:
                    image_sizes[path] = list(image.size)
        group["camera_image_sizes"] = [image_sizes[f["image_path"]] for f in group["camera_frames"]]
    log_owner = {}
    seen_groups = set()
    for group in all_groups:
        key = group_key(group)
        if key in seen_groups:
            raise ValueError("Duplicate ranking group")
        seen_groups.add(key)
        log = group["log_id"]
        if log in log_owner and log_owner[log] != group["standard_split"]:
            raise ValueError("Log split overlap")
        log_owner[log] = group["standard_split"]
        if len(group["candidates"]) != group["candidate_count"]:
            raise ValueError("Candidate count mismatch")
        if len({c["track_id"] for c in group["candidates"]}) != len(group["candidates"]):
            raise ValueError("Duplicate candidate ID")
        if any(c.get("label") not in (None, 0, 1, 2) for c in group["candidates"]):
            raise ValueError("Invalid labels")
        if any(len(c["projected_boxes"]) != 7 for c in group["candidates"]):
            raise ValueError("Candidate camera geometry length mismatch")
    prompt_manifest = json.loads(args.prompt_manifest.read_text()) if args.prompt_manifest else None
    rows_by_split = {split: select_split(all_groups, split, prompt_manifest) for split in ("train", "validation", "test")}
    if any(not rows for rows in rows_by_split.values()):
        raise SystemExit("One split is empty")
    categories = sorted({str(candidate["raw_tracker_label"]) for group in rows_by_split["train"] for candidate in group["candidates"]})
    category_ids = {value: index + 1 for index, value in enumerate(categories)}
    prompts = sorted({group["prompt"] for group in rows_by_split["train"]})
    prompt_ids = {value: index + 1 for index, value in enumerate(prompts)}
    prompt_ids["<unk>"] = 0
    feature_payload = torch.load(args.features, map_location="cpu", weights_only=True)
    if feature_payload.get("config") != "PE-Core-L14-336" or feature_payload.get("pretrained") is not True:
        raise ValueError("Expected pretrained PE-Core-L14-336 features")
    image_lookup = {key: F.normalize(value.float().cpu(), dim=0) for key, value in zip(feature_payload["image_keys"], feature_payload["image_features"])}
    text_lookup = {key: F.normalize(value.float().cpu(), dim=0) for key, value in zip(feature_payload["text_keys"], feature_payload["text_features"])}
    tensor_cache = {}
    for split, groups in rows_by_split.items():
        tensor_cache[split] = [tensors_for_group(group, category_ids, prompt_ids, image_lookup, text_lookup) for group in groups]
    result = {"protocol": {"version": "refav-multiview-baseline-v2", "seed": args.seed, "device": str(device), "epochs": args.epochs, "camera_names": list(RING_CAMERAS), "unknown_policy": "retained in ranking; omitted from BCE", "groups": {split: len(groups) for split, groups in rows_by_split.items()}, "features_sha256": sha256_file(args.features), "inputs": [{"path":str(p.resolve()),"sha256":sha256_file(p)} for p in args.groups], "prompt_manifest_sha256":sha256_file(args.prompt_manifest) if args.prompt_manifest else None, "split_type": "exact_prompt_held_out" if args.prompt_manifest else "standard_log_disjoint", "input_loading_seconds": input_loading_seconds, "torch_version": str(torch.__version__), "python": platform.python_version(), "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(), "precision":"float32", "learning_rate":3e-4,"weight_decay":1e-4,"optimizer":"AdamW", "git_revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(), "camera_image_sizes":{name:sorted({tuple(g["camera_image_sizes"][i]) for g in all_groups}) for i,name in enumerate(RING_CAMERAS)}, "candidate_order_hash":hashlib.sha256(json.dumps([[list(group_key(g)),[c["track_id"] for c in g["candidates"]],[c.get("label") for c in g["candidates"]],g["pool_hash"]] for g in all_groups],sort_keys=True).encode()).hexdigest()}, "models": {}}
    category_frequency = {}
    category_totals = Counter()
    category_positives = Counter()
    for group in rows_by_split["train"]:
        for candidate in group["candidates"]:
            key = str(candidate.get("raw_tracker_label"))
            if candidate.get("label") in (0, 1, 2):
                category_totals[key] += 1
                category_positives[key] += int(candidate.get("label") == 0)
    category_frequency = {key: category_positives[key] / category_totals[key] for key in category_totals}
    result["controls"] = {}
    for method in ("random", "tracker_score", "distance", "category_frequency", "max_projected_area"):
        control_evaluations = {
            split: evaluate_deterministic(groups, method, category_frequency, args.seed)
            for split, groups in rows_by_split.items()
        }
        result["controls"][method] = {
            split: {"metrics": control_evaluations[split][0], "per_group": control_evaluations[split][1]}
            for split in rows_by_split
        }
    modes = ("candidate_only", "metadata_only", "front_task_id", "all_task_id", "front_pooled", "all_pooled")
    for mode in modes:
        seed_everything(args.seed)
        model = CameraScorer(mode, len(category_ids) + 1, len(prompt_ids)).to(device)
        start = time.perf_counter()
        train_model(model, rows_by_split["train"], tensor_cache["train"], args.epochs, args.seed)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - start
        checkpoint = args.output.with_suffix("").parent / (args.output.stem + "_" + mode + ".pt")
        torch.save({"state_dict": model.state_dict(), "mode":mode,"category_ids":category_ids,"prompt_ids":prompt_ids,"protocol":result["protocol"]},checkpoint)
        eval_start = time.perf_counter()
        metrics = {}
        per_log = {}
        per_group = {}
        for split, groups in rows_by_split.items():
            metrics[split], per_log[split], per_group[split] = evaluate(model, groups, tensor_cache[split])
        result["models"][mode] = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint), "parameter_count": sum(parameter.numel() for parameter in model.parameters()), "train_seconds": train_seconds, "score_seconds": time.perf_counter() - eval_start, "metrics": metrics, "per_log": per_log, "per_group": per_group}
    comparisons = {}
    reference = result["models"]["all_pooled"]["per_group"]["test"]
    comparison_records = {
        "all_task_id": result["models"]["all_task_id"]["per_group"]["test"],
        "candidate_only": result["models"]["candidate_only"]["per_group"]["test"],
        "metadata_only": result["models"]["metadata_only"]["per_group"]["test"],
        "front_pooled": result["models"]["front_pooled"]["per_group"]["test"],
        "tracker_score": result["controls"]["tracker_score"]["test"]["per_group"],
        "max_projected_area": result["controls"]["max_projected_area"]["test"]["per_group"],
    }
    for name, records in comparison_records.items():
        comparisons[name] = {
            metric: bootstrap_difference(reference, records, metric, args.seed + index)
            for index, metric in enumerate(("mAP", "Recall@1"))
        }
    result["paired_differences_all_pooled_minus_baseline"] = comparisons
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output":str(args.output),"test":{name:{k:value["metrics"]["test"][k] for k in ("mAP","Recall@1")} for name,value in result["models"].items()}},indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
