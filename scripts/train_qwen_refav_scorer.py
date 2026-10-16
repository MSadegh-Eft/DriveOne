#!/usr/bin/env python3
"""Run a monitored Qwen3-VL binary referred-object scorer on RefAV groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from driveone.qwen_scorer import (  # noqa: E402
    apply_lora,
    build_verbalizer,
    candidate_images,
    enable_lora_input_gradients,
    known_label,
    next_token_logits,
    prepare_inputs,
    verbalizer_score,
)
from train_refav_baselines import average_precision  # noqa: E402
from build_refav_prompt_split import normalize_prompt  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_groups(
    paths: list[Path],
    *,
    max_groups_per_split: int = 0,
    rankable_only: bool = False,
    read_all_for_cap: bool = False,
) -> list[dict[str, Any]]:
    """Read group JSONL, with a bounded smoke-test path.

    A capped smoke test should not parse the entire multi-gigabyte dataset just
    to use a handful of groups.  We keep a small multiple of the requested cap
    so ``select_groups`` can still round-robin across logs.  Full runs retain
    the original behavior when the cap is zero.
    """
    from tqdm import tqdm as progress_bar

    groups = []
    per_split_limit = None if read_all_for_cap or not max_groups_per_split else max_groups_per_split * 8
    per_split_seen: dict[str, int] = defaultdict(int)
    iterator = progress_bar(paths, desc="Read Qwen group files", unit="file")
    for path in iterator:
        split_hint = str(path.stem).rsplit("_", 1)[-1]
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                if per_split_limit is not None and per_split_seen[split_hint] >= per_split_limit:
                    break
                group = json.loads(line)
                split = str(group.get("standard_split", split_hint))
                if per_split_limit is not None and per_split_seen[split] >= per_split_limit:
                    continue
                if rankable_only:
                    labels = [candidate.get("label") for candidate in group.get("candidates", [])]
                    if 0 not in labels or not any(label in (1, 2) for label in labels):
                        continue
                groups.append(group)
                per_split_seen[split] += 1
        iterator.set_postfix(groups=len(groups))
    return groups


def group_key(group: dict[str, Any]) -> tuple[str, str, int]:
    return str(group["log_id"]), str(group["prompt"]), int(group["timestamp_ns"])


def select_groups(
    groups: list[dict[str, Any]],
    split: str,
    maximum: int | None,
    prompt_manifest: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    values = [group for group in groups if group["standard_split"] == split]
    if prompt_manifest is not None:
        if not prompt_manifest.get("valid"):
            raise ValueError("Prompt manifest does not pass the required split checks")
        owners = prompt_manifest.get("prompt_owners", {})
        values = [group for group in values if owners.get(normalize_prompt(group["prompt"])) == split]
    values.sort(key=group_key)
    if not maximum or len(values) <= maximum:
        return values
    # A simple prefix would often select many timestamps from one log.  For
    # smoke tests, round-robin over logs gives a cheap check that the pipeline
    # works across the available log-disjoint split rather than memorizing one
    # scene.  The full experiment still uses every group.
    by_log: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for group in values:
        by_log[str(group["log_id"])].append(group)
    selected: list[dict[str, Any]] = []
    log_ids = sorted(by_log)
    offset = 0
    while len(selected) < maximum:
        added = False
        for log_id in log_ids:
            rows = by_log[log_id]
            if offset < len(rows):
                selected.append(rows[offset])
                added = True
                if len(selected) == maximum:
                    break
        if not added:
            break
        offset += 1
    return selected


def rankable(group: dict[str, Any]) -> bool:
    labels = [candidate.get("label") for candidate in group["candidates"]]
    return 0 in labels and any(label in (1, 2) for label in labels)


def limit_group_candidates(group: dict[str, Any], maximum: int | None) -> dict[str, Any]:
    if maximum is None or len(group["candidates"]) <= maximum:
        return group
    positives = [candidate for candidate in group["candidates"] if candidate.get("label") == 0]
    negatives = [candidate for candidate in group["candidates"] if candidate.get("label") in (1, 2)]
    unknown = [candidate for candidate in group["candidates"] if candidate.get("label") is None]
    # Preserve at least one positive and one known negative whenever the
    # original group has both.  Taking the first candidates can silently drop
    # the referred object and turn a rankable group into an unrankable one.
    keep = (positives + negatives)[:maximum]
    if len(keep) < maximum:
        keep.extend(unknown[: maximum - len(keep)])
    value = dict(group)
    value["candidates"] = keep
    value["candidate_count"] = len(keep)
    value["smoke_candidate_cap"] = maximum
    return value


def load_qwen(model_id: str, device: torch.device, cache_dir: Path | None, local_files_only: bool):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16 if device.type == "cuda" else torch.float32,
        "local_files_only": local_files_only,
    }
    if cache_dir:
        kwargs["cache_dir"] = str(cache_dir)
    processor = AutoProcessor.from_pretrained(model_id, **kwargs)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kwargs).to(device).eval()
    return model, processor


def log_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def score_candidate(model, processor, verbalizer, group, candidate, device, max_pixels):
    images = candidate_images(group, candidate)
    inputs = prepare_inputs(processor, group["prompt"], images, device, max_pixels=max_pixels)
    with torch.inference_mode():
        logits = next_token_logits(model, inputs)
        score = verbalizer_score(logits, verbalizer)[0].float().item()
    return float(score)


def metric_summary(group_scores: dict[tuple[str, str, int], list[float]], groups: list[dict[str, Any]]) -> dict[str, Any]:
    operational_aps: list[float] = []
    operational_recall: list[float] = []
    labeled_aps: list[float] = []
    labeled_recall: list[float] = []
    known_scores: list[float] = []
    known_targets: list[float] = []
    positive = negative = unknown = 0
    per_log: dict[str, list[float]] = defaultdict(list)
    for group in groups:
        labels = [candidate.get("label") for candidate in group["candidates"]]
        scores = group_scores[group_key(group)]
        positive += sum(label == 0 for label in labels)
        negative += sum(label in (1, 2) for label in labels)
        unknown += sum(label is None for label in labels)
        ap = average_precision(labels, scores)
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        if ap is not None:
            operational_aps.append(ap)
            operational_recall.append(float(labels[order[0]] == 0))
            per_log[str(group["log_id"])].append(ap)
        known_indices = [index for index, label in enumerate(labels) if label in (0, 1, 2)]
        if known_indices:
            known_labels = [labels[index] for index in known_indices]
            known_values = [scores[index] for index in known_indices]
            known_ap = average_precision(known_labels, known_values)
            known_order = sorted(range(len(known_values)), key=lambda index: (-known_values[index], index))
            if known_ap is not None:
                labeled_aps.append(known_ap)
                labeled_recall.append(float(known_labels[known_order[0]] == 0))
            for label, score in zip(known_labels, known_values):
                known_scores.append(float(score))
                known_targets.append(float(label == 0))
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(known_scores), -30, 30))) if known_scores else np.asarray([])
    targets = np.asarray(known_targets)
    summary: dict[str, Any] = {
        "group_count": len(groups),
        "rankable_group_count": len(operational_aps),
        "mAP": float(np.mean(operational_aps)) if operational_aps else None,
        "Recall@1": float(np.mean(operational_recall)) if operational_recall else None,
        "known_only_mAP": float(np.mean(labeled_aps)) if labeled_aps else None,
        "known_only_Recall@1": float(np.mean(labeled_recall)) if labeled_recall else None,
        "positive_count": positive,
        "negative_count": negative,
        "unknown_count": unknown,
        "per_log_mAP": {log: float(np.mean(values)) for log, values in per_log.items() if values},
    }
    if known_scores:
        summary["NLL"] = float(np.mean(-(targets * np.log(probabilities + 1e-8) + (1 - targets) * np.log(1 - probabilities + 1e-8))))
        summary["Brier"] = float(np.mean((probabilities - targets) ** 2))
        bins = np.linspace(0.0, 1.0, 11)
        ece = 0.0
        for left, right in zip(bins[:-1], bins[1:]):
            mask = (probabilities >= left) & (probabilities < right if right < 1 else probabilities <= right)
            if mask.any():
                ece += float(mask.mean()) * abs(float(probabilities[mask].mean()) - float(targets[mask].mean()))
        summary["ECE"] = float(ece)
    return summary


def per_group_metrics(group_scores: dict[tuple[str, str, int], list[float]], groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return paired ranking values for confidence intervals and audits."""
    records = []
    for group in groups:
        labels = [candidate.get("label") for candidate in group["candidates"]]
        scores = group_scores[group_key(group)]
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
        ap = average_precision(labels, scores)
        known_indices = [index for index, label in enumerate(labels) if label in (0, 1, 2)]
        known_labels = [labels[index] for index in known_indices]
        known_scores = [scores[index] for index in known_indices]
        known_order = sorted(range(len(known_scores)), key=lambda index: (-known_scores[index], index))
        known_ap = average_precision(known_labels, known_scores) if known_scores else None
        records.append(
            {
                "group_id": list(group_key(group)),
                "log_id": str(group["log_id"]),
                "standard_split": group.get("standard_split"),
                "prompt_split": group.get("prompt_split"),
                "candidate_count": len(labels),
                "positive_count": sum(label == 0 for label in labels),
                "negative_count": sum(label in (1, 2) for label in labels),
                "unknown_count": sum(label is None for label in labels),
                "mAP": ap,
                "Recall@1": float(labels[order[0]] == 0) if ap is not None and order else None,
                "known_only_mAP": known_ap,
                "known_only_Recall@1": float(known_labels[known_order[0]] == 0) if known_ap is not None and known_order else None,
            }
        )
    return records


def evaluate(model, processor, verbalizer, groups, device, max_pixels, progress_label: str):
    scores: dict[tuple[str, str, int], list[float]] = {}
    candidates_total = sum(len(group["candidates"]) for group in groups)
    iterator = tqdm(groups, desc=progress_label, leave=False, unit="group")
    for group in iterator:
        values = [score_candidate(model, processor, verbalizer, group, candidate, device, max_pixels) for candidate in group["candidates"]]
        scores[group_key(group)] = values
        iterator.set_postfix(candidates=candidates_total)
    return metric_summary(scores, groups), scores


def training_examples(groups: list[dict[str, Any]], max_negative_per_positive: int = 4):
    examples = []
    rng = random.Random(0)
    for group in groups:
        positives = [candidate for candidate in group["candidates"] if known_label(candidate) == 1]
        negatives = [candidate for candidate in group["candidates"] if known_label(candidate) == 0]
        if not positives or not negatives:
            continue
        rng.shuffle(negatives)
        negatives = negatives[: max_negative_per_positive * len(positives)]
        examples.extend((group, candidate, 1) for candidate in positives)
        examples.extend((group, candidate, 0) for candidate in negatives)
    return examples


def train_one_epoch(model, processor, verbalizer, examples, device, max_pixels, optimizer, scaler, epoch, progress_path, monitor):
    model.train()
    random.Random(epoch).shuffle(examples)
    running = 0.0
    optimizer.zero_grad(set_to_none=True)
    progress = monitor.progress(total=len(examples), description=f"epoch {epoch}")
    start = time.perf_counter()
    for step, (group, candidate, target) in enumerate(examples, 1):
        images = candidate_images(group, candidate)
        inputs = prepare_inputs(processor, group["prompt"], images, device, max_pixels=max_pixels)
        target_id = verbalizer.relevant_id if target else verbalizer.not_relevant_id
        answer = torch.tensor([[target_id]], dtype=inputs["input_ids"].dtype, device=device)
        labels = torch.full((1, inputs["input_ids"].shape[1] + 1), -100, dtype=torch.long, device=device)
        labels[:, -1] = target_id
        inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones((1, 1), dtype=inputs["attention_mask"].dtype, device=device)], dim=1)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs = model(**inputs, labels=labels, use_cache=False)
            loss = outputs.loss / max(1, monitor.grad_accumulation)
        scaler.scale(loss).backward()
        if step % monitor.grad_accumulation == 0 or step == len(examples):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        running += float(loss.detach().cpu()) * max(1, monitor.grad_accumulation)
        elapsed = max(1e-6, time.perf_counter() - start)
        record = {"event": "step", "epoch": epoch, "step": step, "total_steps": len(examples), "loss": running / step, "examples_per_second": step / elapsed, "timestamp": time.time()}
        if device.type == "cuda":
            record["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated(device) / 2**20
            record["gpu_memory_reserved_mb"] = torch.cuda.memory_reserved(device) / 2**20
        if step % monitor.log_every == 0 or step == len(examples):
            log_json(progress_path, record)
            monitor.log(record)
        progress.update(step, loss=running / step, lr=optimizer.param_groups[0]["lr"], gpu=record.get("gpu_memory_allocated_mb", 0.0), speed=step / elapsed)
    progress.close()
    return running / max(1, len(examples))


class LocalMonitor:
    def __init__(self, mode: str, output: Path, grad_accumulation: int, log_every: int):
        self.mode = mode
        self.output = output
        self.grad_accumulation = grad_accumulation
        self.log_every = log_every
        from rich.console import Console
        from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn, TimeRemainingColumn
        self.console = Console()
        self.Progress = Progress
        self.columns = (SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), TaskProgressColumn(), TextColumn("loss={task.fields[loss]:.4f}"), TextColumn("lr={task.fields[lr]:.2e}"), TextColumn("gpu={task.fields[gpu]:.0f}MB"), TextColumn("speed={task.fields[speed]:.2f}/s"), TimeRemainingColumn())
        self.wandb = None
        if mode in ("wandb", "offline"):
            try:
                import wandb
                self.wandb = wandb.init(project="driveone-qwen-refav", dir=str(output), mode="offline" if mode == "offline" else None)
            except Exception as exc:
                self.console.print(f"[yellow]W&B unavailable; continuing locally: {exc}[/yellow]")

    def progress(self, total: int, description: str):
        progress = self.Progress(*self.columns, transient=False)
        progress.start()
        progress.add_task(description, total=total, loss=0.0, lr=0.0, gpu=0.0, speed=0.0)
        class Wrapper:
            def __init__(self, progress): self.progress = progress; self.task_id = 0
            def update(self, step, **kwargs): self.progress.update(self.task_id, completed=step, **kwargs)
            def close(self): self.progress.stop()
        return Wrapper(progress)

    def epoch(self, record: dict[str, Any]):
        self.console.print_json(json.dumps(record))

    def message(self, value: str) -> None:
        self.console.print(value)

    def log(self, record: dict[str, Any]) -> None:
        if self.wandb is not None:
            self.wandb.log(record)

    def comparison(self, summary: dict[str, Any]) -> None:
        from rich.table import Table
        table = Table(title="Qwen RefAV scorer summary")
        for column in ("split", "mAP", "known_only_mAP", "Recall@1", "ECE", "unknown"):
            table.add_column(column)
        for split, metrics in summary.get("splits", {}).items():
            table.add_row(split, *("—" if metrics.get(key) is None else f"{metrics[key]:.4f}" for key in ("mAP", "known_only_mAP", "Recall@1", "ECE")), str(metrics.get("unknown_count", "—")))
        self.console.print(table)

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", nargs="+", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("zero-shot", "lora"), default="zero-shot")
    parser.add_argument("--adapter", type=Path, help="Load a saved PEFT adapter for evaluation or resumed scoring")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-groups", type=int, default=5)
    parser.add_argument("--max-candidates-per-group", type=int)
    parser.add_argument("--rankable-only", action="store_true")
    parser.add_argument("--max-pixels", type=int, default=224 * 224)
    parser.add_argument("--grad-accumulation", type=int, default=8)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--monitor", choices=("local", "wandb", "offline"), default="local")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument(
        "--read-all-for-cap",
        action="store_true",
        help="Read all groups before applying --max-groups, preserving log-balanced selection.",
    )
    parser.add_argument("--save-per-group", action="store_true", help="Save per-group metrics in summary.json for paired audits.")
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    progress_path = args.output / "progress.jsonl"
    config = vars(args).copy()
    config.update({"git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "python": platform.python_version(), "torch": torch.__version__, "prompt_manifest": str(args.prompt_manifest) if args.prompt_manifest else None, "timestamp": time.time()})
    (args.output / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    prompt_manifest = json.loads(args.prompt_manifest.read_text()) if args.prompt_manifest else None
    all_groups = read_groups(
        args.groups,
        max_groups_per_split=args.max_groups,
        rankable_only=args.rankable_only,
        read_all_for_cap=args.read_all_for_cap,
    )
    rows = {}
    for split in ("train", "validation", "test"):
        selected = select_groups(all_groups, split, None, prompt_manifest)
        if args.rankable_only:
            selected = [group for group in selected if rankable(group)]
        if args.max_groups:
            # Apply the cap after rankability filtering so a smoke run still
            # covers multiple logs when some logs have non-rankable groups.
            selected = select_groups(selected, split, args.max_groups, prompt_manifest)
        rows[split] = [limit_group_candidates(group, args.max_candidates_per_group) for group in selected]
    monitor = LocalMonitor(args.monitor, args.output, args.grad_accumulation, args.log_every)
    monitor.message(f"[bold cyan]Loading {args.model}[/bold cyan]")
    load_start = time.perf_counter()
    model, processor = load_qwen(args.model, device, args.cache_dir, args.local_files_only)
    monitor.message(f"Loaded base model in {time.perf_counter() - load_start:.1f}s")
    verbalizer = build_verbalizer(processor.tokenizer)
    (args.output / "verbalizer.json").write_text(json.dumps(verbalizer.__dict__, indent=2) + "\n")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(args.adapter)).to(device).eval()
        monitor.message(f"Loaded adapter {args.adapter}")
    if args.mode == "lora" and not args.eval_only and not args.adapter:
        model = apply_lora(model)
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            # Qwen3-VL decoder/vision blocks are implemented with the newer
            # GradientCheckpointingLayer API.  Non-reentrant checkpointing
            # does not require a floating input tensor to carry gradients and
            # avoids the misleading "Gradients will be None" warning that
            # appears with the legacy reentrant default.
            try:
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                model.gradient_checkpointing_enable()
        enable_lora_input_gradients(model)
        model.print_trainable_parameters()
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-5, weight_decay=0.0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        examples = training_examples(rows["train"])
        monitor.message(f"Training examples: {len(examples)}")
        best_known_map = float("-inf")
        for epoch in range(1, args.epochs + 1):
            loss = train_one_epoch(model, processor, verbalizer, examples, device, args.max_pixels, optimizer, scaler, epoch, progress_path, monitor)
            metrics, _ = evaluate(model.eval(), processor, verbalizer, rows["validation"], device, args.max_pixels, f"validation epoch {epoch}")
            record = {"event": "epoch", "epoch": epoch, "loss": loss, "validation": metrics, "timestamp": time.time()}
            log_json(args.output / "epoch_metrics.jsonl", record)
            monitor.log(record)
            monitor.epoch(record)
            monitor.comparison({"splits": {"validation": metrics}})

            # Always retain the most recent adapter, and retain a separate
            # copy selected only from validation known-label mAP.  This keeps
            # checkpoint selection tied to a declared metric rather than to
            # the epoch number.
            checkpoints = [args.output / "checkpoints" / "last"]
            current_map = metrics.get("known_only_mAP")
            if current_map is not None and float(current_map) > best_known_map:
                best_known_map = float(current_map)
                checkpoints.append(args.output / "checkpoints" / "best_known_map")
                monitor.message(f"[green]Validation known-label mAP improved to {best_known_map:.4f}; saving best checkpoint[/green]")
            for checkpoint in checkpoints:
                checkpoint.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(checkpoint)
                try:
                    processor.save_pretrained(checkpoint)
                except TypeError as exc:
                    # Some Transformers processor configs contain a torch.dtype
                    # object that cannot be JSON serialized. The adapter itself
                    # is already saved; preserve the error in the run directory.
                    (checkpoint / "processor_save_error.txt").write_text(str(exc) + "\n", encoding="utf-8")
                    monitor.message(f"[yellow]Processor metadata was not saved: {exc}[/yellow]")
    else:
        monitor.message("Evaluation-only mode")
    summary = {"model": args.model, "mode": args.mode, "seed": args.seed, "verbalizer": verbalizer.__dict__, "splits": {}}
    for split, groups in rows.items():
        metrics, scores = evaluate(model.eval(), processor, verbalizer, groups, device, args.max_pixels, f"{args.mode} {split}")
        if args.save_per_group:
            metrics["per_group"] = per_group_metrics(scores, groups)
        summary["splits"][split] = metrics
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    monitor.comparison(summary)
    monitor.finish()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
