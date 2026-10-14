#!/usr/bin/env python3
"""Build a prompt-disjoint diagnostic split from the standard log split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


SPLITS = ("train", "validation", "test")


def normalize_prompt(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-rankable-groups", type=int, default=100)
    parser.add_argument("--min-prompts", type=int, default=10)
    args = parser.parse_args()
    rows = []
    for path in args.groups:
        rows.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    prompt_counts: dict[str, Counter[str]] = defaultdict(Counter)
    prompt_texts: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        prompt = normalize_prompt(row["prompt"])
        prompt_counts[prompt][str(row["standard_split"])] += 1
        prompt_texts[prompt].add(str(row["prompt"]))
    owner = {}
    for prompt, counts in prompt_counts.items():
        owner[prompt] = max(SPLITS, key=lambda split: (counts[split], -SPLITS.index(split)))
    assigned = []
    for row in rows:
        prompt = normalize_prompt(row["prompt"])
        value = dict(row)
        value["normalized_prompt"] = prompt
        value["prompt_holdout_split"] = owner[prompt]
        value["prompt_holdout_eligible"] = owner[prompt] == str(row["standard_split"])
        assigned.append(value)
    summary = {}
    for split in SPLITS:
        values = [row for row in assigned if row["prompt_holdout_split"] == split and row["standard_split"] == split]
        prompts = {row["normalized_prompt"] for row in values}
        groups = sum(bool(any(candidate.get("label") == 0 for candidate in row["candidates"]) and any(candidate.get("label") in (1, 2) for candidate in row["candidates"])) for row in values)
        summary[split] = {"groups": len(values), "rankable_groups": groups, "prompt_count": len(prompts)}
    overlaps = {
        f"{left}_{right}": len({row["normalized_prompt"] for row in assigned if row["prompt_holdout_split"] == left} & {row["normalized_prompt"] for row in assigned if row["prompt_holdout_split"] == right})
        for left in SPLITS for right in SPLITS if left < right
    }
    valid = all(value["rankable_groups"] >= args.min_rankable_groups and value["prompt_count"] >= args.min_prompts for value in summary.values()) and not any(overlaps.values())
    payload = {
        "version": "refav-prompt-holdout-v1",
        "normalization": "casefold plus whitespace collapse",
        "source": [str(path.resolve()) for path in args.groups],
        "min_rankable_groups": args.min_rankable_groups,
        "min_prompts": args.min_prompts,
        "near_duplicate_prompt_groups": [sorted(values) for values in prompt_texts.values() if len(values) > 1],
        "summary": summary,
        "prompt_overlap": overlaps,
        "valid": valid,
        "decision": "PROMPT_HOLDOUT_READY" if valid else "PROMPT_HOLDOUT_INSUFFICIENT",
        "groups": assigned,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("summary", "prompt_overlap", "valid", "decision")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
