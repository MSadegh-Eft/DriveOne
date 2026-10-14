#!/usr/bin/env python3
"""Extract pooled PE features for all camera frames in a multiview export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--config", default="PE-Core-L14-336")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    input_path = args.output.with_suffix(".inputs.jsonl")
    images: set[str] = set()
    prompts: set[str] = set()
    for group_path in args.groups:
        for line in group_path.open(encoding="utf-8"):
            group = json.loads(line)
            prompts.add(str(group["prompt"]))
            images.update(str(frame["image_path"]) for frame in group["camera_frames"])
    placeholder = next(iter(images))
    with input_path.open("w", encoding="utf-8") as handle:
        for image in sorted(images):
            handle.write(json.dumps({"image_path": image, "prompt": next(iter(prompts))}) + "\n")
        for prompt in sorted(prompts):
            handle.write(json.dumps({"image_path": placeholder, "prompt": prompt}) + "\n")
    # Reuse the already-tested official PE extraction implementation.
    from extract_pe_features import main as extract_main
    old_argv = sys.argv
    sys.argv = [
        "extract_pe_features.py", "--inputs", str(input_path), "--output", str(args.output),
        "--report", str(args.report), "--config", args.config, "--device", args.device,
        "--batch-size", str(args.batch_size),
    ] + (["--pretrained"] if args.pretrained else [])
    try:
        return int(extract_main())
    finally:
        sys.argv = old_argv


if __name__ == "__main__":
    raise SystemExit(main())
