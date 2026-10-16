# Expanding RefAV data for Qwen

This workflow adds selected complete Argoverse 2 validation logs. It keeps
training, validation, and test logs disjoint. It does not download the whole
dataset and it does not use the GPU.

The official RefAV instructions use the public Argoverse S3 sensor bucket and
state that the full sensor dataset is about 1 TB. The official AV2 download
guide lists the same S3 source. The code below copies only the files needed by
our current seven-camera referred-track experiment: ring-camera JPGs, ego pose,
calibration, and map metadata. LiDAR is excluded unless `--include-lidar` is
added deliberately.

The code is split into two safe stages:

1. `plan` inventories local logs and writes a deterministic 24/8/8 log plan.
2. `download --execute` downloads only the plan and verifies the result.

The default is a dry run. No download happens unless `--execute` is present.
The terminal shows Rich tables/status messages and tqdm progress. The scripts
do not create terminal log files.

## 1. Set paths

Run these commands from the repository root:

```bash
cd /data/sadegh/driveone

export REFAV_ROOT=/ehsan/m.sadegh/driveone_assets/refav
export ANNOTATIONS="$REFAV_ROOT/official/scenario_mining_val_annotations.feather"
export TRACKER="$REFAV_ROOT/official/Le3DE2E_tracking_predictions_val.pkl"
export SENSOR_ROOT="$REFAV_ROOT/av2_sensor_clean/val"
export EXPANSION_ROOT="$REFAV_ROOT/refav_expansion_40"
mkdir -p "$EXPANSION_ROOT"
```

The downloader now uses `/usr/local/bin/aws` by default. This is deliberate:
the `/ehsan` destination is a CIFS mount, and `s5cmd` tries to change file
metadata that this mount rejects. The script accepts AWS's metadata warning
only when the downloaded bytes are present; a real transfer error still stops
the run.

## 2. Make the plan first

This reads the official annotation and tracker keys, inventories local sensor
logs, keeps the previous nine-log assignments where possible, and selects 24
train, 8 validation, and 8 test logs. It writes the plan outside Git.

```bash
conda run --no-capture-output -n refav \
  python scripts/expand_refav_data.py plan \
  --annotations "$ANNOTATIONS" \
  --tracker "$TRACKER" \
  --sensor-root "$SENSOR_ROOT" \
  --preserve-plan "$REFAV_ROOT/refav_repeated_prompt_log_plan.json" \
  --output "$EXPANSION_ROOT/log_plan.json" \
  --seed 20261015
```

Read the Rich table and inspect the JSON before downloading. The plan records
which selected logs are already complete and which logs still need data.

This plan is log-disjoint. It does not automatically prove prompt holdout:
the same prompt can occur in several logs. After groups are rebuilt, run the
prompt-split solver and record any discarded or reassigned prompt groups.

## 3. Download the selected logs

The first command is a dry run. It prints every S3 prefix without downloading.

```bash
conda run --no-capture-output -n refav \
  python scripts/expand_refav_data.py download \
  --plan "$EXPANSION_ROOT/log_plan.json" \
  --sensor-root "$SENSOR_ROOT" \
  --manifest "$EXPANSION_ROOT/download_manifest.json"
```

When the dry-run paths look correct, run the same command with `--execute`:

```bash
conda run --no-capture-output -n refav \
  python scripts/expand_refav_data.py download \
  --plan "$EXPANSION_ROOT/log_plan.json" \
  --sensor-root "$SENSOR_ROOT" \
  --manifest "$EXPANSION_ROOT/download_manifest.json" \
  --execute
```

You will see each AWS S3 command, the current log, and tqdm progress live in
your terminal. The source path includes the official `val` split. If the connection stops, rerun the same command; already
downloaded files remain in place and the final inventory will show which logs
are complete.

Use `--hash-images` only when you want SHA-256 hashes for every image. The
default manifest hashes metadata files and records a deterministic image
inventory hash based on relative paths and file sizes, which is much faster.

## 4. Build repaired candidate rows

After the download manifest reports all 40 logs complete, create the repaired
candidate table. This keeps the candidate pool label-independent and preserves
unknown labels.

```bash
export LOG_ARGS="$(python -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["all_selected_logs"]))' "$EXPANSION_ROOT/log_plan.json")"

conda run --no-capture-output -n refav \
  python scripts/repair_refav_protocol.py \
  --tracker "$TRACKER" \
  --annotations "$ANNOTATIONS" \
  --sensor-root "$SENSOR_ROOT" \
  --logs $LOG_ARGS \
  --output "$EXPANSION_ROOT/refav_le3de2e_repaired.feather" \
  --summary "$EXPANSION_ROOT/refav_le3de2e_repaired_summary.json" \
  --manifest "$EXPANSION_ROOT/refav_le3de2e_repaired_manifest.json"
```

## 5. Export Qwen groups

This creates one JSONL file per standard split. It uses the fixed seven-camera
order, preserves out-of-view candidates, and does not change candidate pool
membership.

```bash
conda run --no-capture-output -n refav \
  python scripts/build_refav_qwen_groups.py \
  --repaired "$EXPANSION_ROOT/refav_le3de2e_repaired.feather" \
  --plan "$EXPANSION_ROOT/log_plan.json" \
  --output-dir "$EXPANSION_ROOT/qwen_groups"
```

The command shows a tqdm group counter and writes a manifest with hashes,
group counts, unknown counts, and camera policy. In the completed 40-log
expansion, the repaired table contains 13,942,070 rows and the final group
manifest contains 63,010 groups: 37,940 train, 12,530 validation, and 12,540
test. These JSONL files are the inputs to
`scripts/train_qwen_refav_scorer.py`.

The group exporter accepts NumPy-backed nested Feather lists, uses the image
filename as the exact camera-frame identity, and keeps `null` frame metadata
when a camera frame is unavailable. That is how out-of-view and missing-camera
candidates remain in the ranking pool instead of being silently removed.

## 6. Prompt holdout check

Run the existing solver before claiming language generalization:

```bash
conda run --no-capture-output -n refav \
  python scripts/build_refav_prompt_split.py \
  --groups "$EXPANSION_ROOT/qwen_groups/refav_qwen_train.jsonl" \
           "$EXPANSION_ROOT/qwen_groups/refav_qwen_validation.jsonl" \
           "$EXPANSION_ROOT/qwen_groups/refav_qwen_test.jsonl" \
  --output "$EXPANSION_ROOT/qwen_groups/prompt_split.json" \
  --min-rankable-groups 100 \
  --min-prompts 10
```

The completed 40-log solver reports `PROMPT_HOLDOUT_READY` with 34,824, 7,364,
and 9,410 rankable groups in train, validation, and test. It also finds several
near-duplicate prompt pairs crossing splits. Therefore this is an exact-string
holdout, not a strong semantic paraphrase holdout. The current Qwen trainer
uses the standard log-disjoint field; prompt-held-out training/evaluation
needs an additional assignment application step after this check.

## What this gives us

The result is a larger, reproducible data foundation for Qwen LoRA. It does
not yet prove that more data solves the scorer problem. The first 40-log model
run must still compare Qwen zero-shot, Qwen LoRA, the PE scorer, and geometry
controls on identical candidate rows, with unknown-label and prompt-holdout
results reported separately.
