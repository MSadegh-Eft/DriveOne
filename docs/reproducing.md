# Reproducing DriveOne

There are two levels of reproduction: run the public code on synthetic inputs, or rebuild a real-data experiment from the upstream sources. The first works without a GPU. The second requires dataset access, camera assets, and model weights.

## 1. Inspect the code without downloading data

Follow the CPU demo in the [README](../README.md), then install the test dependencies:

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -q
```

The suite checks the pipeline using generated inputs. Passing these tests does not reproduce the reported model accuracy. The CI configuration runs on Python 3.11 with CPU PyTorch 2.6.0. Remote CI status should be checked on GitHub; a local test pass is a separate result.

## 2. Set local paths

Choose storage on your machine. The following defaults are ignored by Git:

```bash
export DRIVEONE_DATA_ROOT="$PWD/data/refav"
export DRIVEONE_RUN_ROOT="$PWD/runs"
mkdir -p "$DRIVEONE_DATA_ROOT" "$DRIVEONE_RUN_ROOT"
```

These variables are expanded by your shell in the commands below. The scripts take explicit arguments; they do not automatically read these variables or the YAML specifications. JSONL exports include image paths, so regenerate them or update and rehash the export after moving the image assets.

## 3. Obtain the upstream inputs

| Input | Source | Used for |
|---|---|---|
| RefAV scenario-mining annotations | [Official repository](https://github.com/cainand/refav) | Prompt-specific referred/related/other labels |
| Le3DE2E tracker predictions | [Official prediction dataset](https://huggingface.co/datasets/CainanD/AV2_Tracker_Predictions) | Candidate geometry, IDs, and diagnostic confidence scores |
| Argoverse 2 sensor assets | [Official API and dataset instructions](https://github.com/argoverse/av2-api) | Seven cameras, poses, and calibration |
| Qwen3-VL-8B-Instruct | [Official model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Zero-shot and LoRA scoring |
| Perception Encoder | [Official implementation](https://github.com/facebookresearch/perception_models) | Earlier frozen-feature baselines |

Use the upstream download instructions and terms. No dataset or weight files are bundled here. Do not unpickle files from untrusted sources. Record the upstream revision, file hash, and local asset inventory for a real run.

Relevant commands can be inspected before acquiring data:

```bash
python -m pip install -e '.[refav,pe,qwen]'
python scripts/expand_refav_data.py --help
python scripts/repair_refav_protocol.py --help
python scripts/build_refav_qwen_groups.py --help
python scripts/train_qwen_refav_scorer.py --help
```

The historical Qwen environment recorded PyTorch 2.6.0+cu124, Transformers 4.57.6, and PEFT 0.21.2. The optional dependency ranges are not a complete environment lock. For GPU work, install a PyTorch build compatible with your driver before installing the extras. Perception Encoder has its own upstream installation requirements.

## 4. Construct the evaluation data

The pipeline is staged because a high model score cannot fix an invalid candidate pool:

1. `expand_refav_data.py` plans selected logs and inventories/downloads their assets. Inspect its options before running a download; a complete sensor selection can require substantial storage.
2. `repair_refav_protocol.py` builds candidates and associates them with annotations. Inspect coverage and uncertain matches before treating labels as supervision.
3. `build_refav_qwen_groups.py` turns repaired rows into prompt/timestamp groups with camera frames and projected boxes.
4. `build_refav_prompt_split.py` checks exact normalized prompt holdout. This does not certify semantic paraphrase holdout.

For example, **after** creating a repaired Feather file and a log plan:

```bash
python scripts/build_refav_qwen_groups.py \
  --repaired "$DRIVEONE_DATA_ROOT/repaired.feather" \
  --plan "$DRIVEONE_DATA_ROOT/log_plan.json" \
  --output-dir "$DRIVEONE_DATA_ROOT/qwen_groups"
```

The plan has a `splits` mapping containing train, validation, and test log-ID lists. Do not put the same log in more than one list. The group exporter expects the repaired schema, not raw tracker output.

Each exported group contains `log_id`, `timestamp_ns`, `prompt`, `standard_split`, camera frames, the source candidate-pool hash, and candidates. A candidate contains a track ID, geometry, category, diagnostic metadata, seven projected boxes/masks, match status, and label. Labels are `0` (referred), `1` (related), `2` (other), or `null` (unknown). Track IDs, scores, and target labels are not included in Qwen's prompt.

## 5. Run the capped zero-shot pilot

With prepared group files and a suitable GPU:

```bash
python scripts/train_qwen_refav_scorer.py \
  --groups "$DRIVEONE_DATA_ROOT/qwen_groups/refav_qwen_train.jsonl" \
           "$DRIVEONE_DATA_ROOT/qwen_groups/refav_qwen_validation.jsonl" \
           "$DRIVEONE_DATA_ROOT/qwen_groups/refav_qwen_test.jsonl" \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output "$DRIVEONE_RUN_ROOT/qwen_zero_shot" \
  --mode zero-shot --device cuda:0 --seed 0 \
  --max-groups 100 --max-candidates-per-group 4 \
  --rankable-only --read-all-for-cap --max-pixels 12544 \
  --monitor local --save-per-group
```

The four-candidate cap uses labels to retain known positives and negatives. This makes inference affordable for a pipeline diagnostic; it changes the evaluation task and suppresses unknowns. Do not call it a label-independent deployment pool. `--read-all-for-cap` reads the full exports before selecting a log-balanced subset and can consume substantial host RAM.

Run `scripts/run_qwen_group_controls.py` with the same group files and selection flags, plus `--output "$DRIVEONE_RUN_ROOT/controls.json"`, to evaluate deterministic controls on the same capped rows. The control script currently handles the standard split; it does not accept a prompt manifest.

## 6. Fine-tune with LoRA

Use the same Qwen command, changing the output directory and adding:

```text
--mode lora --epochs 2 --grad-accumulation 8 --log-every 20
```

Run seeds 0 and 1 in separate directories. Rich/tqdm show training and evaluation progress. Local JSON/JSONL files record configuration and metrics; the scripts do not create a terminal `.log` file. W&B is optional.

The current implementation freezes the base model and attaches rank-16 LoRA adapters to attention projections. It trains on known labels using next-token cross-entropy for the selected YES/NO verbalizer. Ranking uses `logit(YES) - logit(NO)`. The fixed seven-view contact sheet is resized by the processor; `max_pixels=12544` is a low-resolution pilot setting, not seven full-resolution images.

The earlier pilot reported roughly 17–18 GB of GPU memory allocated to the process; this is an observation from that setup, not a guaranteed memory requirement. Leave extra free memory for input-dependent peaks and other GPU jobs.

Use `--prompt-manifest` for exact prompt-string selection. Reviewed prompt-family holdout and question/box ablations remain unfinished. Saving group metrics now supports paired analysis; it does not retroactively recover arrays missing from earlier runs.

## 7. Interpret and reproduce results honestly

The [pilot report](qwen_pilot_results.md) contains recorded scores from the original runs. Original raw outputs, adapters, exact pilot row selections, and immutable model revisions are not distributed here. The experiment therefore supports **code-level reproduction and a new independent run**, not a guaranteed bit-for-bit reproduction of those historical numbers.

Before making a new comparison, save the exact selected rows, candidate order, image and source hashes, split assignment, package versions, model snapshot revision, and per-group scores. The current runner records only part of that provenance and loads the model by ID; pinning an immutable model snapshot and completing the run manifest remain follow-up work.

Keep all methods on identical rows. Report standard log-disjoint and prompt-held-out results separately. Retain unknown candidates in operational ranking; report known-only diagnostics separately. Estimate uncertainty by log, because adjacent timestamps are correlated. Do not compare the earlier uncapped nine-log PE score directly with the capped Qwen score.
