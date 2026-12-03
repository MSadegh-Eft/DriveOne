# Qwen3-VL scorer: what this experiment does

> Historical experiment record. For current results and portable setup, see the
> [documentation index](README.md). External server paths below are provenance references.

## Purpose

This experiment tests one narrow question:

> Can a large vision-language model rank the object referred to by a driving question when all seven camera views are shown?

The task is **RefAV referred-track ranking**. It is not yet a general driving question-answering system. It does not claim safety, planning, collision avoidance, or real-time deployment.

The Qwen scorer is a comparison point before building the larger JEV-style model requested by the lab. The old frozen PE scorer remains a reference. The candidate pool and labels stay fixed so that a Qwen result can be compared fairly.

## What the model sees

For each candidate object, the code loads the seven ring cameras in a fixed order:

1. `ring_front_center`
2. `ring_front_left`
3. `ring_front_right`
4. `ring_rear_left`
5. `ring_rear_right`
6. `ring_side_left`
7. `ring_side_right`

The candidate box is drawn in green in each view where a projection exists. The seven views are placed into one 4-by-2 contact sheet. The eighth panel is empty. This is a practical memory and speed choice: all seven views remain visible to Qwen, but the model processes one image instead of seven independent image messages.

The question is written in the prompt. The model is asked to answer only `YES` or `NO`. The score is:

```text
logit(" YES") - logit(" NO")
```

The code uses these tokens because `RELEVANT` and `NOT_RELEVANT` are not single tokenizer tokens for this checkpoint. A single-token pair makes the score well defined and avoids comparing a partial multi-token generation.

The prompt does not contain the RefAV label, track ID, tracker confidence, or future information. Candidates outside all cameras remain in the ranking pool and receive no green box.

## Important files

### `src/driveone/qwen_scorer.py`

This is the small model-interface module.

- `overlay_candidate` loads a camera image and draws the same box style every time.
- `candidate_images` builds the seven-view contact sheet. Setting `contact_sheet=False` returns separate images for interface experiments, but the default is the memory-safe contact sheet.
- `make_messages` creates the Qwen user message with the question and YES/NO instruction.
- `prepare_inputs` applies Qwen's chat template and image preprocessing.
- `build_verbalizer` finds single-token YES and NO IDs.
- `next_token_logits` runs the model and takes the logits at the next answer position.
- `verbalizer_score` turns those two logits into one ranking score.
- `apply_lora` freezes the base model and adds LoRA to the language attention projections.
- `known_label` converts the three known RefAV classes to binary relevance while preserving unknown rows as `None`.

### `scripts/train_qwen_refav_scorer.py`

This is the executable training and evaluation script.

1. It reads the existing all-camera JSONL groups.
2. It selects the existing log-disjoint train, validation, and test splits.
3. It optionally keeps only rankable groups for a smoke test and can cap the number of candidates per group.
4. It loads Qwen and prints loading progress directly in the terminal.
5. It evaluates zero-shot Qwen or attaches a LoRA adapter.
6. In LoRA mode it samples all known positives and at most four known negatives per positive. Unknown candidates are never used as training negatives.
7. It evaluates both operational ranking (unknown candidates retained) and known-label ranking (unknown candidates removed only for the diagnostic metric).
8. It displays `tqdm` progress for every split and a Rich table with mAP, known-label mAP, Recall@1, ECE, and unknown counts.
9. In LoRA mode it prints a Rich training bar with epoch, step, loss, learning rate, GPU memory, speed, and ETA. After each epoch it prints validation metrics and says when a new best known-label mAP checkpoint is saved.

The script does not create a terminal log file. The terminal is the live record. If monitoring mode is `local`, the machine-readable JSONL files are still written outside Git so results can be reproduced after the terminal has closed. W&B is optional and is not needed for the experiment.

### `configs/qwen_refav_scorer.yaml`

This records the intended checkpoint, camera order, LoRA settings, monitoring policy, data paths, and acceptance thresholds. The command-line script is the current executable source of truth; the YAML is the readable experiment contract.

### `tests/test_qwen_scorer.py`

These tests check the parts that can fail without a GPU: seven-view contact-sheet shape, non-destructive image overlays, single-token verbalizers, and unknown-label preservation.

## What has already run

The model was downloaded and loaded successfully from the official Qwen3-VL-8B-Instruct checkpoint. The model has about 8.77 billion parameters. The seven-image version exceeded available GPU memory because other processes were using most of the cards. The fixed contact sheet reduced the input memory enough for a live zero-shot smoke test and a tiny LoRA smoke test.

The first smoke tests used one rankable group and a maximum of eight candidates. A corrected nine-log smoke then selected up to nine rankable groups per split, round-robin over logs where rankable groups were available, and capped each group at four candidates. It found 3 rankable train groups, 5 rankable validation groups, and 1 rankable test group. The one-epoch LoRA run reached validation known-label mAP 0.5833 and test known-label mAP 1.0, but the test value comes from one rankable group. These runs demonstrate loading, YES/NO scoring, LoRA attachment, gradient flow, training, checkpoint saving, and evaluation. They are engineering checks only; their ranking metrics are not research results because the rankable sample is too small and the candidate cap is artificial.

The first meaningful run should use more rankable groups on the existing nine-log export, then the same protocol should be expanded to approximately 40 complete logs. At the moment the local sensor directory contains 14 complete logs, so a 40-log result cannot honestly be claimed without downloading more selected logs. The full 1 TB sensor dataset is not needed for the first expansion.

## How to run it and see everything live

Use the Qwen environment and do not redirect stdout to a file:

```bash
CUDA_VISIBLE_DEVICES=2 \
HF_HOME=/data/sadegh/.cache/huggingface \
TMPDIR=/data/sadegh/tmp \
PYTHONPATH=/data/sadegh/driveone/src:/data/sadegh/driveone/scripts \
/data/sadegh/miniconda3/envs/fail2drive-vllm/bin/python \
scripts/train_qwen_refav_scorer.py \
  --groups /ehsan/m.sadegh/driveone_assets/refav/refav_multiview_gate_v1/refav_multiview_train.jsonl \
           /ehsan/m.sadegh/driveone_assets/refav/refav_multiview_gate_v1/refav_multiview_validation.jsonl \
           /ehsan/m.sadegh/driveone_assets/refav/refav_multiview_gate_v1/refav_multiview_test.jsonl \
  --model Qwen/Qwen3-VL-8B-Instruct \
  --output /ehsan/m.sadegh/driveone_assets/refav/qwen_scorer_runs/zero_shot_pilot \
  --mode zero-shot --rankable-only --max-groups 5 --max-candidates-per-group 16 \
  --max-pixels 50176 --local-files-only --monitor local --device cuda
```

The terminal shows model loading, split progress bars, evaluation speed, and the final comparison table. LoRA uses the same command with `--mode lora --epochs 2`; under GPU pressure use `--max-pixels 12544` for the smoke test only.

## What must happen before the JEV-style project

Qwen must first show a reproducible improvement over zero-shot Qwen and the frozen PE scorer on held-out prompts and logs. The improvement must survive corrected hard negatives and must not be explained by tracker score or projected geometry. Unknown candidates must remain explicit, and paired confidence intervals must exclude zero.

If Qwen wins only after unknown candidates are removed, the result means it can rank among known objects; it does not yet solve the full candidate interface. Distillation into a compact scorer remains deferred until Qwen itself demonstrates reliable generalization.
