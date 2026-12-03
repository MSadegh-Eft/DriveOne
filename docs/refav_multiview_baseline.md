# RefAV all-camera baseline gate

> Historical experiment record. For current results and portable setup, see the
> [documentation index](README.md). External server paths below are provenance references.

This experiment tests one narrow question:

> Did the earlier frozen pooled scorer fail mainly because it received only the front-center image while labels came from the full candidate pool?

It does not test patch tokens, safety, planning, or real-time deployment.

## What changed

The candidate pool is the same nine-log Le3DE2E causal pool used by the previous gate. The export checks the source pool hash before attaching any prompt, label, geometry, or camera field. It then attaches the nearest image from all seven ring cameras in a fixed order, with a 100 ms timestamp limit. Candidates outside every camera stay in the pool and receive an all-false projection mask. Unknown labels remain `null`.

The camera order is:

1. `ring_front_center`
2. `ring_front_left`
3. `ring_front_right`
4. `ring_rear_left`
5. `ring_rear_right`
6. `ring_side_left`
7. `ring_side_right`

The adapter is in [`refav_multiview_export.py`](../src/driveone/data/refav_multiview_export.py). The command-line entry point is [`export_refav_multiview.py`](../scripts/export_refav_multiview.py). The export is deterministic and produces one JSONL record per prompt and timestamp.

## Data checks

The export contains 2,880 groups: 960 train, 960 validation, and 960 test. Every selected timestamp has all seven camera frames. The candidate-pool manifest reports `candidate_membership_changed: false` and `source_pool_hashes_unchanged: true`. Positive candidates project into at least one camera in all three split exports. This is geometric projection coverage; it does not prove that an object is unoccluded or visually detectable.

The files are outside Git under:

`/ehsan/m.sadegh/driveone_assets/refav/refav_multiview_gate_v1/`

The export manifest records input paths and hashes. The seven-camera PE cache contains 2,016 image features (288 timestamps × 7 cameras) with shape `[2016, 1024]`, plus 72 text features with shape `[72, 1024]`. The PE checkpoint is frozen `PE-Core-L14-336`, and the first extraction used float32 features.

## Prompt split result

The prompt split builder normalizes case and whitespace and solves a small binary feasibility problem for prompt ownership while preserving the log split. There is zero exact normalized-prompt overlap between train, validation, and test. The valid v2 split has 158 train, 186 validation, and 121 test rankable groups, with at least 10 prompt strings per split. This supports exact-string prompt holdout; it does not prove semantic template holdout.

## Models and controls

The training script is [`train_refav_multiview_baseline.py`](../scripts/train_refav_multiview_baseline.py). It keeps PE frozen and trains a small BCE scorer on known labels only. Unknown candidates remain in ranking lists. It evaluates:

- random, tracker-score, distance, category-frequency, and maximum projected-area controls;
- candidate-only and metadata-only learned controls;
- front-camera task-ID and pooled-text baselines;
- all-camera task-ID and pooled-text baselines.

The all-camera model uses one shared candidate score. It combines candidate geometry with each camera feature, applies a small question-conditioned attention block over the seven camera views, and uses an explicit learned `no_view` value when no camera projects the candidate. The maximum-area control is diagnostic. It does not select a camera during export.

The report script [`report_refav_multiview.py`](../scripts/report_refav_multiview.py) adds candidate-count strata, score-and-size hard-negative groups, per-group paired bootstrap intervals, and the final gate decision.

## Results

Test-set operational mAP and Recall@1 retain unknown candidates in the ranking pool:

| Method | Seed 0 mAP | Seed 1 mAP | Seed 0 Recall@1 | Seed 1 Recall@1 |
|---|---:|---:|---:|---:|
| All-camera pooled PE | 0.1238 | 0.1353 | 0.0315 | 0.0360 |
| All-camera task ID | 0.1199 | 0.0802 | 0.0270 | 0.0090 |
| Front-camera pooled PE | 0.0716 | 0.0741 | 0.0135 | 0.0225 |
| Candidate-only learned | 0.0948 | 0.0861 | 0.0541 | 0.0405 |
| Metadata-only learned | 0.0724 | 0.0752 | 0.0270 | 0.0270 |
| Tracker-score control | 0.1625 | 0.1625 | 0.0315 | 0.0315 |
| Maximum projected-area control | 0.1002 | 0.1002 | 0.0811 | 0.0811 |

All-camera pooled PE improves over the corrected front-camera pooled model by about 0.05–0.06 mAP. That supports the narrow camera-coverage explanation. The improvement is still below tracker-score ranking, so the scorer has not shown that it can beat a simple tracker metadata shortcut. The front and all-camera models now share the same attention architecture and parameter count; only the allowed camera mask differs.

Across all splits, 266 groups meet the score-and-size hard-negative definition; 72 of those are rankable test groups. The v2 report recomputes this subset and keeps it separate from the full-pool result. Tracker-score ranking remains above the pooled model on the hard-negative diagnostic.

The paired seed-average bootstrap comparison gives all-camera pooled minus tracker-score mAP of approximately -0.033 with a 95% interval of [-0.068, 0.002]. The comparison against all-camera task ID is positive (about +0.030 mAP), but that does not remove the stronger tracker shortcut. On the valid exact-prompt holdout, all-camera pooled PE reaches 0.1047/0.0860 mAP for seeds 0/1, while tracker-score reaches about 0.175 mAP.

## Decision

The recorded decision is `CAMERA_FIX_HELPS_BUT_GATE_FAILED`.

The camera correction is useful: it raises the pooled model above the earlier front-camera result, and all seven camera frames are present. The experiment still does not justify patch-token modeling because:

1. tracker-score ranking remains stronger than the learned all-camera scorer;
2. maximum projected area and candidate-only ranking remain substantial controls;
3. the exact-prompt holdout does not test semantic paraphrase generalization;
4. the run does not establish robustness under more independent logs.

Keep the result as a camera-coverage diagnosis. Do not start PE-Spatial, temporal frames, Qwen, trajectories, or distillation from this nine-log result. The next credible action is to obtain more complete independent logs and rebuild the same all-camera protocol, or to redesign the candidate interface so tracker confidence and geometry cannot explain the target.

## Reproduction

Feature extraction used the `driveone-pe` environment because the `refav` environment has a CUDA 13.0 PyTorch build that is incompatible with the host CUDA 12.4 driver. GPU 2 was selected with `CUDA_VISIBLE_DEVICES=2`. The extraction command and feature report are preserved outside Git. Training used frozen cached features, float32 tensors, 12 epochs, seeds 0 and 1, and the same split files for every method.

Run the unit tests with:

```bash
TMPDIR=/data/sadegh/tmp conda run --no-capture-output -n refav \
  python -m unittest discover -s tests -q
```

The external JSON report is `refav_multiview_gate_report.json` in the asset directory. Data, features, checkpoints, and result JSON files are deliberately kept outside the repository.

## v2 correction

The first implementation used a simple prompt-owner rule and normalized every
camera box with the front-center image dimensions. Both points are corrected in
v2. The prompt builder now solves a count-constrained exact-string holdout,
and the model uses each camera's actual image dimensions (`1550×2048` for the
front-center image and `2048×1550` for the other ring images). Front and
all-camera models share the same parameter count and attention block; the
front model masks the six non-front views.

The corrected standard-split test mAP is 0.1238/0.1353 for all-camera pooled
PE at seeds 0/1, 0.1199/0.0802 for all-camera task ID, and 0.1625 for the
tracker-score control. The valid exact-prompt holdout has 158/186/121
rankable groups in train/validation/test; all-camera pooled PE test mAP is
0.1047/0.0860 for seeds 0/1, while tracker-score is about 0.175. These are the
values used by the v2 external report and the current decision.
