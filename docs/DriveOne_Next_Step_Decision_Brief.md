# DriveOne: next-step decision brief

**Purpose:** explain what the current RefAV experiments actually show, why the scorer did not pass the first gate, and what choices are available before more engineering or data spending.

**Current state:** the seven-camera experiment is complete. This document is a decision aid. It does not approve patch tokens, Qwen, temporal input, trajectories, or distillation.

## 1. The short answer

The current result is not explained by one problem.

The front-camera experiment had a real camera-coverage error. Giving the scorer all seven cameras improved pooled PE mAP from about `0.07` to about `0.12–0.14`.

The remaining failure is strongly affected by the candidate labels and evaluation rule:

- about 88–91% of candidate rows are `UNKNOWN`;
- unknown rows are removed from BCE training;
- the same unknown rows remain in the operational ranking metric;
- tracker confidence is very low for many unknown rows, so tracker-score ranking gets an easy “known versus unknown” signal;
- the current scorer receives global image features and candidate geometry, but no candidate-local image appearance.

More data is needed for reliable generalization claims, but more data alone will not repair these problems.

The safest route is:

1. repair and separate the evaluation tasks;
2. correct the hard-negative analysis;
3. handle no-target and unknown candidates explicitly;
4. then expand to 30–50 independent logs;
5. only then test candidate-local ROI or patch-token features.

## 2. What was actually tested

The pilot used the official Le3DE2E tracker source and nine selected validation logs. The candidate pool was kept fixed while the visual input changed.

The all-camera export used this order:

1. `ring_front_center`
2. `ring_front_left`
3. `ring_front_right`
4. `ring_rear_left`
5. `ring_rear_right`
6. `ring_side_left`
7. `ring_side_right`

The export preserved the candidate-pool hash. Every selected timestamp had all seven camera frames. The frozen backbone was `PE-Core-L14-336`.

The all-camera scorer used one global PE feature per camera, candidate geometry, projection masks, category information, and question conditioning. It did not use candidate crops or patch-local visual features.

## 3. Main results

These are operational test metrics. Unknown candidates remain in the ranking list.

| Method | Seed 0 mAP | Seed 1 mAP | Seed 0 Recall@1 | Seed 1 Recall@1 |
|---|---:|---:|---:|---:|
| All-camera pooled PE | 0.1238 | 0.1353 | 0.0315 | 0.0360 |
| All-camera task ID | 0.1199 | 0.0802 | 0.0270 | 0.0090 |
| Front-camera pooled PE | 0.0716 | 0.0741 | 0.0135 | 0.0225 |
| Candidate-only learned | 0.0948 | 0.0861 | 0.0541 | 0.0405 |
| Metadata-only learned | 0.0724 | 0.0752 | 0.0270 | 0.0270 |
| Tracker-score control | 0.1625 | 0.1625 | 0.0315 | 0.0315 |
| Maximum projected-area control | 0.1002 | 0.1002 | 0.0811 | 0.0811 |

The camera correction helped. It did not make the scorer beat tracker-score ranking.

The exact-prompt-held-out test also supported a language-conditioned signal, but not a complete result:

| Method | Seed 0 mAP | Seed 1 mAP |
|---|---:|---:|
| All-camera pooled PE | 0.1047 | 0.0860 |
| All-camera task ID | 0.0442 | 0.0795 |
| Tracker-score control | about 0.175 | about 0.175 |

The prompt holdout has zero normalized-prompt overlap and enough rankable groups for this pilot. It is still only an exact-string holdout, not a semantic paraphrase test.

## 4. The most important metric fact

The operational metric and the labeled-only metric answer different questions.

**Operational ranking** keeps unknown candidates in the list. This asks whether the system can rank the referred object above every candidate that would appear at deployment.

**Labeled-only ranking** removes unknown candidates. This asks whether the system can distinguish referred objects from candidates with known `RELATED_OBJECT` or `OTHER_OBJECT` labels.

On the test split:

| Method | Seed 0 labeled-only mAP | Seed 1 labeled-only mAP |
|---|---:|---:|
| All-camera pooled PE | 0.2938 | 0.3405 |
| All-camera task ID | 0.3323 | 0.2529 |
| Candidate-only learned | 0.2605 | 0.2483 |
| Metadata-only learned | 0.2717 | 0.2677 |
| Tracker-score control | 0.1793 | 0.1793 |

This reverses the operational comparison. The pooled visual scorer is better than tracker score among candidates with known labels, but worse when the unknown candidates are restored.

That does not prove the model is good. The labeled-only test set is small and log-dependent. It does prove that the current operational failure cannot be interpreted as “the image features contain no useful signal.”

## 5. Root causes, ranked by importance

### 5.1 Unknown-label and status leakage

This is the primary benchmark problem.

The test split contains approximately:

- 361 referred candidates;
- 18,179 known negative candidates;
- 181,670 unknown candidates.

The model is trained on the first two categories only. Unknown candidates do not contribute to BCE. They still occupy positions in the operational ranking.

The tracker score is strongly correlated with whether a row was matched at all. Unknown rows have very low scores, while known positives and known negatives have much higher and overlapping scores. Therefore tracker-score ranking can perform well by suppressing unmatched rows, without proving that it understands the natural-language reference.

This is solvable, but it requires a different evaluation decomposition or an unknown-aware training target. More logs do not automatically create labels for currently unknown rows.

### 5.2 The task conversion is not uniform

Only a minority of prompt/timestamp groups contain both a known referred object and a known negative.

Many prompts describe:

- ego behavior;
- a general traffic situation;
- a scene with no referred external object;
- an event that does not occur at the selected timestamp.

A referred-track scorer cannot produce a meaningful object ranking for a no-target prompt unless the task includes an explicit `NO_TARGET` or abstention outcome.

This is a task-definition problem, not a neural-network capacity problem.

### 5.3 The model does not see candidate appearance

Each candidate receives the same global image feature for a camera. Candidates differ through their box geometry, mask, category, and other metadata.

Two nearby vehicles in the same camera therefore share the same visual scene vector. The scorer has no direct representation of the pixels or PE patch tokens inside each candidate region.

This is a reasonable smoke-test model for camera coverage. It is not yet a strong test of grounded entity selection.

### 5.4 Too few independent scenes

The nine logs provide only three logs per split and about 96 unique timestamps per split. The 2,880 groups are not 2,880 independent scenes; many are repeated prompt views of the same timestamp and candidate pool.

This is too little for a reliable generalization claim. Per-log results vary substantially. Group-level bootstrap intervals should not be treated as if all groups were independent; the next report should cluster uncertainty by log.

More data is necessary for confidence and distribution-shift testing. It is secondary to the label and task-conversion problems.

### 5.5 The camera mismatch was real but only partial

Front-center-only input could not directly represent many candidates. Seven-camera input fixed that part and improved the pooled result.

The remaining tracker shortcut shows that camera coverage was not the root cause of the entire failure.

## 6. What more data would and would not solve

More data would help with:

- seed variance;
- per-log confidence intervals;
- prompt diversity;
- city and scene diversity;
- the number of rankable positive examples;
- testing whether the known-label visual advantage generalizes.

More data would not by itself solve:

- unknown rows being omitted from training but retained in evaluation;
- prompts that have no referred external object;
- tracker confidence acting as a matched-versus-unmatched proxy;
- the absence of candidate-local visual features;
- a candidate pool that cannot support the claimed task.

The nine-log set is large enough to diagnose these issues. It is not large enough to claim broad generalization.

## 7. Options from here

### Option A: repair the measurement first — recommended

Use the existing nine-log assets and no new download.

Advantages:

- cheapest path;
- clarifies whether the visual signal is real;
- prevents spending on a larger model before the task is identifiable;
- preserves the current candidate pool for comparison.

Risks:

- may show that RefAV cannot support the intended task;
- known-only gains may disappear under per-log analysis.

### Option B: download more logs first

Select 30–50 complete logs and repeat the same experiment.

Advantages:

- better estimate of variance;
- more rankable groups and prompt families;
- stronger city and scene tests.

Risks:

- expensive and slow;
- may reproduce the same unknown/status shortcut;
- does not repair the current training/evaluation mismatch.

This should follow Option A, not replace it.

### Option C: pivot away from RefAV

Choose a task with dense labels and a clearer candidate interface.

Advantages:

- avoids the unknown-label problem;
- may provide a cleaner test of language-conditioned scoring.

Risks:

- loses continuity with the current RefAV work;
- requires a new task conversion and new baselines.

This becomes the correct option if no defensible unknown-aware protocol or independent candidate source can be built.

## 8. Recommended path

### Stage 1: repair the analysis on existing artifacts

Do this before downloading data or adding patch tokens.

1. Recompute known-label ranking and full-pool ranking as separate tasks.
2. Recompute hard-negative metrics by filtering each group to the actual matched positive/negative rows. Keep unknown-excluded and unknown-retained results separate.
3. Report unknown displacement, candidate availability, and abstention behavior.
4. Cluster confidence intervals by log and report per-log results.
5. Separate external-object prompts, ego prompts, and no-target prompts.
6. Add a tracker-score-plus-visual baseline to measure visual information beyond tracker confidence.
7. Keep all candidate rows and hashes identical across methods.

### Stage 2: test a better objective and candidate interface

Still use the existing nine logs.

Compare:

- known-label BCE;
- group-balanced pairwise loss;
- listwise ranking loss;
- an explicit unknown/abstention head;
- global pooled camera features;
- fixed candidate crops or ROI pooled features;
- tracker score included versus excluded.

The hard-negative construction must be fixed before labels are used for final evaluation. Label-dependent matched subsets can be diagnostics, but they cannot be presented as deployment-like candidate pools.

### Stage 3: expand independent data

Proceed only if Stage 1 and Stage 2 show a stable visual signal.

Target:

- 30–50 complete logs;
- at least about 10 logs per split;
- more than 1,000 rankable training groups;
- log-disjoint and city-disjoint evaluation where possible;
- exact prompt holdout plus manually reviewed paraphrase holdout;
- confidence intervals clustered by log.

Do not download the full 1 TB dataset unless this staged expansion shows a stable gain and broader coverage is necessary.

### Stage 4: test candidate-local PE features

After the expanded corrected baseline:

1. candidate ROI pooled PE;
2. candidate patch-token pooling;
3. candidate crop encoder;
4. multi-camera candidate-local fusion.

Match parameter count, precision, optimizer budget, batch size, and hardware. Compare every version against tracker score, geometry, candidate-only, and pooled PE controls.

## 9. Stopping rules

Stop the RefAV branch or pivot if:

- unknown candidates cannot receive an explicit evaluation treatment;
- no-target and ego prompts cannot be separated from referred-object prompts;
- an independent candidate pool cannot be created without target leakage;
- tracker score and geometry remain dominant after unknown-aware evaluation and hard-negative matching;
- candidate-local visual features do not add value on 30–50 independent logs;
- gains disappear under log, city, or prompt holdout.

Continue only if:

- the visual model beats the strongest matched control by at least `+0.03 mAP` or `+0.05 Recall@1`;
- clustered confidence intervals exclude zero;
- calibration does not materially worsen;
- tracker-score-plus-visual shows incremental value over tracker score alone;
- the gain survives independent-log and prompt-held-out testing.

## 10. What should remain deferred

Do not begin these yet:

- Qwen direct baseline;
- Qwen distillation;
- PE-Spatial;
- four-frame temporal input;
- six-camera or multi-camera scaling beyond this diagnostic;
- DriveLM conversion;
- NAVSIM/GTRS trajectories;
- Waymo preference ranking;
- deployment optimization;
- safety or closed-loop claims.

## 11. Files and artifacts

The current implementation and evidence are in:

- [Multiview protocol report](refav_multiview_baseline.md)
- [Project guide](DriveOne_Project_Guide.md)
- [Multiview scorer](../scripts/train_refav_multiview_baseline.py)
- [Multiview report generator](../scripts/report_refav_multiview.py)
- External results: `/ehsan/m.sadegh/driveone_assets/refav/refav_multiview_gate_v2/`

The external v2 report records the candidate-pool hash, camera coverage, seed results, prompt-holdout results, and paired bootstrap comparisons.

## 12. Plain-language conclusion

The model did not simply fail because there were too few images.

The first setup hid many target objects by using one camera. We fixed that, and performance improved.

The bigger issue is that most candidate rows have no confirmed label. The model is trained without those rows but tested with them. Tracker confidence can identify those rows, so the simple tracker control looks stronger. At the same time, the visual model performs better than tracker score on the smaller known-label comparison.

Therefore, the next step is to repair what the benchmark measures. More data comes after that. A larger model comes after both.
