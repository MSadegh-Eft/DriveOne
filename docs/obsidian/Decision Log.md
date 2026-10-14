# Decision Log

## 2026-10-08 — Frozen pooled-PE gate failed

**Decision:** Do not add patch tokens or expand to Qwen, temporal frames,
trajectories, or distillation.

**Evidence:** On the corrected official Le3DE2E causal pool, pooled PE test mAP
was 0.0668 (seed 0) and 0.0569 (seed 1). Task ID was 0.0787/0.0718,
metadata-only was 0.0830/0.0810, and fixed front-center projected area was
0.1964. Pooled PE also had worse seed-0 ECE than task ID. The source pool
itself is label-independent and hash-stable, but fixed front-center projection
covers only 46.0% of test positive rows.

**Next reversal condition:** Only reconsider patch tokens after defining a fair
multi-camera candidate representation and rerunning a matched pooled baseline,
or after choosing a different candidate interface with adequate visual
coverage. The machine-readable decision is
`POOLED_BASELINE_GATE_FAILED`.

## 2026-10-03 — Start with a feasibility gate

**Decision:** Build a RefAV referred-track ranking gate before implementing the full DriveOne scorer, temporal variants, trajectory work, or distillation.

**Reason:** A compact experiment can invalidate the central candidate interface before substantial GPU spending.

## 2026-10-03 — Keep official annotations separate from candidates

**Decision:** Treat the downloaded scenario-mining Feather as ground-truth annotation only.

**Reason:** It contains relevance labels and geometry but no tracker confidence, camera association, image path, or 2D crop. Calling it a tracker candidate file would make the result uninterpretable.

## 2026-10-03 — Preserve multiple positives

**Decision:** Use a multi-positive ranking contract and keep Recall@1 secondary.

**Reason:** RefAV prompts can refer to multiple objects and multiple timestamps. A single winner label would discard the official task semantics.

## 2026-10-03 — Defer PE and distillation claims

**Decision:** Add a PE interface smoke test but do not claim patch-token usability until the official environment and checkpoint are run. Defer Qwen and distillation.

**Reason:** Interface shape, text length, and patch-token exposure must be measured, and the non-distilled baseline must exist before teacher comparisons are meaningful.

## 2026-10-07 — Supersede the first learned-baseline numbers

**Decision:** Use only the corrected frozen-PE baseline artifacts for decisions.

**Reason:** The first run normalized projected boxes with the wrong source image
dimensions and compared pooled PE against a task-ID model that did not receive
the same pooled image input. The corrected 200- and 500-group runs use the
1550×2048 front-center image size and give task ID and pooled PE the same image
input. The corrected pooled-PE result remains below tracker-score and
projected-area controls, so patch tokens stay deferred.

## How to use this log

Add future entries with date, decision, evidence, and what would cause the decision to be reversed. This keeps the research process auditable as the project grows.

## 2026-10-08 — Correct the evaluator before choosing a new source

**Decision:** Rerun the candidate-source audit with corrected matching and
external-only controls before replacing the tracker or stopping RefAV.

**Evidence:** The previous evaluator marked any local multiple-edge match as
ambiguous and converted unknown rows to operational negatives. The corrected
global assignment has no equal-cost ties in the nine-log audit. The causal pool
has 98.3%, 99.0%, and 99.1% availability at 1 m, 2 m, and 4 m, and its pool
hashes are unchanged. Synthetic ego rows are now excluded from external
controls. The data decision is `POOLED_BASELINE_GATE_READY`; the learned-model
gate remains pending.

**Next reversal condition:** If the corrected pooled baseline cannot beat the
strongest matched control by the preregistered margin, or if new label-
independent source/association checks fail, stop expanding the RefAV branch.

## 2026-10-08 — Keep RefAV as oracle-only

**Decision:** Do not train DriveOne on the available Le3DE2E candidate pool.
Keep RefAV as an oracle-candidate or negative diagnostic unless an independent
detector/tracker source is found.

**Evidence:** The official conversion was replayed on nine logs with all seven
camera views at the native tracker timestamps. Conservative external-object
availability was 68.6% at 2 m, with 71.7% at 1 m and 59.2% at 4 m. The
ground-truth oracle reached 100% availability and projection. Tracker-score
and distance controls reached 0.533 and 0.446 mAP on the official replay pool.

**What would reverse it:** An independently generated, label-independent pool
must reach at least 80% external referred availability, at least 90% projection,
matching-threshold change no larger than 10 points, and no dominant metadata
shortcut on the same candidates.

## 2026-10-14 — All-camera repair helps but does not pass the scorer gate

**Decision:** Keep patch tokens, Qwen, temporal input, trajectories, and
distillation deferred.

**Evidence:** The seven-camera export preserved the Le3DE2E causal candidate
pool hash and had all seven camera frames at every selected timestamp. Frozen
all-camera pooled PE scored 0.1238 and 0.1353 test mAP for seeds 0 and 1,
above the corrected front-camera pooled results of 0.0716 and 0.0741.
Tracker-score ranking still scored 0.1625 mAP, and maximum projected-area
ranking scored 0.1002 mAP with 0.0811 Recall@1. The corrected exact-prompt
holdout has 158/186/121 rankable train/validation/test groups and zero
normalized prompt overlap, but it does not test semantic paraphrase
generalization.

**Next reversal condition:** Repeat the same controls on more independent
complete logs and require the all-camera scorer to beat tracker and metadata
controls under hard negatives, log-disjoint testing, and a valid prompt-held-
out split. Otherwise stop the RefAV branch or redesign its candidate pool.
