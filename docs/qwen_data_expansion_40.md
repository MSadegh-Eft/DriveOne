# 40-log Qwen data checkpoint

> Historical experiment record. For current results and portable setup, see the
> [documentation index](README.md). External server paths below are provenance references.

This document records the data state before the Qwen zero-shot and LoRA runs.
It is a data checkpoint, not a model result.

## What was completed

- The selected RefAV expansion contains 40 log-disjoint validation logs: 24
  train, 8 validation, and 8 test.
- Each selected log has the seven ring cameras, ego pose, calibration, and map
  metadata needed by the current experiment. LiDAR was not downloaded.
- The official Le3DE2E tracker and official RefAV scenario annotations were
  used. Candidate rows were built before prompt labels were attached.
- The repaired table contains 13,942,070 rows and is stored outside Git at
  `/ehsan/m.sadegh/driveone_assets/refav/refav_expansion_40/refav_le3de2e_repaired_40.feather`.
- The final Qwen group files contain 63,010 groups:
  - train: 37,940;
  - validation: 12,530;
  - test: 12,540.
- Unknown labels remain `null`. Candidates with no camera frame remain in the
  group with null frame metadata. They were not removed from the pool.

## Prompt holdout result

The exact normalized-string solver reports `PROMPT_HOLDOUT_READY`:

| split | groups | rankable groups | prompt strings |
|---|---:|---:|---:|
| train | 34,824 | 6,446 | 169 |
| validation | 7,364 | 1,042 | 42 |
| test | 9,410 | 2,116 | 53 |

There are near-duplicate prompts crossing splits. The result therefore supports
an exact prompt-string holdout only. It must not be described as a semantic
paraphrase or template-family holdout until those prompt families are grouped
and re-split.

## Important implementation details

`build_refav_qwen_groups.py` normalizes nested Feather values that pandas may
return as NumPy arrays. It identifies a camera frame by its image path, because
19-digit nanosecond timestamps can lose precision when temporarily represented
as floating-point values. It derives the exact timestamp from the image
filename and preserves `null` for unavailable frames.

## What this does not prove

More data does not prove that Qwen will learn the question or the visual
relevance signal. The candidate pool can still contain tracker and geometry
shortcuts, and the prompt holdout still has near-duplicate leakage. The next
scientific step is a fixed-subset Qwen loading smoke test, followed by a small
zero-shot evaluation and then LoRA only after the input and label controls are
reproducible.

## External artifacts

- Download manifest:
  `/ehsan/m.sadegh/driveone_assets/refav/refav_expansion_40/download_manifest.json`
- Repaired-data manifest:
  `/ehsan/m.sadegh/driveone_assets/refav/refav_expansion_40/refav_le3de2e_repaired_40_manifest.json`
- Qwen group manifest:
  `/ehsan/m.sadegh/driveone_assets/refav/refav_expansion_40/qwen_groups/manifest.json`
- Prompt split manifest:
  `/ehsan/m.sadegh/driveone_assets/refav/refav_expansion_40/qwen_groups/prompt_split_manifest.json`

