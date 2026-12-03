# Qwen scorer pilot results

This is the first Qwen3-VL LoRA pilot on the expanded RefAV data. It is a
smoke experiment, not the final 40-log result.

## Exact setup

- Data: 40 selected logs, split 24 train / 8 validation / 8 test.
- Selection: 100 rankable groups per split.
- Candidate cap: four candidates per group.
- The cap keeps known positives and known negatives before unknown candidates.
- Unknown candidates that survive the label-conditioned cap stay in the ranking
  pool and are not converted to negatives. Most unknowns are removed by the cap;
  this is not a full-pool operational benchmark.
- Images: seven ring cameras in fixed order, arranged into one 896×336
  contact sheet before processor resizing, with candidate box overlays. The
  capped pilot used a processor maximum of 12,544 pixels for that sheet.
- Model: Qwen3-VL-8B-Instruct.
- LoRA: rank 16, alpha 32, dropout 0.05, target projections
  `q_proj,k_proj,v_proj,o_proj`, two epochs, learning rate 1e-5,
  gradient accumulation 8.
- The current pilot uses the standard log-disjoint split. Prompts can still
  repeat across splits, so it is not yet a clean language-generalization test.
- The model currently uses single-token `YES` and `NO` verbalizers because
  Qwen tokenizes `RELEVANT` and `NOT_RELEVANT` into multiple tokens. The
  prompt defines YES as relevant and NO as not relevant.

## Qwen results

These are operational ranking metrics: unknown candidates remain in the pool.

| method | split | groups | mAP | Recall@1 | NLL | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen zero-shot | train | 100 | 0.6675 | 0.48 | 0.8557 | 0.2692 | 0.2242 |
| Qwen zero-shot | validation | 100 | 0.7967 | 0.65 | 0.8034 | 0.2617 | 0.1971 |
| Qwen zero-shot | test | 100 | 0.7183 | 0.54 | 0.8495 | 0.2661 | 0.2038 |
| Qwen LoRA seed 0 | train | 100 | 0.7631 | 0.61 | 0.6071 | 0.2062 | 0.0909 |
| Qwen LoRA seed 0 | validation | 100 | 0.8692 | 0.77 | 0.6469 | 0.2236 | 0.0788 |
| Qwen LoRA seed 0 | test | 100 | 0.8283 | 0.70 | 0.6143 | 0.2113 | 0.0612 |
| Qwen LoRA seed 1 | train | 100 | 0.7789 | 0.64 | 0.6086 | 0.2067 | 0.0837 |
| Qwen LoRA seed 1 | validation | 100 | 0.8292 | 0.71 | 0.6516 | 0.2253 | 0.0769 |
| Qwen LoRA seed 1 | test | 100 | 0.8250 | 0.72 | 0.6168 | 0.2124 | 0.0617 |

On this small test subset, LoRA seed 0 improves over Qwen zero-shot by 0.1100
mAP and 0.16 Recall@1. Seed 1 gives a similar test mAP and Recall@1. This is
evidence that the adapter can learn the pilot labels. It is not evidence yet
that the model generalizes to unseen wording, new cities, or a larger
candidate pool.

A preliminary log-clustered bootstrap over the eight test logs gives a mean
LoRA-minus-zero-shot mAP difference of **+0.109**, with a 95% interval of
approximately **[+0.043, +0.172]**. This is a useful reproducibility check, but
it is not the required paired per-group interval; the pilot has not saved raw
per-group score arrays yet.

## Same-row deterministic controls

The controls use exactly the same selected 100 test groups and the same
four-candidate cap.

| control | mAP | Recall@1 |
|---|---:|---:|
| random | 0.5483 | 0.29 |
| tracker score | 0.3325 | 0.03 |
| candidate distance | 0.6008 | 0.34 |
| maximum projected area | 0.6125 | 0.46 |
| category frequency | 0.3200 | 0.01 |
| oracle | 1.0000 | 1.00 |

Qwen LoRA is above these controls on this pilot. The comparison is still
limited because it uses only 100 groups, a label-conditioned cap, and
repeated prompt strings across splits. Both LoRA seeds are reported above.

## What remains pending

1. Compute paired per-group differences and confidence intervals.
2. Run LoRA on the exact prompt-held-out split.
3. Compare against the all-camera PE scorer and controls on identical rows.
4. Only after those checks, scale to the full selected 40-log training set.

The earlier all-camera PE result is not a direct numerical baseline for this
table: it used a different nine-log evaluation artifact and a much larger,
uncapped candidate pool. Its test mAP was 0.1238/0.1353 for seeds 0/1.

## Reproduction status

These are historical recorded results. Raw run directories, model adapters, and
exact pilot membership manifests are not distributed with this repository.
See the [reproduction guide](reproducing.md) for independent runs using your own
storage. The reported bootstrap interval is preliminary; missing per-group
arrays prevent retroactive paired analysis of these runs.
