# DriveOne

**Language-conditioned object ranking in driving scenes, with data checks and controlled evaluation.**

DriveOne asks a focused question: given a driving scene, a text description, and a fixed set of tracked objects, can a model rank the object the description refers to? The repository contains the data adapters, matching and projection checks, baseline scorers, Qwen3-VL LoRA training, and evaluation code used to investigate that question.

This is a research prototype. The completed Qwen experiment is a small pilot; it does not establish general driving-question answering or safe driving decisions.

## What the project demonstrates

- **Data engineering:** join tracker predictions, scene annotations, poses, camera frames, and calibration; check object associations and candidate-pool hashes.
- **Evaluation design:** separate unknown labels from negatives, split by recording log, test metadata shortcuts, and distinguish object availability from model accuracy.
- **Model development:** compare frozen Perception Encoder features with Qwen3-VL-8B-Instruct and LoRA adapters.
- **Experiment discipline:** keep negative findings, use matched candidate rows for controls, report two seeds, and explain which comparisons remain incomplete.

## How it works

```mermaid
flowchart LR
    A[RefAV annotations + AV2 assets + tracker predictions] --> B[Candidate construction and association audit]
    B --> C[Log-disjoint groups with explicit unknown labels]
    C --> D[Deterministic and learned controls]
    C --> E[Seven camera views with candidate box overlays]
    E --> F[Qwen3-VL + optional LoRA]
    F --> G[YES minus NO token logits]
    G --> H[Rank candidates and evaluate]
    D --> H
```

The Qwen path puts the seven camera views into one fixed contact sheet. For each candidate, its projected box is drawn in the relevant panels. The model receives that image and the question, then produces a relevance score from the next-token logits. Known labels supervise training; unknown labels remain explicit during evaluation. Projection into an image is not proof that an object is unoccluded.

## Results and their limits

The pilot selects **100 rankable groups per split** from **40 logs**, assigned 24/8/8 to train/validation/test. Each pilot group is capped at **four candidates using known labels**. This is a controlled diagnostic, not a full-pool benchmark: it preferentially retains positives and known negatives and removes most unknown candidates.

Test results on the same capped rows:

| Method | mAP ↑ | Recall@1 ↑ |
|---|---:|---:|
| Random ranking | 0.5483 | 0.29 |
| Distance control | 0.6008 | 0.34 |
| Maximum projected-area control | 0.6125 | 0.46 |
| Qwen3-VL zero-shot | 0.7183 | 0.54 |
| Qwen3-VL + LoRA, seed 0 | **0.8283** | 0.70 |
| Qwen3-VL + LoRA, seed 1 | 0.8250 | **0.72** |

LoRA improves test mAP by about **0.109 on average** over zero-shot Qwen in this pilot. Prompts can repeat across the standard log-disjoint split, and nearby timestamps are correlated. These results do **not** demonstrate unseen-language generalization. The previous PE scorer used a different, much larger candidate pool, so its scores are not a matched comparison with this table.

See the [experiment report](docs/qwen_pilot_results.md) for calibration, controls, bootstrap limitations, and unfinished checks. These are historical recorded results; raw lab run artifacts and checkpoints are not distributed with this repository.

## Try the evaluation on CPU

No dataset, model weights, GPU, or lab access is required for this example:

```bash
git clone https://github.com/MSadegh-Eft/DriveOne.git
cd DriveOne
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[demo]'
python scripts/demo_refav_ranking.py
```

The demo uses a small **synthetic fixture**, runs the repository's deterministic ranking controls, and shows why an unknown object ranked above a referred object changes operational metrics. Its numbers are illustrative, not research results.

## Run tests

With Python 3.11:

```bash
python -m pip install -e '.[test]'
python -m unittest discover -s tests -q
```

Tests use temporary files and synthetic inputs. They cover matching, coordinate conversion, camera selection, split overlap, candidate hashes, unknown-label handling, and scoring utilities. They do not download checkpoints or run model training. [GitHub Actions](.github/workflows/tests.yml) runs the same suite on CPU.

## Reproduce a model experiment

Start with the [reproduction guide](docs/reproducing.md). It explains the required public sources, local directory setup, export schema, training and evaluation commands, hardware requirements, and the limits of reproducing the historical pilot. There is no requirement to use the original lab server or Conda environment names.

The datasets and pretrained weights have their own access and license terms:
[RefAV](https://github.com/cainand/refav),
[Argoverse 2](https://github.com/argoverse/av2-api),
[Le3DE2E tracker predictions](https://huggingface.co/datasets/CainanD/AV2_Tracker_Predictions),
[Perception Encoder](https://github.com/facebookresearch/perception_models), and
[Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

## Code map

| Location | Purpose |
|---|---|
| [`src/driveone/data/`](src/driveone/data/) | Data contracts, candidate matching, coordinate conversion, projection, and export |
| [`src/driveone/eval/refav_metrics.py`](src/driveone/eval/refav_metrics.py) | Deterministic controls and unknown-aware ranking metrics |
| [`src/driveone/qwen_scorer.py`](src/driveone/qwen_scorer.py) | Candidate overlays, contact sheets, token scoring, and LoRA setup |
| [`scripts/train_qwen_refav_scorer.py`](scripts/train_qwen_refav_scorer.py) | Zero-shot scoring, LoRA training, Rich/tqdm progress, and local metrics |
| [`scripts/run_qwen_group_controls.py`](scripts/run_qwen_group_controls.py) | Controls on the same selected rows as the Qwen pilot |
| [`tests/`](tests/) | Unit tests and regression checks |
| [`configs/`](configs/) | Experiment specifications; scripts use explicit CLI arguments |
| [`docs/`](docs/) | Results, reproduction instructions, and historical decisions |

## What went wrong—and what comes next

Earlier experiments exposed three problems: ambiguous tracker-to-label matching, treating unknown candidates incorrectly, and giving a front-camera model labels for objects outside that camera. The pipeline was corrected, and seven-camera PE input helped, but the learned PE scorer still failed to beat strong tracker/geometry controls. Those negative findings are retained in the [multiview report](docs/refav_multiview_baseline.md).

Qwen LoRA subsequently learned a relevance signal in the reduced pilot. The next research checks are a matched PE comparison, semantic prompt-family holdout, question/box ablations, and evaluation with the full candidate pool. Expansion is conditional on those checks—not on the size of the model.

For earlier design decisions, use the [documentation index](docs/README.md). Historical notes preserve the experiment sequence; old server paths in those notes are provenance references, not setup requirements.
