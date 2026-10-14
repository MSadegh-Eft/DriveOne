# Repository Map

| Path | Purpose | Depends on |
| --- | --- | --- |
| [`pyproject.toml`](../../pyproject.toml) | Package metadata and optional development/PE dependencies | Python packaging |
| [`src/driveone/data/refav_contract.py`](../../src/driveone/data/refav_contract.py) | Normalization, loading, schema inspection, leakage checks, split checks, and manifest hashing | Python standard library; pandas/pyarrow only for Feather |
| [`src/driveone/data/refav_tracker.py`](../../src/driveone/data/refav_tracker.py) | Converts public Valeo4Cast city-frame tracks to ego-frame candidates, transfers prompt labels, applies AV2 ROI/range filtering, and projects candidates into ring-camera images | `numpy`, `pandas`, `scipy`, `av2` in the `refav` environment |
| [`src/driveone/eval/refav_metrics.py`](../../src/driveone/eval/refav_metrics.py) | Computes deterministic ranking controls while keeping unmatched candidates explicit | `numpy` |
| [`src/driveone/data/__init__.py`](../../src/driveone/data/__init__.py) | Public exports for the data helpers | `refav_contract.py` |
| [`scripts/verify_refav.py`](../../scripts/verify_refav.py) | CLI wrapper that reads config, audits files, writes JSON, and enforces strict mode | `driveone.data.refav_contract` |
| [`scripts/prepare_refav_tracker.py`](../../scripts/prepare_refav_tracker.py) | Builds a reproducible derived candidate manifest from public tracker output and AV2 assets | `driveone.data.refav_tracker` |
| [`src/driveone/data/refav_tracker.py`](../../src/driveone/data/refav_tracker.py) | Performs coordinate conversion, matching, filtering, timestamp selection, and camera projection for the derived pilot | `numpy`, `pandas`, `scipy`, `av2` |
| [`src/driveone/data/refav_splits.py`](../../src/driveone/data/refav_splits.py) | Selects log-disjoint train/validation/test triplets with exact prompt overlap | Python standard library |
| [`scripts/smoke_test_pe.py`](../../scripts/smoke_test_pe.py) | Optional official PE-Core interface check | `torch`, Pillow, official `perception_models` package |
| [`scripts/run_refav_controls.py`](../../scripts/run_refav_controls.py) | Runs the deterministic RefAV control suite and writes a JSON result | `driveone.data.refav_contract`, `driveone.eval.refav_metrics` |
| [`scripts/select_refav_log_plan.py`](../../scripts/select_refav_log_plan.py) | Builds the reproducible repeated-prompt log plan from the full annotation table | `pandas`, `driveone.data.refav_splits` |
| [`scripts/export_refav_subset.py`](../../scripts/export_refav_subset.py) | Exports fixed train/validation/test ranking groups and JSONL files | `pandas`, `pyarrow` |
| [`scripts/extract_pe_features.py`](../../scripts/extract_pe_features.py) | Extracts frozen PE pooled image and text features for a subset | official `perception_models`, `torch`, Pillow |
| [`scripts/train_refav_baselines.py`](../../scripts/train_refav_baselines.py) | Trains candidate-only, metadata-only, task-ID, and pooled-PE controls | `torch` |
| [`src/driveone/data/refav_multiview_export.py`](../../src/driveone/data/refav_multiview_export.py) | Attaches the fixed seven-camera frame set to the unchanged Le3DE2E candidate pool | `numpy`, AV2 helpers, camera assets |
| [`scripts/export_refav_multiview.py`](../../scripts/export_refav_multiview.py) | Writes the deterministic seven-camera JSONL export and provenance manifest | multiview data adapter |
| [`scripts/build_refav_prompt_split.py`](../../scripts/build_refav_prompt_split.py) | Checks normalized prompt ownership and reports whether prompt holdout is large enough | JSONL export |
| [`scripts/extract_pe_multiview.py`](../../scripts/extract_pe_multiview.py) | Extracts frozen PE image features for all camera frames and text features for all prompts | official `perception_models`, `torch`, Pillow |
| [`scripts/train_refav_multiview_baseline.py`](../../scripts/train_refav_multiview_baseline.py) | Runs matched front/all-camera controls and the smallest question-conditioned camera scorer | `torch`, frozen PE cache |
| [`scripts/report_refav_multiview.py`](../../scripts/report_refav_multiview.py) | Produces candidate-count, hard-negative, coverage, and paired-bootstrap gate report | `numpy`, external result JSON |
| [`tests/test_refav_multiview.py`](../../tests/test_refav_multiview.py) | Tests camera order, unknown preservation, fixed-frame policy, prompt normalization, and metric bounds | multiview adapter and baseline metrics |
| [`scripts/diagnose_refav_protocol.py`](../../scripts/diagnose_refav_protocol.py) | Runs the CPU-only shortcut and label/geometry diagnosis on fixed subsets | `driveone.eval.refav_diagnosis` |
| [`src/driveone/eval/refav_diagnosis.py`](../../src/driveone/eval/refav_diagnosis.py) | Computes label distributions, visibility/geometry summaries, stratified controls, and the diagnosis decision | `numpy`, `driveone.eval.refav_metrics` |
| [`configs/refav_pilot.yaml`](../../configs/refav_pilot.yaml) | Protocol, provenance, candidate restrictions, split rules, and strict requirements | Verifier |
| [`tests/test_refav_contract.py`](../../tests/test_refav_contract.py) | Unit tests for normalization and contract logic | Data helpers |
| [`tests/test_refav_tracker.py`](../../tests/test_refav_tracker.py) | Unit tests for one-to-one candidate/annotation matching | Optional tracker dependencies |
| [`tests/test_verify_script.py`](../../tests/test_verify_script.py) | CLI test for an empty data root | Verifier |
| [`docs/initial-experiment.md`](../../docs/initial-experiment.md) | Human-readable experiment order and controls | Config and contract |
| [`docs/obsidian/Development Roadmap.md`](Development%20Roadmap.md) | Plain-language reading order and staged research plan | Repository state |
| [`docs/refav_data_contract.md`](../../docs/refav_data_contract.md) | Formal contract and recorded real-data audit result | Official RefAV/AV2 facts |
| [`docs/refav_baseline_smoke.md`](../../docs/refav_baseline_smoke.md) | Reproduction record and early gate decision for frozen-PE controls | External subset and PE artifacts |
| [`docs/refav_protocol_diagnosis.md`](../../docs/refav_protocol_diagnosis.md) | Results and decision from the 500-group protocol-diagnosis gate | External diagnosis JSON |
| [`docs/refav_multiview_baseline.md`](../../docs/refav_multiview_baseline.md) | Results and decision from the all-seven-camera frozen pooled-PE gate | External multiview export and result JSON |
| [`docs/DriveOne_Project_Guide.md`](../DriveOne_Project_Guide.md) | Linear, plain-language explanation of the project, roadmap, code, and current evidence | Repository state and external run artifacts |
| [`README.md`](../../README.md) | Short entry point for contributors | All of the above |
| [`CONTRIBUTING.md`](../../CONTRIBUTING.md) | Rules that prevent invalid experiments and untracked artifacts | Project policy |
| [`.gitignore`](../../.gitignore) | Keeps data, weights, reports, manifests, and build artifacts out of Git | Git |

## Empty directories

`configs/`, `experiments/`, `scripts/`, `src/driveone/`, and `tests/` contain `.gitkeep` files from the initial repository layout. They reserve places for future work; they are not executable components.

## Runtime versus documentation

The data runtime path is:

`public Valeo4Cast pickle + AV2 assets` → `scripts/prepare_refav_tracker.py` → `src/driveone/data/refav_tracker.py` → `derived Feather manifest` → `scripts/verify_refav.py` → `src/driveone/data/refav_contract.py` → JSON audit/manifest.

The PE smoke test is a separate path because it depends on a heavy external
model environment. It verifies the released visual checkpoint and records the
external tokenizer interface; it does not implement the DriveOne question
encoder. The Markdown docs explain the intended scientific protocol but do not
run automatically.
