# Contributing

DriveOne is an experimental referred-track ranking project. Changes should make the data assumptions and evaluation easier to inspect.

1. Follow the [reproduction guide](docs/reproducing.md) for setup. Use local paths or environment variables in runnable examples.
2. Run `python -m unittest discover -s tests -q` before submitting a change. Add regression tests for changes to matching, candidate membership, split logic, or metrics.
3. Keep candidate construction independent of relevance labels. Any label-conditioned subsampling must be identified as a diagnostic, with the same rows supplied to all compared methods.
4. Preserve unknown labels. Exclude them from supervised loss; report separately how they affect ranking.
5. Keep logs disjoint across train, validation, and test. Exact prompt-string holdout and semantic prompt-family holdout are different claims.
6. Record the source revisions, data and split hashes, seed, hardware, precision, and code commit for each experiment. Explain incomplete provenance rather than inventing missing records.
7. Keep datasets, model weights, feature caches, checkpoints, and generated runs outside Git. Small synthetic examples belong in `examples/`.
8. Report negative results and mismatched comparisons. Do not infer driving safety or deployment readiness from offline relevance metrics.

The YAML files describe experiments; they are not automatically loaded by the training scripts. Use each script's `--help` for the executable interface. Historical protocols remain documented even when a later experiment supersedes them.
