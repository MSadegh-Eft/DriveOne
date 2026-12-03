# Documentation

For a first review, read these in order:

1. [Repository overview](../README.md): the task, implementation, results, and limitations.
2. [Qwen pilot results](qwen_pilot_results.md): what was measured and which comparisons are still missing.
3. [Reproduction guide](reproducing.md): CPU demo, tests, data requirements, and model commands using your own paths.
4. [Data contract](refav_data_contract.md): label semantics and the checks behind candidate ranking.
5. [All-camera PE experiment](refav_multiview_baseline.md): the earlier negative result and camera-coverage diagnosis.

## Historical engineering record

The remaining notes and the Obsidian vault preserve earlier hypotheses, failed gates, and development decisions. They include old machine paths and stage-specific instructions, such as a prohibition on starting Qwen before a particular earlier gate. Those passages describe the state at that time; they are not the current setup guide.

The [project guide](DriveOne_Project_Guide.md) explains the earlier pipeline in detail. The [40-log data checkpoint](qwen_data_expansion_40.md) records the later expansion. The top-level README and Qwen pilot report provide the current public summary.

Large assets and generated PDFs are excluded from Git. A reference to an old external artifact documents provenance; it does not mean that artifact is included in this repository or currently available for download.
