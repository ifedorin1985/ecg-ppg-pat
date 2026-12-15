# Study analysis scripts

This directory contains the analysis source used for the pooled ECG–PPG study, including waveform preparation for the MOVER v2 archives and the minute-based PAT comparisons. Paths follow the archived project structure.

| Directory | Stage |
|---|---|
| mover | Assemble waveform excerpts, select waveform windows and form external scores |
| analysis/outputs | Signal preprocessing, matching, pressure reference and timing features |
| temporal_v2 | Training and inference for the frozen waveform comparators |
| validation3 | Barcelona sampling, screening and model evaluation |
| joint_audit | Reconstruct matched scoring inputs and recover the reference predictions |
| minute_pat | Estimate a search center, apply it to later windows and summarise the outcomes |
| paper_v4 | Landmark measurement implementation |

The pooled waveform analysis uses the source recordings, archived pair indices and prediction caches. Set ORIGINAL_SIGNAL_DIR to the directory containing the original VitalDB, MIMIC and Queensland files. Keep the MOVER v2 archives and intermediate selections in the MOVER project directory. Obtain MOVER access and files through UCI.

In the established project layout, run the following phases:

1. Stage the source waveforms, selected records, matched pair indices and original comparator scores.
2. Run minute_pat/minute.py, minute_pat/retry.py and minute_pat/live.py for each source group: bcn, mq, mover and vital.
3. Run minute_pat/scores.py, uncertainty.py, secondary.py, live_summary.py, common.py and verify.py from the same project layout.
4. Summarise the outputs with the report verification and figure scripts at repository root.

The analysis uses Python 3.10, NumPy, pandas, SciPy, WFDB, vitaldb, PyTorch and Matplotlib. The portable Barcelona workflow is at barcelona/ and includes its versioned dependencies and comparator checkpoints.
