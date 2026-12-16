# ECG–PPG timing and pulse-pressure ordering

Reproduction materials for the study of PAT calibration start, decision coverage, conditional accuracy and elapsed time.

## Verify the reported results

The summary checks require Python 3.10 or later and use the Python standard library.

    python -B verify_report.py

Install NumPy and Matplotlib to build the vector figures and LaTeX tables from the released aggregates.

    python -m pip install -r requirements.txt
    python -B make_assets.py

The pooled PAT report uses the released tables in results. common.csv holds the outcomes on the same 3,001 post-calibration pairs. coverage.csv and live_coverage.csv describe each start policy on its own eligible set. intervals.csv and live_intervals.csv contain the paired bootstrap contrasts. The Barcelona files describe the separate shared-offset assessment.

## Use the PAT estimator

pat.py implements the one-minute center estimate and the ten-second landmark detector. It accepts aligned ECG and PPG vectors at 500 Hz. Values outside available signal spans are represented by NaNs.

    from pat import calibrate, compare, measure_window

    calibration = calibrate(ecg_record, ppg_record, signal_anchor=True)
    delay_a = measure_window(ecg_a, ppg_a, calibration.center_ms)
    delay_b = measure_window(ecg_b, ppg_b, calibration.center_ms)
    direction = compare(delay_a, delay_b)

Use two windows after the end of the selected calibration. Each evaluation window contains 5,000 samples. Direction +1 means higher pulse pressure in B, -1 means higher pulse pressure in A, and 0 means a tie. A missing direction is represented by None.

## Reproduce the Barcelona waveform assessment

Barcelona SICU version 1.0.0 is read from the PhysioNet public mirror. The downloaded waveform files require about 2.6 GB of storage including working results, excluding the Python environment. Fetch the catalog and SHA256 checksums from PhysioNet with get_meta.py. For frozen neural inference, place the matching VitalDB checkpoint files in the paths listed in barcelona/weights.json. The report checks, figures and tables use the published aggregates and run without waveform files or model checkpoints.

    cd barcelona
    python -m pip install -r requirements.txt
    python -B get_meta.py
    python -B collect.py
    python -B screen.py 0 1
    python -B prepare.py
    python -B score.py
    python -B report.py

The downloader verifies the published waveform checksums. Scoring verifies checkpoint hashes. Reference aggregate tables are in barcelona/expected. The matched rows refer to 1,474 pairs from 98 recordings. Grid accuracy averages nine shared offsets. A flip is a change from the centered prediction, including a transition into or out of a tie.

## Data and citation

study_workflow/ contains the source scripts from the full pooled analysis, including the MOVER waveform pipeline. DATA_SOURCES.md cites the source datasets and their access terms. CITATION.cff records the author and institutional affiliation. Dataset and software citations are distinct.

## Optical comparator and PAT confidence

The follow-up tables compare PAT with a VitalDB-trained optical comparator on identical pairs, summarize the beat-index audit and provide the matched-coverage curves.

    python -B study_workflow/bspc_elsevier/pat_followup/plot.py

The figure uses the released aggregate CSV files. The waveform workflow uses the archived study directory structure and accesses source records locally. Use extract.py to rebuild feature and landmark summaries locally, then evaluate.py to rebuild the aggregate tables. The analysis scripts use NumPy, pandas, SciPy and scikit-learn.
