# Data sources

The analyses use ECG, PPG and invasive arterial pressure from the sources below. The workflow selects and resamples channels and constructs window pairs. The repository distributes software and aggregate result tables. Obtain waveforms from the original provider.

| Source | Role in the study | Citation and access |
|---|---|---|
| VitalDB | Source reference and training of the frozen CNN and ResNet1D | Lee et al., Scientific Data, 2022. [Publication](https://doi.org/10.1038/s41597-022-01411-5) · [VitalDB data](https://vitaldb.net/dataset/) · [Terms](https://vitaldb.net/docs/?documentId=General%2FTerms_and_Conditions.md&format=pdf) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| MIMIC Database v1.0.0 | External pooled PAT assessment and development waveform comparisons | Moody and Mark, PhysioNet. [Dataset DOI](https://doi.org/10.13026/C2JS34) · [Dataset and ODC Attribution License v1.0](https://physionet.org/content/mimicdb/1.0.0/) |
| University of Queensland Vital Signs Dataset | Four external anaesthesia cases | Liu, Görges and Jenkins, Anesthesia & Analgesia, 2012. [Publication](https://doi.org/10.1213/ANE.0b013e318241f7c0) · [Dataset and CC BY-NC 3.0 terms](https://outbox.eait.uq.edu.au/uqdliu3/uqvitalsignsdataset/download.html) |
| MOVER v2 waveforms (EPIC and SIS) | Two external waveform subsets from one institution | Samad et al., JAMIA Open, 2023. [Publication](https://doi.org/10.1093/jamiaopen/ooad084) · [Dataset DOI](https://doi.org/10.24432/C5VS5G) · [UCI data-use agreement and access](https://mover.ics.uci.edu/download.html) |
| Barcelona SICU signals v1.0.0 | External pooled PAT assessment and separate timing-offset evaluation | Marrero Garcia et al., PhysioNet, 2026. [Dataset DOI](https://doi.org/10.13026/hgz9-s056) · [Dataset and CC BY 4.0 terms](https://physionet.org/content/barcelona-sicu-signals/1.0.0/) · [PhysioNet citation](https://doi.org/10.1038/s44360-026-00096-z) |

The MOVER data-use agreement governs source access and redistribution. The study_workflow directory includes the source analysis code used for the MOVER results.

The full waveform-to-result workflow in barcelona uses the Barcelona catalog and files distributed by PhysioNet. The pooled report is reproduced from the released aggregate outputs. The PAT module provides the waveform-level estimator for already selected and aligned inputs.
