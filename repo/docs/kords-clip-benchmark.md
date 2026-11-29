# KORDS: separate event-clip benchmark

[Official dataset](https://kcl.figshare.com/articles/dataset/33952399), public release v02, [CC BY 4.0 metadata](https://api.figshare.com/v2/articles/33952399). Do not pool its labels or participants with the UCL benchmark. Cross-dataset participant overlap is unknown.

Dataset attribution: Ernest Kamavuako, Xin Chen and Iman Ismail, as listed in the [official repository metadata](https://api.figshare.com/v2/articles/33952399).

Actual public metadata contains 4,053 curated PASS clips from 38 people across 41 visits. Activity counts: Fluid 820, Solid 821, Saliva 843, Cough 793, ThroatClearing 776. Each MAT contains `data[40001,3]`, 20,000 Hz, column names, participant/session ID and activity. The first real MAT was downloaded and these fields matched its manifest. No physical EMG unit is supplied in the verified MAT metadata, README or data dictionary; source values are never labelled uV.

## Fixed experiment

- Separate five-class **event-clip** classification; no within-clip event onset/offset is available.
- Upper/suprahyoid EMG only. Throat sound and lower/infrahyoid EMG are excluded from predictors.
- Explicit anti-alias resampling: SciPy `resample_poly(x,1,10,window=('kaiser',5.0),padtype='constant')`, producing 4,001 samples. Omit the final resampled sample, then form four contiguous 500 ms windows of 1,000 samples at 2 kHz.
- Compute RMS, mean absolute value, waveform length per second and RMS slope in unknown source units, subtracting each window's mean. Average the four feature vectors into one clip vector. No pressure calibration or physical scaling is invented.
- Freeze participant groups with seed 42 before waveform feature extraction: 24 train, 7 validation, 7 test. All visits follow the person.
- Random forest: 200 trees, max depth 8, minimum leaf 2, balanced class weights, seed 42, one CPU job. Fixed architecture; validation/test are separate, neither used to fit this baseline.
- Report class precision/recall/F1, confusion matrix, per-person metrics, participant-bootstrap uncertainty, exclusions and timing. Confidence is an uncalibrated RF score; no abstention policy is tuned in this fixed clip experiment.

The result requires the full two-second clip context plus processing. It is not evidence of 500 ms live recognition, repetition counting, background rejection, palate-press quality or clinical diagnosis. Source curation excludes failed clips and there is no rest/noise class. Exact electrode geometry and physical scaling still require clarification before transfer to Arc hardware.

## Reproduce

```sh
mkdir -p local-data/kords
curl --fail --location --retry 3 --continue-at - 'https://ndownloader.figshare.com/files/69180217' --output local-data/kords/processed-clips.zip
curl --fail --location 'https://ndownloader.figshare.com/files/69180202' --output local-data/kords/processed_clip_manifest.csv
uv run --frozen python scripts/benchmark_kords.py local-data/kords/processed-clips.zip local-data/kords/processed_clip_manifest.csv runs/kords-clip-baseline
```

The runner checks the published MD5 for both archive and manifest, records SHA-256 provenance and every member hash, verifies MAT identity/channel geometry against metadata, and writes splits before features. It never extracts arbitrary archive paths or exports executable/pickled model weights. Original recordings and feature caches remain local.

The original release's [README](https://ndownloader.figshare.com/files/69180208) describes preprocessing and participant/session separation. Its reproducibility code explicitly excludes private long-recording-to-clip mappings, so this review does not invent continuous event timings from the clips.

## Executed participant-held-out result

The complete official clip archive and manifest passed their published MD5 checks. All 4,053 MAT files matched manifest identity, rate and channel geometry. No clip was excluded by the finite/flatline checks; source PASS curation still limits the population assessed.

| Partition | People | Clips | Accuracy | Macro F1 |
|---|---:|---:|---:|---:|
| Validation | 7 | 723 | 0.3126 | 0.3104 |
| Test | 7 | 790 | 0.3570 | 0.3409 |

Test class results:

| Activity | Precision | Recall | F1 | Clips |
|---|---:|---:|---:|---:|
| Fluid | 0.2449 | 0.1500 | 0.1860 | 160 |
| Solid | 0.3574 | 0.6346 | 0.4573 | 156 |
| Saliva | 0.3125 | 0.2134 | 0.2536 | 164 |
| Cough | 0.4661 | 0.3438 | 0.3957 | 160 |
| ThroatClearing | 0.3730 | 0.4600 | 0.4119 | 150 |

Mean per-person test macro F1: 0.3048; 95% participant-bootstrap interval [0.1739, 0.4615]. This interval is for the mean of person-level scores, not the pooled test macro F1. Only seven test participants contribute.

This baseline does not establish reliable five-class recognition. Fluid/solid/saliva and cough/throat-clearing confusions remain substantial. No rest, noise or tongue-press performance has been measured. No KORDS pretrained-transfer run was performed.

Local timings: complete feature extraction 26.319 s, RF fit 0.662 s, test prediction 0.0213 ms per clip. Prediction timing excludes the required two-second context and preprocessing. These are offline laptop measurements, not phone/board latency.

Source archive SHA-256: `91bd8bd422991f7bb21fb2d61e5c8427d8d253d719697450197595f3706a661b`.

Clip-manifest SHA-256: `4d3340e3b26266cd029e6e16320947823b45cfced7b786b9729dcf7539c70384`.

## Publication boundary

Publish only code/tests, this document, `protocol.json`, `timing.json`, and `public-summary.json` from `runs/kords-clip-baseline`. The allowlisted public summary contains aggregate confusion matrices, class metrics, participant-count statistics and uncertainty, with no individual identifiers or signals.

Keep `splits.json`, `validation.json`, `test.json`, `*-predictions.json`, `source-member-hashes.json`, `features.npz`, downloaded metadata and MAT files local. These contain pseudonymous participant/clip identifiers or individual observations.
