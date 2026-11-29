# UCL raw submental EMG ingestion

Source: [sEMG of Swallowing, Coughing and Speech](https://rdr.ucl.ac.uk/articles/dataset/sEMG_of_Swallowing_Coughing_and_Speech/24297766), version 1, [CC0 repository metadata](https://api.figshare.com/v2/articles/24297766). Downloaded source files and derived sessions belong under gitignored `local-data/`, never the public code repository.

```sh
mkdir -p local-data/ucl-swallowing
curl --fail --location --retry 3 --continue-at - 'https://ndownloader.figshare.com/files/42865813' --output local-data/ucl-swallowing/source.zip
uv run --frozen python scripts/import_ucl_emg.py local-data/ucl-swallowing/source.zip local-data/ucl-swallowing/imported
```

The importer verifies the archive against the repository's published MD5 `596fa1666c8048298b5fc83e0e28b751`, computes SHA-256 provenance, and reads only `Raw` CSV members directly from ZIP. It does not extract arbitrary archive paths or import the processed duplicate recordings. Existing outputs are never overwritten.

## Preserved meaning

- Source README identifies participants P1–P8 as controls and P9–P11 as throat-cancer participants, with four visits per person. Participant and visit identifiers survive import. A visit is not proof of unchanged electrode placement: source notes explicitly allow repeated baselines after detachment.
- Native sample rate is 2,000 Hz. Only the submental channel enters `emg`; source mV are multiplied by 1,000 to store uV. No extra filtering, resampling, rectification or normalization occurs during import. The original archive preserves all chest, airflow and microphone columns.
- `source_activity` preserves the original sixth-column IDs at the same sample rate: 0 `source_null`, 1 `swallow_preparation`, 2 `swallow_reflex`, 3 `cough`, 4 `speech`.
- Actual raw baseline files have only five columns and no activity labels. They receive invalid/NaN annotation samples, not invented rest labels. `source_null` includes unspecified activity; it does not mean confirmed rest or noise.
- Legacy binary `awake`/`night_audio` labels remain empty. Public activity recognition is a separate task; no pressure-hold training permission is implied.
- Every output session preserves source member name, CSV SHA-256, archive SHA-256, unit conversion, channel placement, acquisition bandwidth and ontology. `manifest.json` lists sessions; `ingestion-report.json` records durations, counts and exclusions.

## Quality and limits

Finite EMG samples are numerically valid. This is not proof of good contact or absence of clipping: no hardware rails, lead-off flags or independent quality annotation were supplied. Nonfinite samples stay invalid. Nonfinite activity labels stay unlabelled; unknown finite/fractional activity IDs are rejected rather than mapped into an existing class.

EMG and annotation columns share original CSV row indices. This establishes structural indexing, not an independently measured synchronization error. Annotation independence and event-boundary uncertainty remain unverified. Neither press labels nor pressure-quality labels exist in this import.

Use separate participants for train/validation/test, retaining all visits and recordings of each participant in one group. A model trained on this source may recognize its documented activity classes; it cannot claim palate-press correctness, clinical swallowing diagnosis or hardware generalization.

## Executed full-cohort import

All 1,243 raw recordings imported successfully: 11 participants, 44 visits, 24,690.022 seconds (about 6.86 hours). Fifty recordings have no activity column; 6,128,973 samples remain unlabelled. No nonfinite submental samples were found, which does not establish contact or clipping quality.

Preserved class sample counts: source null 29,628,237; swallow preparation 5,480,676; swallow reflex 1,687,173; cough 583,436; speech 5,871,549. These are sample counts, not independent examples or event counts.

Verified source archive SHA-256: `bd4f1f348dcf0a9904efeccd97182fbdb41674002a4fc851bac3d4cee1aebe8a`.

Actual baseline, speech and swallow files were reloaded from saved sessions and compared against original CSV values: unit conversion, every label and every validity flag matched exactly. This checks ingestion, not model accuracy. Local evidence: `local-data/ucl-swallowing/imported/ingestion-report.json` and `runs/ucl-public-activity/ingestion-roundtrip.json`.
