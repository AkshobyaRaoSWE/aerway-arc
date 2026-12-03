# Additional swallowing EMG data audit

Checked 2026-12-02. This search did not verify a new, openly licensed, downloadable human submental/suprahyoid waveform dataset with usable continuous event annotations beyond the existing UCL and KCL sources. This is a search result, not proof that no other dataset exists. No additional training data were ingested and no authors were contacted.

## Priority lead: KCL 28528115 is restricted

**Electromyogram and Sound of Swallowing Events**, DOI [10.18742/28528115](https://doi.org/10.18742/28528115), is distinct from the already used KCL 33952399 release. Its public description reports 11 participants, 2.2 kHz EMG with 10–850 Hz analogue filtering, and sternohyoid/infrahyoid placement. Tasks include speech, cough, saliva, solid food and several water volumes. This is not the selected submental montage. Annotation files, waveform format, units and event-time alignment could not be inspected. [Institutional description](https://kclpure.kcl.ac.uk/portal/en/datasets/electromyogram-and-sound-of-swallowing-events/)

The authoritative repository API explicitly reports `King’s Internal Access Only`, confidential data, file embargo and participant-consent restrictions; it returns no public file list. Public metadata do not establish permission to train on the recordings. **Rejected for public-data ingestion.** [Repository metadata](https://api.figshare.com/v2/articles/28528115)

## Closest continuous suprahyoid study: no public data release verified

**An EMG-based Eating Behaviour Monitoring System with Haptic Feedback to Promote Mindful Eating** reports 16 participants, 28 recordings, 1024 Hz acquisition, masseter and suprahyoid electrodes, and synchronized clicker/video-assisted chew/swallow labels. The protocol includes baseline, speech and head motion. CSV capture is described, but that does not establish an available CSV download or released annotation schema. These properties make it a relevant prospective external evaluation source. [Paper, sections 3.1.1–3.1.3](https://kar.kent.ac.uk/96690/17/1-s2.0-S001048252200779X-main.pdf)

The inspected institutional record offers the article PDF, not waveform files. No separately licensed raw-data repository was verified in this search. The displayed publication license applies to the paper; it cannot be assumed to license an unpublished dataset. **Do not claim these recordings are available for training.** [Institutional record](https://kar.kent.ac.uk/96690/)

## Public files, wrong montage: Earable pilot

**A pilot study of the Earable device to measure facial muscle and eye movement tasks among healthy volunteers** reports 10 participants, morning/evening recordings, 16 tasks including swallowing, chewing and talking, and 250 Hz acquisition. Electrodes lie above the ears and on the mastoids, rather than under the chin. Published signals are separated EEG/EMG/EOG components; video-assisted task onset/offset annotations are described. It is a different signal domain, not a substitute submental training set. [Primary paper](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0000061)

Actual repository inspection found signal CSVs, feature CSVs and timestamp CSVs for subjects 0–9. The small inspected timestamp file uses seconds and task labels; its swallowing intervals span roughly 13 seconds, so they must not be treated as independently validated individual reflex boundaries. The GitHub tree contained no license file, and the repository API returned `license: null`. Dataset reuse rights remain unverified; paper accessibility does not resolve that omission. **Not ingested.** [File tree](https://github.com/Earable-ML/Pilot-Study-facial-muscle-and-eye-movement-classification/tree/main/data), [inspected timestamp file](https://github.com/Earable-ML/Pilot-Study-facial-muscle-and-eye-movement-classification/blob/main/data/timestamps/subject0/subject0_Morning_timestamps.csv), [repository metadata](https://api.github.com/repos/Earable-ML/Pilot-Study-facial-muscle-and-eye-movement-classification)

## Other screened sources

| Source | Verified obstacle | Decision |
|---|---|---|
| [Electromyography- and Bioimpedance-Based Detection of Swallow Onset](https://www.mdpi.com/1424-8220/24/20/6525) | Expert onset references exist, but the data-availability statement requires author request. EMG/BI measurement electrodes are lateral to the larynx. No public waveform/annotation download verified. | Research context only; no ingestion. |
| [sEMG-based automatic characterization of swallowed materials](https://pmc.ncbi.nlm.nih.gov/articles/PMC11100060/) | Reports 55 participants and 1000 Hz BITalino acquisition, but uses sternocleidomastoid EMG. Data are available on reasonable request, not a verified open download. | Wrong montage and access unresolved. |
| [Eating Assessment Tool-10 and Electrokinesiographic Study of Swallowing in Dementia](https://zenodo.org/records/20208649) | Suprahyoid measurements are described, but files are explicitly restricted. Raw-waveform availability, sampling rate and event annotation files were not verified. | No ingestion. |
| [Facial and Cervical Muscles in Parkinson's Disease During Speech Therapy](https://zenodo.org/records/20760172) | Repository explicitly marks files restricted. | No ingestion. |
| [Neuromuscular electrical stimulation and suprahyoid activity, Figshare 20022234](https://api.figshare.com/v2/articles/20022234) | CC BY 4.0 record, but all eight listed files are JPEG images rather than sampled waveform/annotation files. | An article's data-shaped repository entry is not a usable waveform dataset. |
| [Swallowing High Resolution Cervical Auscultation Signals](https://zenodo.org/records/4539695) | The repository describes accelerometer and microphone recordings, not EMG. | Do not relabel as an EMG dataset or use as waveform-compatible training data. |

## Consequence for model work

Continue measuring improvements on the already verified data under the frozen participant splits. No result above justifies pooling a new cohort into the current model. For any future source, require explicit reuse permission, real waveform inspection, channel/units/rate verification, participant IDs, and independent label-timebase checks before training. Different montage or task labels require a separately declared experiment.

Audit evidence retained locally under `local-data/research/additional-swallow/`: KCL metadata, Earable repository metadata and one small timestamp CSV. No restricted waveform download was attempted. Failed PDF retrievals did not create training inputs.
