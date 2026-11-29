# Arc acquisition decision: SUB-MIDLINE-1 v1

Status: selected engineering target for the January 1, 2027 control-subject demo. Physical qualification and participant collection are not complete. This document does not authorize connecting the prototype to a person.

## Decision

Use **one bipolar submental channel measuring the mixed suprahyoid-region signal**, not an isolated genioglossus channel. Two sensing electrodes produce one differential channel. Do not duplicate that channel to satisfy a two-channel model input.

The choice prioritizes a reproducible public-data-compatible starting point. It is not a claim that one channel is sufficient for every tongue gesture. The release criterion is held-out separation of palate-press events, rest and swallowing despite the specified confounds; failure means this montage has not met the product requirement.

## Concrete montage

The following is the selected engineering template. The sagittal midpoint rule makes placement repeatable; it is our specification, not a claim that every cited study used this exact geometry.

| Item | Selected target |
|---|---|
| Target region | Submental/suprahyoid complex beneath the mandibular symphysis, anterior to the hyoid. Record the anatomical region, not an inferred individual muscle source. |
| Sensor pair | Disposable approximately 10 mm Ag/AgCl sensing contacts, 20 mm centre-to-centre. Select a skin-compatible clinical electrode product through the qualified study operator. |
| Landmarks and orientation | Trained operator identifies the inferior mandibular symphysis and anterior hyoid landmark. Pair centre is the sagittal skin-path midpoint between them; contact centres are 10 mm anterior and posterior to that centre. Pair runs anterior-posterior on the midline. Photograph/diagram the measured locations and electrode size under consent. |
| Fit rule | Both contacts must fit on the submental skin with secure contact. Do not move onto the larynx or silently shorten spacing. If anatomy prevents the template, record a placement failure and review a new montage version. |
| Reference/bias location | Midline upper sternum for the qualified frontend's reference/bias electrode. This is a location choice, not an instruction to connect a particular AFE pin. Aarav must document the reviewed reference/bias circuit and wiring. Do not connect a body electrode to earth or USB ground. |
| Signal channel | `submental_midline`; physical unit `uV`; preserve original ADC counts in a separate raw stream. One channel only in the v1 model input. |
| Body position | Seated, neutral head position for the main task blocks. Head/jaw movement occurs in separately annotated confound blocks. |

The UCL dataset documents a midline submental pair posterior to the mental protuberance, 20 mm spacing, 10 mm contacts, sternum references and 2 kHz acquisition. Its submental channel is the nearest verified public-data match. It does not establish identical hardware transfer or record our midpoint rule. [UCL acquisition description](https://kclpure.kcl.ac.uk/portal/en/datasets/semg-of-swallowing-coughing-and-speech/).

## Why this muscle group, and what it cannot establish

A 49-participant lingual-task study recorded combined submental activity during elevation, protrusion and depression. It monitored masseter activity as a potential jaw confound. This supports investigating the region for movement recognition, not declaring a pure tongue-muscle signal or transferring its maximum-effort task instructions to our demo. [Primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12275601/).

A tongue-interface study used a 22-electrode suprahyoid array and explicitly describes mixtures from adjacent muscles and non-tongue activity. Its multichannel result does not prove our one-channel classifier. Positioning or frequency filtering alone does not remove physiological cross-talk. [Primary study](https://link.springer.com/article/10.1186/s40648-016-0048-0).

Head position changed suprahyoid activity during oral-pressure tasks in a 30-person study. Neutral posture, head-movement confounds and reattachment testing therefore belong in our evaluation. [Primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6952685/).

In a tongue-press study, submental EMG and lingual-palatal pressures had low, nonsignificant correlations. Therefore neither EMG amplitude nor movement confidence is a validated pressure/quality score. Preserve the independent pressure-reference gate. [Primary study](https://pubmed.ncbi.nlm.nih.gov/19522896/).

## Acquisition and preprocessing target

These are engineering targets to qualify, not measured properties of the arriving board:

- Native EMG rate: **2,000 samples/s/channel**, no rectification or envelope-only acquisition. This matches UCL and a published suprahyoid tongue interface. Preserve actual gain, ADC rails, analogue response and digital filters. [UCL](https://kclpure.kcl.ac.uk/portal/en/datasets/semg-of-swallowing-coughing-and-speech/), [tongue interface](https://link.springer.com/article/10.1186/s40648-016-0048-0).
- Requested acquired passband: approximately **5-500 Hz**, with verified antialias attenuation before the 1 kHz Nyquist limit. The exact gain, poles and attenuation must come from the board design and bench measurements. A 2 kHz setting alone does not prove antialiasing.
- First cross-dataset model candidate: **20-400 Hz causal filtering**, with identical training/deployment implementation, declared warm-up and invalidity after gaps. This is an engineering harmonization choice, not a claim that preprocessing is already implemented or optimal. Never pretend filtering restores frequencies absent from a source recording.
- Current public activity baseline preserves the source acquisition bandpass (UCL: 5-500 Hz) and removes each window mean; it does not implement the candidate 20-400 Hz filter above. The frozen TinyMyo experiment has its own explicitly versioned window-local adapter, not the proposed continuous deployment filter.
- Apply a mains notch only when measured interference and validation justify it; record frequency/width and deploy the same operation. Do not copy a 50 Hz research setting into a 60 Hz environment without checking.
- First model context: **500 ms trailing windows, 100 ms hop**, selected to reuse the existing awake timing. Report total decision and repetition-completion latency, including filters, windows and debouncing. Window duration is not an accuracy claim.
- Calibration: known electrical bench input for count-to-uV conversion, clipping rails and timestamp accuracy; pre-task quiet-baseline recording for a declared session normalization. No held-out task statistics, pressure targets or future samples may enter calibration features.

## Alternatives rejected for this demo

| Alternative | Reason |
|---|---|
| Isolated genioglossus / intramuscular recording | Does not match a noninvasive under-chin prototype or the available public surface datasets. No selective measurement is established. |
| Bilateral two-channel submental montage immediately | More spatial information is plausible but unproven here; public UCL data supplies only one matching submental channel. Do not manufacture missing channels or assume an unchanged input signature. |
| Infrahyoid primary channel | KORDS includes it, but it changes the under-chin acquisition target. Its addition is a later version requiring local paired evidence. |
| 22-electrode array | Published precedent exists, but it adds hardware/placement complexity outside the first confirmed receiver contract. |
| EMG amplitude as press quality | Contradicted by the lack of demonstrated pressure correspondence; requires independently validated reference labels. |

## Qualification and revision gate

Before participant connection, require a qualified hardware/study review of the battery-powered isolated acquisition system, reference/bias circuit, electrode products and consent/collection process. The current BLE receiver explicitly requires disconnected body electrodes. Do not bypass that guard to run this protocol. USB remains bench-only with body electrodes disconnected.

Bench acceptance must establish signed counts, scale, rails, filters, common-mode/reference behavior, device clock/sample continuity, gap recovery and sustained BLE throughput. Actual UUIDs/channel map and firmware confirmation remain pending. Record measured results, not a checkbox asserting safety.

After qualified collection, compare event errors on held-out press/rest/swallow and jaw/head/speech confound blocks. Freeze decision thresholds using validation data. If the selected channel cannot discriminate the required movements with acceptable abstention/count error, report failure. A later extra-channel design requires a new montage ID, paired local recordings and new held-out evaluation; it is not an invisible fallback within the original test.

No isolated-muscle, force, clinical apnea or treatment-improvement claim is supported by this decision.
