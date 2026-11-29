# Local movement collection: proposed research protocol v1

Status: review-ready plan, not approved participant collection. Dependencies: qualified body-connected hardware, consenting eligible adult, trained study operator, independently observable labels and synchronization. No human recording has been performed by this document.

Use [SUB-MIDLINE-1 v1](montage-decision.md). The current bench BLE capture requires disconnected body electrodes; a separate reviewed participant-acquisition path is necessary. Do not change that assertion to make a demo appear complete. USB tether remains forbidden during body-connected prototype recording.

## Questions and scope

Primary question: can the selected one-channel montage discriminate independently labelled palate presses, quiet rest and swallowing in later recordings from one control participant? Secondary question: does it avoid counting jaw/head/speech confounds as presses?

This is movement recognition, not tongue force measurement, correct-therapy assessment or an apnea study. Submental activity is mixed and pressure is not recoverable from amplitude by assumption. [Tongue-interface evidence](https://link.springer.com/article/10.1186/s40648-016-0048-0), [pressure relationship study](https://pubmed.ncbi.nlm.nih.gov/19522896/).

## Required records

Keep all participant materials under gitignored `local-data/`; use pseudonymous IDs. Retain consent/access restrictions separately from public code. Record:

- Participant, session, recording-block and placement IDs; collection operator and protocol version.
- Electrode product, measured landmarks, spacing, polarity/channel map and consented placement diagram/photo.
- Device/firmware version, agreed packet contract, ADC scale/rails, filters, sample rate and clock evidence.
- Reference instrument ID, calibration record and raw reference files, when used.
- Cue log, independent annotation files, annotator identities, uncertainty intervals and adjudication history.
- Before-task normalization record and its availability timestamp.
- Planned train/validation/test assignment, fixed before fitting or inspecting test predictions.

## Independent labels

| Label | Required evidence | Insufficient evidence |
|---|---|---|
| `palate_press` | Synchronized, calibrated tongue-palate pressure/contact trace showing contact during the intended press, with onset/offset rules approved before fitting; task context confirms a voluntary press rather than swallow. Preserve the raw reference. | Cue time, participant instruction or an EMG amplitude threshold alone. |
| `rest` | Explicit quiet-rest block confirmed by independent observation/reference; exclude spontaneous swallows, speech, movement and uncertain boundaries. | Every public `null` row or every period below an EMG threshold. |
| `swallow` | Independently reviewed visible laryngeal movement plus synchronized auxiliary sound/reference where available; mark uncertain onset/offset ranges and exclude them from fitting. This is an external event annotation, not VFSS-level physiological timing. | An EMG burst, intended swallow cue or model prediction alone. |
| `speech`, `jaw_movement`, `head_movement`, `other_tongue_movement` | Observer/video event marks and a separately logged task, without looking at model predictions. Store subtypes; merge to a model class only under a written ontology. | Treating all non-press activity as one clean negative without provenance. |
| Acquisition invalidity | Clipping, lead-off/contact flags, dropped samples, documented sensor disturbance and supporting raw evidence. Separate from movement labels. | Calling a quiet EMG trace disconnected or calling every confound noise. |

The pressure-reference candidate remains JMS TPM-02 plus manufacturer recording software. Its manual shows recorded pressure/time output; no actual cadence, cross-device synchronization or calibration is verified. Use the existing reference checks only after the approved protocol exists. [Manufacturer documentation](https://orarize.com/english/zetsuatsu/download/instruction_for_use.pdf).

Without validated contact/pressure event evidence, retain a cue as `attempted_press` metadata only and exclude it from verified palate-press training/evaluation. Do not label attempted events as correct exercises. Force threshold, hold duration and interruption criteria for `good_press` remain unset until the approved pressure-reference protocol supplies them.

## Collection schedule to review and freeze

This is a sampling design for software evaluation, not an exercise prescription. The qualified study operator must approve tolerability, durations, pauses and eligibility before collection. Do not use maximal efforts or copy clinical swallowing manoeuvres into the demo.

1. Before tasks, capture a proposed 60-second quiet baseline with reference/observer annotation. Exclude spontaneous activity. Compute normalization only from this pre-task record; log the exact method and do not use later test data.
2. Plan three separately saved sessions/blocks for the control participant: development, validation and untouched test. The test should occur after full electrode removal/reapplication, preferably on a later occasion. Assign IDs before fitting; all overlapping windows inherit their recording partition.
3. Proposed sampling target per partition: 15 independently verified press/release events; 15 separately annotated quiet-rest intervals; 10 comfortable saliva-swallow events if approved and tolerated; and 5 events per approved speech, jaw-motion, head-motion and other-tongue-motion confound. These counts are engineering targets, not statistical sufficiency or clinical dose. Record shortfalls; do not relabel events to fill quotas.
4. Randomize target/confound order within safe blocks using a stored seed. Do not make press timing a fixed metronome that the classifier can exploit. Include natural inter-event rest, sustained presses and incomplete/ambiguous events only within approved durations.
5. Use no food or liquid challenge in the first protocol. Stop on participant request, discomfort, fatigue or unsafe hardware/skin behavior. Do not continue to meet a numerical event target.
6. Evaluate artifacts using disconnected bench fixtures first. Do not deliberately loosen body-connected electrodes or introduce electrical interference to a person. Any later participant-motion artifact protocol requires its own qualified review.
7. Save every block, including failed/aborted blocks. Record the reason and preserve incomplete status; do not silently discard hard examples after viewing predictions.

Palate pressure during a bulb-assisted task may change the movement relative to an uninstrumented app session. Keep instrumented and uninstrumented conditions distinct. Success with a bulb does not establish uninstrumented press recognition.

## Synchronization and annotation

Use a reviewed synchronization method that measures offset and drift independently across EMG and reference recordings. Do not improvise a conductive connection between systems. Preserve source clock domains and anchors. Packet arrival times and software button clicks alone do not establish event alignment.

The existing reference-training gate allows at most 50 ms error for 100 ms output bins. Measure whether the complete reference path meets it; a nominal 20 Hz pressure stream does not prove that bound. If it cannot, keep real reference-dependent training blocked and revise the task/timing specification transparently rather than inventing an error value.

Have two annotators review the final test events without EMG-based class suggestions or model predictions. Retain both annotations, disagreement and adjudication. Use actual observed boundaries and conservative uncertainty/exclusion intervals. Do not move boundaries to make predictions correct. Review cue-to-action failures explicitly.

## Model and repetition evaluation

Fit preprocessing and classifier on development data only; select class thresholds, rejection logic, smoothing and rep-duration rules on validation only. Freeze model/hash/config before opening test predictions. Do not reset counters at known trial boundaries during the continuous test.

Report supported class counts, per-class precision/recall/confusion, event precision/recall, count error, missed/extra reps, timing error, invalid/abstained duration and latency. Show per-block results and every error category. A sustained press must count once; a gap or uncertain transition must not manufacture an extra completed repetition. Never score an unlabelled public swallow class as a press.

A one-subject model may demonstrate session generalization only for that person. Generalization across participants requires disjoint people in train, validation and test. If additional control participants are recruited later, preserve all visits of each person in one partition.

Before test collection, the team must record measurable movement/rep acceptance thresholds and failure limits appropriate to the demo. They are engineering targets, not clinical reliability thresholds; no numerical target is fabricated here as established science. Report results even if those targets fail.

## Exit evidence and outstanding gates

Required artifacts: qualified acquisition signoff, confirmed device contract, approved collection/reference protocol where applicable, anonymized local saved session, source annotations/reference trace, frozen split/model hashes, exact replay, timing proof, count/classification report and runtime benchmark.

Currently unresolved: physical hardware qualification, actual firmware agreement, calibrated pressure hardware, approved contact/quality rules, synchronization measurements and real participant recordings. Until resolved, software can demonstrate public-data activity recognition and bench replay only. Live coaching and `good_press` feedback remain disabled.
