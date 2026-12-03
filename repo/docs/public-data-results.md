# Public EMG evaluation and delivery status

Latest [swallow-event comparison](swallow-event-improvement.md): event F1 0.109 → 0.204 and recall 9.8% → 41.0%, with false alarms rising 1.14 → 4.19/min. Exploratory reused test; still unreliable. [Additional public-data search](additional-tongue-data.md) did not resolve missing tongue-press labels.

Follow-up: [December 2 extended-model experiment](activity-improvement.md) improved exploratory test macro F1 to 0.448. The results below preserve the original comparison; neither establishes reliable exercise recognition.

Actual public recordings were ingested and evaluated. Neither model is ready for reliable exercise recognition. No boards or local under-chin recordings are available, as confirmed by the project owner. No control-subject demo, phone execution or clinical validation is claimed.

## Selected sensing target

Use SUB-MIDLINE-1 v1: one bipolar differential channel over the mixed submental/suprahyoid region, two sensing electrodes 20 mm apart along the sagittal midline. The anatomical midpoint is an engineering choice requiring placement validation. Surface recordings do not isolate genioglossus or recover tongue force. See [evidence and complete montage](montage-decision.md) and [independent reference protocol](local-collection-protocol.md).

## Actual results

| Experiment | Participants train/validation/test | Test unit | Test macro F1 |
|---|---|---|---:|
| UCL handcrafted RF | 7/2/2 | 40,068 eligible windows | 0.2763 |
| UCL frozen TinyMyo + RF | Same 7/2/2 | Same 40,068 windows | 0.1997 |
| KCL upper-sEMG RF | 24/7/7 | 790 event-centred clips | 0.3409 |

UCL macro F1 counts confidence abstentions as misses. Coverage was 77.88% for RF and 52.07% for transfer, conditional on valid homogeneous labelled windows. Source-null accounts for 29,855 of 40,068 test windows and is not verified rest. Accepted-window accuracy therefore conceals poor minority-class detection. Baseline swallow-reflex recall was 21.19%; transfer recall was 12.83%.

The UCL baseline won validation macro F1 (0.3283 versus 0.1977) and coverage before transfer test results were read. Keep it as the research comparator. The frozen transfer experiment does not justify a larger network or prove every pretrained adaptation will fail.

Continuous baseline swallow-event scoring was worse than window classification: 13 true positives, 215 false positives and 109 missed events, with IoU threshold 0.3 and causal decision timing. These are source swallow events, not exercise reps. Low confidence remains a miss; unknown-label and boundary intervals are censored explicitly.

KCL uses a different five-class task: fluid, solid and saliva swallowing, cough and throat clearing. Test accuracy was 35.70%. Mean participant macro F1 was 0.3048, with participant-bootstrap 95% interval [0.1739, 0.4615]. These event-centred clips contain no continuous rest or event-boundary labels. Physical signal units are unspecified; the importer preserves that uncertainty. Do not compare its F1 directly with UCL's different ontology.

Sources and import details: [UCL CC0 dataset](https://rdr.ucl.ac.uk/articles/dataset/sEMG_of_Swallowing_Coughing_and_Speech/24297766), [UCL ingestion](public-emg-ingestion.md), [KCL benchmark and source](kords-clip-benchmark.md), [TinyMyo source, license and exact adapter](transfer-assessment.md). Machine-readable aggregate reports accompany the public release under `research/2026-11-29/`.

## What runs now

- Durable chunk recording, checksummed sessions, gaps, replay and crash recovery.
- Bench BLE receiver with explicit firmware contract and disconnected-body requirement.
- Recording viewer and offline public-activity scoring with class probabilities and abstention.
- Exact public-data ingestion, participant-separated evaluation and frozen pretrained comparison.
- Causal repetition state machine tested with explicit decisions. It is not validated on tongue presses because these public datasets lack press and confirmed-rest labels.

A 500 ms trailing EMG window feeds a decision every 100 ms. Public UCL input is one 2 kHz channel in microvolts; acquisition signatures prevent silently applying that model to incompatible hardware. A compiled RF head measured 7.61 ms median / 7.83 ms p95 per window on this Mac. Frozen TinyMyo plus RF measured 9.88 / 10.64 ms. Both exclude acquisition latency, BLE, UI and phone execution. Phone or small-board deployment remains unmeasured.

## Next acceptance gates

1. Confirm packet/channel contract with hardware owners, actual UUIDs, scaling, clock and gap behavior. No agreement has been fabricated.
2. With body electrodes disconnected, bench-test acquisition through save, plot, replay and offline scoring. Prove actual device loss/reconnect behavior.
3. Qualify body-connected acquisition, calibrated pressure reference and independent labels before local training. JMS TPM-02 is the selected reference candidate; procurement, calibration, synchronization and approved criteria remain pending.
4. Collect verified press/rest/swallow/confound labels with repeated placements. Separate participants for generalization; a single-subject demonstration only establishes that subject/session scope.
5. Evaluate per-class recall, false reps, missed reps, timing and abstention on untouched recordings. Validate pressure-defined correctness before enabling good-press feedback.
6. Benchmark the chosen deployment runtime on the actual phone or board. Live coaching and apnea/improvement claims remain disabled.

PSG-Audio is a separate night task. Its inspected recording does not yet have verified alignment sufficient for held-out evaluation; see [night ingestion evidence](psg-audio.md). Inference Check is excluded.
