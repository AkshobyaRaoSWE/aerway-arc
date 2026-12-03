# Arc implementation review bundle

## Swallow event update, December 2

[Verified experiment and reproduction](repo/docs/swallow-event-improvement.md): event F1 **10.9% → 20.4%**, recall **9.8% → 41.0%**, but false detections **1.14 → 4.19/min**. Still unreliable; reused test remains exploratory. New-head retraining lost to the original model with a validation-selected swallow threshold. [Aggregate evidence](research/2026-12-02/swallow-events/).

[New public-data search](repo/docs/additional-tongue-data.md) found licensed speech EMG, not the missing tongue-press labels. Saved-session `predict-swallows` works without reference annotations. No hardware/phone/clinical validation.

The `evidence/` recordings and models are SYNTHETIC SOFTWARE EVIDENCE. The `research/2026-11-29/` reports contain actual public-data held-out evaluations. Raw participant recordings, pretrained weights and adapted heads are excluded. No clinical accuracy or completed hardware validation is claimed.

## December 2 model improvement

[Extended-model results and reproduction](repo/docs/activity-improvement.md): exploratory test macro F1 **0.448**, up from 0.276. Safe JSON runtime, CLI evaluation and recording-view scoring verified. **349 unique software tests passed.**

Continuous swallow detection remains poor: 12 true detections, 87 false alarms, 110 misses. No palate-press or phone validation. [Aggregate evidence](research/2026-12-02/).

## Original public EMG results

[Results and next gates](repo/docs/public-data-results.md) · [Selected sensing montage](repo/docs/montage-decision.md) · [Machine-readable reports](research/2026-11-29/)

UCL held-out macro F1: handcrafted RF **0.276**, frozen TinyMyo + RF **0.200**. KCL separate five-class clip baseline: **0.341**. Neither establishes reliable tongue-press recognition. No local boards or under-chin recordings are available.

![Held-out confusion matrices](research/2026-11-29/confusion.png)

## Hardware-arrival update

- [Install and run recording view](repo/README.md#hardware-bench-workflow).
- [BLE packet contract and acceptance checks](repo/docs/packet-contract.md). Firmware agreement and hardware tests remain pending.
- [PSG-Audio access and ingestion findings](repo/docs/psg-audio.md). Real audio/events inspected locally; alignment remains unvalidated, so no real-data baseline performance is claimed.

A frozen pretrained comparison was evaluated; live coaching remains disabled. Real awake training stays gated on approved reference protocol and calibrated hardware. Human recordings are excluded from this repository.

## Inspect

- `repo/`: complete standalone source snapshot, tests and updated architecture.
- `evidence/sample-session/session.json`: one complete held-out sample with EMG, microphone and separate pressure reference.
- `evidence/sample-session.png`: recorded channels, actual session seconds, units and hatched invalid ranges.
- `evidence/replay/`: exact sample CSV files and channel/time/validity audit.
- `evidence/baselines/awake/` and `night_audio/`: fitted JSON models, frozen splits, validation report, held-out report and sample predictions.
- `evidence/dataset/`: all ten synthetic participants, making both baseline runs reproducible.
- `evidence/crash/`: interrupted source, recovered session, replay, plot and real SIGKILL process proof.
- `checks/`: executed tests and machine-readable JUnit results.
- `repo/docs/reference-selection.html`: selected real instrument and unresolved synchronization/clinical-criteria gates.

## Verify after extracting

Recorder/crash evidence was tested on the POSIX platform listed in environment.json. Windows recorder behavior is not qualified.

From this directory, with the tested Python version and listed dependencies:

```sh
uv sync --directory repo --frozen --extra test --extra plot --extra bench
repo/.venv/bin/python repo/scripts/verify_handoff.py .
# Activate repo/.venv before running the remaining python commands.
python3 -m arc validate-session evidence/sample-session
python3 -m arc check-reference evidence/sample-session
python3 -m arc replay-session evidence/sample-session --output replay-again
python3 -m arc plot-session evidence/sample-session --output plot-again.png
python3 -m arc predict evidence/sample-session --model evidence/baselines/awake/model.json --output predict-again.json
python3 -m arc evaluate evidence/dataset/manifest.json --model evidence/baselines/awake/model.json --output test-again.json
```

Reproduce fitting using frozen participant IDs:

```sh
python3 -m arc train evidence/dataset/manifest.json --splits evidence/splits.json --task awake --allow-synthetic --output awake-again
python3 -m arc train evidence/dataset/manifest.json --splits evidence/splits.json --task night_audio --allow-synthetic --output night-again
```

The verifier checks archive-file hashes, exact CSV values/timestamps/validity, pressure-reference conversion, model replay, fresh baseline refitting, held-out report reproduction and recovered crash samples. Numeric model/report comparisons permit 1e-10 relative / 1e-12 absolute floating-point tolerance; structural fields stay exact. Assertions must remain enabled. Processing durations are measured again and intentionally are not compared bit-for-bit.

Crash guarantee: append acknowledges only after data and checkpoint sync. A failed in-flight append can leave orphan files; recovery ignores them. Earlier committed chunks remain readable. Recovered sessions remain incomplete and cannot enter model training/evaluation. Actual power failure, filesystem durability and BLE behavior still require hardware tests.

Actual awake reference selected: JMS TPM-02 plus manufacturer recording software. Real thresholds, placement and approval have not been fabricated. The synthetic 5 kPa / 0.1 s values only exercise code; they are not recommendations for people.
