# Swallow event experiment, December 2, 2026

**Event detection improved, but remains unreliable. Tongue-press accuracy is still unmeasured.** This experiment changes the swallow decision rule; it does not establish clinical, pressure-quality, apnea or phone performance. The earlier five-class macro F1 of 0.448 remains a separate window-classification result.

## Actual results

Source: [UCL swallowing, coughing and speech EMG](https://rdr.ucl.ac.uk/articles/dataset/sEMG_of_Swallowing_Coughing_and_Speech/24297766). The original seven training, two validation and two test participants remain separate. Previously inspected test participants make these results **exploratory**, not a fresh confirmation. Both decisions use exactly the same eligible continuous timeline, 4,571.615 seconds and 122 reference events; event matching requires IoU at least 0.3.

| Test event metric | Previous argmax + confidence 0.5 | Validation-selected swallow rule |
|---|---:|---:|
| Correct detections | 12 | 50 |
| False detections | 87 | 319 |
| Missed events | 110 | 72 |
| Precision | 12.12% | 13.55% |
| Recall | 9.84% | 40.98% |
| Pooled event F1 | 10.86% | 20.37% |
| Mean participant event F1 | 10.98% | 22.40% |
| False detections per scored minute | 1.14 | 4.19 |

The selected rule is `P(source swallow_reflex) >= 0.15`, without requiring reflex to have the largest class probability. Acquisition-quality failures still invalidate predictions. The score is uncalibrated. Better recall comes with substantially more false alarms. Do not enable coaching or interpret detected intervals as correct exercise reps.

## What was trained and rejected

[Development-only error analysis](swallow-error-analysis.md) identified a mismatch between homogeneous 500 ms training labels and subsequent 100 ms decisions. A new head used the same 50 features and HGB architecture, but trained on the majority source class in the next 100 ms. Training required 80% target purity and retained mixed-label context windows. Features never read future EMG. The new head fitted 128,001 training windows; safe JSON probabilities matched the fitted estimator exactly across those windows.

Two candidates and 19 thresholds were frozen before execution. Selection maximized mean participant validation event F1, with fixed ties favoring fewer false positives per minute, then higher threshold, then original candidate order. Validation selected the **original HGB**, not the new head:

| Best validation result | Threshold | Mean participant event F1 |
|---|---:|---:|
| Original HGB, reflex-specific rule | 0.15 | 0.1596 |
| Refitted forward-bin HGB | 0.50 | 0.1469 |
| Previous argmax rule, reference only | 0.50 | 0.1290 |

The runner persisted winner, threshold, model digest and all validation-report digests before loading test recordings. No threshold or feature search followed test results. Original window-classification weights and benchmark reports were preserved. The new head is retained locally as a rejected experiment, not promoted as an improvement.

## Reproduce and score

Install the pinned environment from the [README](../README.md). Import the original UCL release and use its established participant splits. Freeze the protocol before training:

```python
import json
from pathlib import Path
from arc.dataset import write_json
from scripts.improve_activity import inventory
from scripts.improve_swallow_events import expected_protocol
baseline = json.loads(Path('runs/activity-improvement-v1/deployment/model.json').read_text())
splits = json.loads(Path('runs/ucl-public-activity/splits.json').read_text())
_, digest = inventory('local-data/ucl-swallowing/imported/manifest.json', splits)
write_json('runs/swallow-event-improvement-v1/protocol.json', expected_protocol(baseline, digest, splits))
```

Choose a fresh output directory when rerunning:

```sh
python scripts/improve_swallow_events.py \
  --manifest local-data/ucl-swallowing/imported/manifest.json \
  --splits runs/ucl-public-activity/splits.json \
  --protocol runs/swallow-event-improvement-v1/protocol.json \
  --baseline-model runs/activity-improvement-v1/deployment/model.json \
  --output runs/swallow-event-improvement-v1/results
python -m arc evaluate-swallows local-data/ucl-swallowing/imported/manifest.json \
  --model runs/swallow-event-improvement-v1/results/winner-model.json \
  --output runs/swallow-evaluation.json
python -m arc predict-swallows PATH_TO_COMPATIBLE_SESSION \
  --model runs/swallow-event-improvement-v1/results/winner-model.json \
  --output runs/swallow-predictions.json
```

`predict-swallows` requires EMG only, not reference annotations. It uses the frozen reflex threshold rather than the old argmax confidence gate, returns contiguous candidate intervals, clips outputs to recording end and splits at invalid data. A 500 ms context precedes each causal 100 ms decision; no backdating or future EMG. Source montage/rate/units must match. This is saved-session inference, not a verified phone or live-device implementation. `evaluate-swallows` separately requires original annotations and frozen dataset identity.

Local raw recordings, fitted weights, individual predictions and participant diagnostics are not redistributed. Public evidence contains aggregate results, protocol/code digests and reproducible source only.

## Better data search

[New tongue-data audit](additional-tongue-data.md) verified two licensed speech-EMG releases with 20 and 10 participants. Their word labels do not provide palate-press, confirmed-rest or swallow references. Channel, preprocessing and cohort differences prevent simply appending them to this benchmark. [Additional swallow-data audit](additional-swallow-data.md) found restricted, request-only, summary-only and wrong-modality leads; no new release passed the full waveform/annotation/montage/permission checks in this search.

No new cohort was pooled into training. For a substantial, defensible press improvement, the missing input remains independently labelled under-chin press recordings with a pressure reference and calibrated hardware. Public speech data may support a separate representation/confound experiment, but cannot manufacture that ground truth.
