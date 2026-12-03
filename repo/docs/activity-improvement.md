# Extended EMG classifier: exploratory improvement

The 2026-12-02 experiment improved public activity classification. It did **not** produce a reliable tongue-press model or swallowing detector. Public labels still contain no palate presses or confirmed rest. This uses the same UCL test participants inspected previously, so the follow-up is exploratory, not a fresh confirmatory test. [Original data and evaluation](public-data-results.md).

## Frozen comparison

All candidates used the same 7/2/2 participant groups and eligible windows: 109,323 train, 27,254 validation, 40,068 test. Only validation selected the model and confidence threshold. The winner and hashes of all four validation reports were written before new test features were loaded. Complete source recordings remain local.

| Candidate | Validation macro F1 | Validation coverage |
|---|---:|---:|
| Original four-feature RF | 0.3283 | 60.77% |
| 50-feature RF | 0.4282 | 86.89% |
| 50-feature ExtraTrees | 0.4351 | 87.87% |
| 50-feature histogram gradient boosting | **0.4415** | **90.10%** |

Macro F1 counts confidence abstentions as missed labels. The original engineering policy remains: maximize validation coverage while accepted-window accuracy is at least 0.80; otherwise abstain on everything. This policy is not a clinical reliability threshold. Ties use coverage, then the frozen candidate order. Two validation participants and rare classes limit selection stability.

The selected model uses 150 boosting iterations, at most 15 leaves per class tree, L2 regularization 1, seed 42, no early stopping and training-only balanced class weights. The 50 inputs include the original four amplitude/time descriptors plus window-normalized shape, autocorrelation, spectral distribution and ten 50 ms envelope bins. Every feature uses only its current 500 ms window. No session-wide normalization, labels, chest channels or audio enter the predictors.

## Actual exploratory test results

| Measure | Original RF | Selected booster |
|---|---:|---:|
| Macro F1, abstentions counted missed | 0.2763 | **0.4480** |
| Accepted eligible-window coverage | 77.88% | 95.27% |
| Swallow-reflex recall | 21.19% | 23.98% |
| Cough recall | 9.62% | **1.92%** |
| Speech recall | 0.16% | 34.36% |

The booster's ungated macro F1 is 0.4667 and overall argmax accuracy is 83.68%. The latter is dominated by source-null windows and must not be described as reliable movement recognition. Source-null is unspecified source activity, not independently verified rest. Candidate eligibility and exclusions remain unchanged.

Whole-record causal swallow-event audit is still poor: **12 true positives, 87 false positives, 110 missed events**, among 122 eligible reference events. Precision is 12.12%; recall 9.84%. The original model produced 13 true positives, 215 false positives and 109 misses. Reduced false alarms came with one additional missed event. Both fail reliable event counting. IoU remains 0.3; there is no post-test duration tuning or gap merging. Unknown annotations and recording boundaries remain censored under the original rules.

## Working deployment artifact

The winner is exported as numeric JSON, without pickle or executable model content. The compiled runtime preserves float64 split semantics, baseline logits, class order and stable softmax. It rejects malformed graphs, unsupported categorical models, changed feature provenance and nonfinite inputs. Existing RF and TinyMyo paths retain their own contracts.

A deterministic refit reproduced every saved validation/test report field within 1e-12 tolerance. JSON probabilities matched the refitted scikit-learn estimator with **zero maximum absolute error across all 67,322 validation/test windows**. Original-run probability arrays were not saved; this is not a claim that those unavailable arrays were compared.

The saved-session CLI, recording view and repetition-counter interface were exercised with the exported model. Offline decision bins stop at the end of recorded data; a complete feature window at the exact recording end does not create an unobserved future decision. Public classes still yield no palate-press repetitions under the press/rest rules.

Mac CPU timing, 100 warm repetitions: **10.60 ms median / 10.99 ms p95** for features plus compiled model. Add the 500 ms acquisition context. BLE, persistence, UI and phone/board execution are excluded. No mobile benchmark or live coaching is claimed.

## Reproduce locally

Install the pinned environment and import the official archive as described in [public ingestion](public-emg-ingestion.md). These commands use fresh output directories and the imported manifest at `local-data/ucl-swallowing/imported/manifest.json`:

```sh
uv run --frozen arc split local-data/ucl-swallowing/imported/manifest.json --seed 42 --output runs/reproduce-splits.json
uv run --frozen arc train-activity local-data/ucl-swallowing/imported/manifest.json --splits runs/reproduce-splits.json --output runs/reproduce-baseline
```

Freeze the comparison before running candidates:

```sh
uv run --frozen python - <<'PY'
import json
from pathlib import Path
from arc.activity_features import NAMES, PROVENANCE
from arc.dataset import fingerprint, write_json
from scripts.improve_activity import CANDIDATES, PARAMETERS, METRIC, POLICY, feature_source_digest
baseline = json.loads(Path('runs/reproduce-baseline/model.json').read_text())
output = Path('runs/reproduce-protocol.json')
if output.exists(): raise FileExistsError(output)
write_json(output, dict(schema_version=1, seed=42, splits=baseline['splits'],
    candidates=CANDIDATES, candidate_parameters=PARAMETERS,
    selection_metric=METRIC, threshold_policy=POLICY,
    test_status='exploratory_reused_test', dataset_digest=baseline['dataset_digest'],
    splits_digest=fingerprint(baseline['splits']), feature_names=NAMES,
    feature_provenance=PROVENANCE, feature_source_sha256=feature_source_digest(),
    tie_break='coverage then fixed candidate order'))
PY
uv run --frozen python scripts/improve_activity.py --manifest local-data/ucl-swallowing/imported/manifest.json --splits runs/reproduce-splits.json --protocol runs/reproduce-protocol.json --baseline-model runs/reproduce-baseline/model.json --output runs/reproduce-candidates
uv run --frozen python scripts/export_activity_winner.py --run runs/reproduce-candidates --baseline-model runs/reproduce-baseline/model.json --output runs/reproduce-deployment
uv run --frozen arc evaluate-activity local-data/ucl-swallowing/imported/manifest.json --model runs/reproduce-deployment/model.json --output runs/reproduce-test.json
```

The exporter requires HGB to be the recorded winner and refuses changed protocols, reports or cached window identities. It does not choose another candidate or tune parameters. Keep caches, participant-level reports and model provenance local. Public release reports omit individual identifiers.

To score a compatible saved session, use `arc predict-activity SESSION --model runs/reproduce-deployment/model.json --output runs/predictions.json`, or `arc view SESSION --model runs/reproduce-deployment/model.json`. Hardware input must satisfy the model signature; this public-source model is not qualified for newly arriving electrodes.

The next product evidence remains independently labelled local press/rest/swallow/confound recordings, qualified hardware and calibrated pressure-reference validation. Model confidence is not press quality. The [collection protocol](local-collection-protocol.md) remains gated.
