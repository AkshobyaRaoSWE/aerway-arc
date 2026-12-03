# Swallow-event error analysis, development data only

This audit used the frozen training and validation groups from `runs/activity-improvement-v1/protocol.json`. No test recording arrays were read. Source labels remain public `swallow_reflex` annotations, not independent pressure truth or palate-press labels. See [source limitations](public-emg-ingestion.md) and [existing experiment](activity-improvement.md).

## What the development data show

Complete events exclude source-edge and unknown-annotation boundaries using [`_source_runs`](../arc/activity_events.py). Durations below come from original sample labels at 2 kHz, before EMG quality exclusions.

| Measurement | Training | Validation |
|---|---:|---:|
| Recordings inspected | 790 | 228 |
| Wholly unlabelled recordings | 31 | 10 |
| Complete reflex events | 490 | 125 |
| Censored source events | 1 | 0 |
| Duration median | 1.1305 s | 0.9780 s |
| Duration 10th / 90th percentile | 0.66475 / 1.92995 s | 0.6798 / 1.3831 s |
| Events shorter than 500 ms | 4 | 1 |
| Events with no homogeneous 500 ms training window on the 100 ms grid | 8 | 2 |
| Mixed-label windows discarded by existing training | 22,410 | 6,085 |
| Reflex share of known samples | 4.4369% | 3.7349% |

Most reflex events are longer than 500 ms. Their complete disappearance from training cannot explain the failure. Transition supervision and timing remain problems.

[`window_batches`](../arc/activity.py) labels a feature window only when all 1,000 source samples share one class. It then holds that prediction over the next 100 ms. For an event beginning at sample `a`, the first wholly reflex-labelled window becomes available at `ceil((a + 1000) / 200) * 200`. Across events having such a window, this is 0.5000–0.5995 s after onset in training and 0.5025–0.5990 s in validation; medians are 0.5510 and 0.5470 s.

A label-only diagnostic projecting just those homogeneous reflex windows forward reaches event IoU at least 0.3 for 381/490 training and 89/125 validation events. This is a timing diagnostic, **not** an upper bound on a learned model: inference can predict reflex during mixed windows even though training excludes them. The diagnostic uses source labels, not EMG, and is not a model accuracy result.

## Current model on continuous validation recordings

The exported HGB was replayed using its original 50 features, frozen weights, 500 ms context and 100 ms forward decisions. Source validity, output clipping, event censoring and IoU 0.3 stayed unchanged. These results cover 3,322.593 scored seconds and 125 eligible reference events.

| Decision rule | TP | FP | FN | Precision | Recall | Median signed onset error among matches |
|---|---:|---:|---:|---:|---:|---:|
| Existing argmax reflex plus confidence at least 0.5 | 37 | 429 | 88 | 7.94% | 29.60% | +0.4905 s |
| Argmax reflex, confidence gate removed | 38 | 566 | 87 | 6.29% | 30.40% | +0.46125 s |

Removing the confidence gate mostly adds false alarms. It is not the main cause of missed events. The roughly half-second matched onset delay supports a timing mismatch. Discarded transition windows and poor reflex/confound separation are additional plausible causes; this analysis does not establish their separate causal contributions. The global accepted-window accuracy objective is poorly matched to rare-event detection, but changing its threshold alone does not repair the detector.

## Frozen experiment design

Execution completed; see [results and rejected candidate](swallow-event-improvement.md). The following design was fixed before fitting. Change the supervised target and selection objective before increasing model size. Preserve existing five-class ontology, 50 window-local features, HGB parameters, participant groups and hardware/reference gates.

1. **Two fixed candidates:** A, the unchanged deployed HGB with a reflex-specific decision threshold; B, the same HGB architecture refitted on the target below. Both score `P(source swallow_reflex)` directly rather than requiring reflex to beat every other class. Neither calls source-null rest.
2. **Target:** for feature context `[t-0.5, t)`, predict the source class occupying at least 80% of `[t, t+0.1)`. Reject lower-purity targets. At this purity threshold a tie cannot qualify. This is an explicit forecast of the next held decision interval. Future annotations are training targets only; features never read samples at or after `t`.
3. **Eligibility:** require a complete valid 500 ms EMG context under existing acquisition-quality rules and a fully known, complete 100 ms target interval with at least 80% class purity. Retain mixed-label context windows. Context annotations need not be homogeneous or known because they are not predictors. Reject nonfinite features; do not drop difficult rows by candidate. Exclude the incomplete final target bin from fitting. Log training target counts, exclusions and window identities; validation uses the complete eligible continuous timeline.
4. **Context stays 500 ms:** existing features already include ten 50 ms energy bins and within-window timing. Reusing them isolates the target/eligibility change from a new architecture or larger context. Training labels remain five classes; balanced weights use training labels only.
5. **Selection:** evaluate both candidates continuously on the same validation timeline, including transition regions. Choose threshold from the fixed grid `0.05, 0.10, ..., 0.95`. Primary objective is mean per-participant event F1 at IoU 0.3, with `F1 = 2TP / (2TP + FP + FN)` and zero for a zero denominator. Ties: lower false positives per scored minute, then higher threshold, then candidate A. Keep minimum duration zero and gap merge zero. Do not add smoothing, refractory rules or post-hoc timing shifts.
6. **Report:** pooled and per-participant TP/FP/FN, precision/recall/F1, false positives per scored minute, absolute count error, signed onset/offset error, and scored/censored duration. Timing uses the existing forward decision intervals and explicit availability at `t`; no backdating or future feature access. Do not evaluate this new target with the old homogeneous-window benchmark; the CLI rejects that incompatible comparison.
7. **Freeze before execution:** candidate definitions, target tie rule, grid, objective/ties, source/code hashes, dataset/split digests and unchanged HGB parameters. Persist winner, threshold and validation-report hashes before any new test inference. The previously seen test set remains exploratory. Do not search further rules against its results.

Validation has only two participants. Better validation event F1 would justify a measured follow-up, not a reliability claim. If neither candidate improves event performance, report failure and investigate source-label alignment and local independently labelled recordings before expanding architecture.

Implementation boundaries: the separate event-target collector and experiment runner reuse guarded JSON HGB export and current event matching. Do not alter existing benchmark labels or overwrite its reports. Regression checks must prove feature cutoff at `t`, target-only label access, inclusion of mixed contexts, exclusion of unknown targets, participant separation, common validation timeline, deterministic tie rules and no test inference before selection. No live coaching or palate-press quality scoring is enabled by this experiment.
