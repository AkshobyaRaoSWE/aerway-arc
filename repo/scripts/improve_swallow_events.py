"""Frozen validation-only swallow-event comparison; reused test stays exploratory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc import activity, swallow_events
from arc.activity_features import NAMES, PROVENANCE
from arc.boosting import export_model
from arc.dataset import fingerprint, write_json
from arc.session import Session
from scripts.improve_activity import inventory, PARAMETERS as ACTIVITY_PARAMETERS

CANDIDATES = ['original_hgb', 'forward_bin_hgb']
THRESHOLDS = [i / 20 for i in range(1, 20)]
PARAMETERS = dict(ACTIVITY_PARAMETERS['rich_hist_gradient_boosting'])
METRIC = 'mean_participant_f1'
TIE_BREAK = 'lower false positives per minute, higher threshold, then fixed candidate order'
REFERENCE_RULE = 'argmax'


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ['arc/activity.py', 'arc/activity_features.py', 'arc/boosting.py',
             'arc/swallow_events.py', 'arc/activity_events.py', 'arc/evaluation.py',
             'scripts/improve_swallow_events.py', 'scripts/improve_activity.py']
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def expected_protocol(baseline, dataset_digest, splits):
    return dict(schema_version=1, candidates=CANDIDATES, thresholds=THRESHOLDS,
                candidate_parameters=PARAMETERS, selection_metric=METRIC, tie_break=TIE_BREAK,
                reference_rule=REFERENCE_RULE, reference_threshold=.5,
                supervision=swallow_events.PROTOCOL, feature_names=NAMES, feature_provenance=PROVENANCE,
                dataset_digest=dataset_digest, splits=splits, splits_digest=fingerprint(splits),
                baseline_model_digest=fingerprint(baseline), source_sha256=source_hashes(),
                training_weights='balanced training labels only', test_status='exploratory_reused_test',
                clinical_validation=False, palate_press_supported=False)


def validate_protocol(protocol, baseline, dataset_digest, splits):
    for key, value in expected_protocol(baseline, dataset_digest, splits).items():
        if protocol.get(key) != value:
            raise ValueError(f'frozen swallow protocol mismatch: {key}')


def select_winner(reports):
    """reports maps candidate to the complete fixed threshold-grid reports."""
    entries = []
    if set(reports) != set(CANDIDATES):
        raise ValueError('all fixed candidates required')
    for name in CANDIDATES:
        if len(reports[name]) != len(THRESHOLDS):
            raise ValueError('complete fixed threshold grid required')
        for threshold, report in zip(THRESHOLDS, reports[name]):
            if report.get('threshold') != threshold:
                raise ValueError('threshold report order differs from frozen grid')
            f1, rate = report.get(METRIC), report.get('false_positives_per_minute')
            if (type(f1) not in (int, float) or not np.isfinite(f1) or not 0 <= f1 <= 1
                    or type(rate) not in (int, float) or not np.isfinite(rate) or rate < 0):
                raise ValueError('finite event selection metrics required')
            entries.append((name, threshold, report))
    return max(entries, key=lambda item: (item[2][METRIC], -item[2]['false_positives_per_minute'],
                                           item[1], -CANDIDATES.index(item[0])))


def load_partition(paths, baseline, ids):
    sessions = [Session(path) for path in paths]
    if {s.metadata['participant_id'] for s in sessions} != set(ids):
        raise ValueError('partition participants differ from frozen split')
    if any(not s.complete or s.metadata['synthetic'] is not False
           or activity.signature(s) != baseline['input_signature'] for s in sessions):
        raise ValueError('complete real source/montage contract required')
    return sessions


def checked_timelines(sessions, models, partition, digest):
    caches = {name: swallow_events.timelines(sessions, model, partition=partition,
                                            dataset_digest=digest) for name, model in models.items()}
    reports = {name: swallow_events.event_report(cache, .5) for name, cache in caches.items()}
    if len({report['timeline_digest'] for report in reports.values()}) != 1:
        raise ValueError('candidate evaluation timelines differ')
    return caches


def run(args):
    baseline = json.loads(Path(args.baseline_model).read_text())
    activity.validate(baseline, runtime=True)
    if (baseline.get('algorithm') != 'hist_gradient_boosting' or baseline['encoder'] != PROVENANCE
            or baseline['synthetic_only'] or baseline['confidence_threshold'] != .5):
        raise ValueError('original real extended HGB with frozen .5 threshold required')
    splits = json.loads(Path(args.splits).read_text())
    paths, digest = inventory(args.manifest, splits)
    if baseline['dataset_digest'] != digest or baseline['splits'] != splits:
        raise ValueError('original dataset/split identity differs')
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol, baseline, digest, splits)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('choose a fresh event experiment directory')
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', protocol)
    training = load_partition(paths['train'], baseline, splits['train'])
    validation = load_partition(paths['validation'], baseline, splits['validation'])
    X, rows, exclusions = swallow_events.collect_forward(training, splits['train'])
    y = np.asarray([row['label'] for row in rows])
    if X.shape != (len(rows), len(NAMES)) or not np.isfinite(X).all() or set(y.tolist()) != set(range(5)):
        raise ValueError('finite training features and all five classes required')
    write_json(output / 'training-targets.json', dict(windows=len(rows), exclusions=exclusions,
               class_windows={label: int((y == i).sum()) for i, label in enumerate(activity.CLASSES)},
               identities_digest=fingerprint(rows)))
    fitted = HistGradientBoostingClassifier(**PARAMETERS)
    fitted.fit(X, y, sample_weight=compute_sample_weight('balanced', y))
    if fitted.classes_.tolist() != list(range(5)):
        raise ValueError('candidate class order changed')
    forward = dict(export_model(fitted, NAMES), model_version='forward-bin-v1', encoder=PROVENANCE,
                   synthetic_only=False, input_signature=baseline['input_signature'], splits=splits,
                   dataset_digest=digest, confidence_threshold=0., label_target=swallow_events.PROTOCOL,
                   protocol_digest=fingerprint(protocol), test_status='exploratory_reused_test',
                   intended_use='source swallow event research; not palate press or pressure quality')
    forward = json.loads(json.dumps(forward, allow_nan=False))
    activity.validate(forward, runtime=True)
    compiled = activity.compile_model(forward)
    expected, actual = fitted.predict_proba(X), compiled.probabilities(X)
    if not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
        raise ValueError('exported forward model differs from fitted estimator')
    write_json(output / 'export-proof.json', dict(training_windows=len(rows),
               max_absolute_probability_error=float(np.max(np.abs(actual - expected))),
               model_digest=fingerprint(forward), clinical_validation=False))
    models = dict(original_hgb=baseline, forward_bin_hgb=forward)
    for name, model in models.items():
        write_json(output / f'{name}-model.json', model)
    caches = checked_timelines(validation, models, 'validation', digest)
    reports = {name: [swallow_events.event_report(caches[name], threshold) for threshold in THRESHOLDS]
               for name in CANDIDATES}
    for name in CANDIDATES:
        write_json(output / f'{name}-validation.json', reports[name])
    reference = swallow_events.event_report(caches['original_hgb'], .5, rule=REFERENCE_RULE)
    write_json(output / 'original-argmax-validation.json', reference)
    name, threshold, selected = select_winner(reports)
    selected_model = dict(models[name], swallow_decision=dict(rule='reflex_probability', threshold=threshold,
        source_target='swallow_reflex', iou_threshold=.3, min_event_duration_s=0, gap_merge_s=0))
    activity.validate(selected_model, runtime=True)
    write_json(output / 'winner-model.json', selected_model)
    winner = dict(candidate=name, threshold=threshold, selection_metric=METRIC,
                  validation_score=selected[METRIC], tie_break=TIE_BREAK,
                  protocol_digest=fingerprint(protocol), model_digest=fingerprint(selected_model),
                  validation_report_digests={candidate: fingerprint(reports[candidate]) for candidate in CANDIDATES},
                  timeline_digest=selected['timeline_digest'], test_accessed_before_selection=False,
                  test_status='exploratory_reused_test')
    write_json(output / 'winner.json', winner)
    # No test Session is constructed until the complete selection artifact is persisted.
    test = load_partition(paths['test'], baseline, splits['test'])
    tested = {'original_hgb': baseline, name: selected_model}
    caches = checked_timelines(test, tested, 'test', digest)
    baseline_test = swallow_events.event_report(caches['original_hgb'], .5, rule=REFERENCE_RULE)
    winner_test = swallow_events.event_report(caches[name], threshold)
    write_json(output / 'original-argmax-test.json', dict(baseline_test, test_status='exploratory_reused_test'))
    write_json(output / 'winner-test.json', dict(winner_test, candidate=name,
               test_status='exploratory_reused_test', clinical_validation=False))
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'splits', 'protocol', 'baseline-model', 'output'):
        parser.add_argument('--' + name, required=True)
    with threadpool_limits(limits=2):
        winner = run(parser.parse_args())
    print(json.dumps(winner, indent=2))


if __name__ == '__main__':
    main()
