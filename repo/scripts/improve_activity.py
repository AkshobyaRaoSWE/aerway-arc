"""Fixed exploratory candidates; validation selects winner before test waveforms load."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc import activity
from arc.dataset import fingerprint, write_json
from arc.evaluation import validate_splits
from arc.session import Session

CANDIDATES = ['baseline_rf4', 'rich_rf', 'rich_extra_trees', 'rich_hist_gradient_boosting']
PARAMETERS = {
    'baseline_rf4': dict(n_estimators=200, max_depth=8, min_samples_leaf=2, class_weight='balanced', seed=42),
    'rich_rf': dict(n_estimators=300, max_depth=16, min_samples_leaf=5, class_weight='balanced', random_state=42),
    'rich_extra_trees': dict(n_estimators=400, max_depth=20, min_samples_leaf=3, class_weight='balanced', random_state=42),
    'rich_hist_gradient_boosting': dict(max_iter=150, max_leaf_nodes=15, l2_regularization=1, early_stopping=False, random_state=42, categorical_features=None),
}
for _name, _factory in [('rich_rf', RandomForestClassifier), ('rich_extra_trees', ExtraTreesClassifier),
                         ('rich_hist_gradient_boosting', HistGradientBoostingClassifier)]:
    _params = dict(PARAMETERS[_name])
    if _name != 'rich_hist_gradient_boosting': _params['n_jobs'] = 2
    PARAMETERS[_name] = _factory(**_params).get_params()

POLICY = 'maximum validation coverage with selective accuracy >=0.80; otherwise abstain all'
METRIC = 'macro_f1_counting_abstention_missed'


def choose_threshold(y, probabilities):
    """Original 101-point policy, including original low-threshold tie break."""
    confidence, chosen = probabilities.max(axis=1), probabilities.argmax(axis=1)
    candidates = []
    for threshold in np.linspace(0, 1, 101):
        accepted = confidence >= threshold
        if accepted.any() and np.mean(chosen[accepted] == y[accepted]) >= .8:
            candidates.append((float(accepted.mean()), float(threshold)))
    return max(candidates, key=lambda item: (item[0], -item[1]))[1] if candidates else 1.000001


def select_winner(reports):
    return max(CANDIDATES, key=lambda name: (reports[name][METRIC], reports[name]['coverage'], -CANDIDATES.index(name)))


def inventory(manifest, splits):
    """Read identity/manifests only; never instantiate a test Session here."""
    path = Path(manifest).resolve()
    body = json.loads(path.read_text())
    if body.get('schema_version') != 1 or not isinstance(body.get('sessions'), list) or not body['sessions']:
        raise ValueError('nonempty session manifest required')
    partitions = {key: [] for key in splits}
    identities, seen, people = [], set(), set()
    for relative in body['sessions']:
        folder = (path.parent / relative).resolve()
        if not folder.is_relative_to(path.parent):
            raise ValueError('session must remain inside dataset directory')
        raw = (folder / 'session.json').read_bytes()
        source = json.loads(raw)
        metadata = source['metadata']
        sid, participant = metadata['session_id'], metadata['participant_id']
        if sid in seen:
            raise ValueError('duplicate source session')
        seen.add(sid); people.add(participant)
        identities.append(dict(session_id=sid, digest=hashlib.sha256(raw).hexdigest()))
        groups = [key for key, ids in splits.items() if participant in ids]
        if len(groups) != 1:
            raise ValueError('participant must belong to exactly one frozen split')
        partitions[groups[0]].append(folder)
    validate_splits(splits, list(people))
    return partitions, fingerprint(sorted(identities, key=lambda item: item['session_id']))


def feature_source_digest():
    from arc import activity_features
    return hashlib.sha256(Path(activity_features.__file__).read_bytes()).hexdigest()


def validate_protocol(protocol, splits, digest, feature_names, provenance):
    expected = dict(schema_version=1, seed=42, splits=splits, candidates=CANDIDATES,
                    selection_metric=METRIC, threshold_policy=POLICY, test_status='exploratory_reused_test',
                    feature_names=feature_names, candidate_parameters=PARAMETERS,
                    dataset_digest=digest, splits_digest=fingerprint(splits), feature_provenance=provenance,
                    feature_source_sha256=feature_source_digest(), tie_break='coverage then fixed candidate order')
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f'frozen protocol mismatch: {key}')


def collect_partition(paths, ids, transform, output, partition, signature):
    sessions = [Session(path) for path in paths]
    if any(s.metadata['synthetic'] is not False or activity.signature(s) != signature for s in sessions):
        raise ValueError('real source/input signature differs from original baseline')
    def checked_transform(windows):
        values = transform(windows)
        if not np.array_equal(values[:, :4], activity.features(windows)):
            raise ValueError('extended transform changed original baseline features')
        return values
    X, rows, excluded = activity.collect(sessions, ids, checked_transform)
    if not np.isfinite(X).all():
        raise ValueError('nonfinite features; no candidate-specific row dropping permitted')
    y = np.array([r['label'] for r in rows], dtype=np.int64)
    np.savez_compressed(output / f'{partition}-features.npz', X=X, y=y,
                        participant_ids=np.array([r['participant_id'] for r in rows]),
                        session_ids=np.array([r['session_id'] for r in rows]),
                        start_s=np.array([r['start_s'] for r in rows]), end_s=np.array([r['end_s'] for r in rows]))
    write_json(output / f'{partition}-eligibility.json', dict(windows=len(rows), exclusions=excluded,
        window_identity_digest=fingerprint([(r['session_id'], r['start_s'], r['end_s'], r['label']) for r in rows])))
    return X, rows, excluded


def report(rows, probabilities, threshold, excluded):
    if probabilities.shape != (len(rows), len(activity.CLASSES)) or not np.isfinite(probabilities).all():
        raise ValueError('invalid candidate probabilities')
    result = activity.metrics(rows, probabilities, threshold, excluded)
    result.update(confidence_threshold=threshold, exclusions=excluded,
                  ungated_macro_f1=activity.metrics(rows, probabilities, 0)[METRIC], participants={})
    for person in sorted({r['participant_id'] for r in rows}):
        indices = [i for i, row in enumerate(rows) if row['participant_id'] == person]
        subset = [rows[i] for i in indices]
        result['participants'][person] = activity.metrics(subset, probabilities[indices], threshold)
        result['participants'][person]['ungated_macro_f1'] = activity.metrics(subset, probabilities[indices], 0)[METRIC]
    return result


def export_forest(forest, names):
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, :]
        trees.append(dict(left=tree.children_left.tolist(), right=tree.children_right.tolist(),
                          feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
                          probabilities=(values / values.sum(axis=1, keepdims=True)).tolist()))
    model = dict(schema_version=1, task='public_activity', classes=activity.CLASSES, feature_names=list(names), trees=trees)
    activity.validate(model)
    return model


def run(args):
    from arc.activity_features import features, NAMES, PROVENANCE
    protocol = json.loads(Path(args.protocol).read_text())
    splits = json.loads(Path(args.splits).read_text())
    baseline = json.loads(Path(args.baseline_model).read_text())
    activity.validate(baseline, runtime=True)
    paths, digest = inventory(args.manifest, splits)
    validate_protocol(protocol, splits, digest, NAMES, PROVENANCE)
    if baseline['dataset_digest'] != digest or baseline['splits'] != splits or baseline['feature_names'] != NAMES[:4]:
        raise ValueError('original baseline dataset/split/feature contract differs')
    if baseline['encoder'] != {'kind': 'handcrafted'} or baseline['synthetic_only']:
        raise ValueError('original real-data handcrafted baseline required')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('choose a fresh results directory')
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'provenance.json', dict(protocol_digest=fingerprint(protocol),
        baseline_model_digest=fingerprint(baseline), threads=2, test_status='exploratory_reused_test',
        clinical_validation=False, pressure_correctness=False))
    started = time.perf_counter()
    X, rows, excluded = collect_partition(paths['train'], splits['train'], features, output, 'train', baseline['input_signature'])
    Xv, vr, ve = collect_partition(paths['validation'], splits['validation'], features, output, 'validation', baseline['input_signature'])
    y = np.array([row['label'] for row in rows]); yv = np.array([row['label'] for row in vr])
    if set(y.tolist()) != set(range(5)):
        raise ValueError('training must contain all source classes')
    models, reports, thresholds = {}, {}, {}
    for name in CANDIDATES:
        tick = time.perf_counter()
        if name == 'baseline_rf4':
            model = activity.CompiledForest(baseline)
            pt, pv = model.probabilities(X[:, :4]), model.probabilities(Xv[:, :4])
        else:
            factory = {'rich_rf': RandomForestClassifier, 'rich_extra_trees': ExtraTreesClassifier,
                       'rich_hist_gradient_boosting': HistGradientBoostingClassifier}[name]
            params = dict(PARAMETERS[name])
            if name != 'rich_hist_gradient_boosting': params['n_jobs'] = 2
            model = factory(**params)
            fit_args = {'sample_weight': compute_sample_weight('balanced', y)} if name == 'rich_hist_gradient_boosting' else {}
            model.fit(X, y, **fit_args)
            if model.classes_.tolist() != list(range(5)):
                raise ValueError('candidate class order differs')
            pt, pv = model.predict_proba(X), model.predict_proba(Xv)
        threshold = choose_threshold(yv, pv)
        if name == 'baseline_rf4' and threshold != baseline['confidence_threshold']:
            raise ValueError('original baseline validation threshold changed')
        thresholds[name] = threshold
        models[name] = model
        reports[name] = report(vr, pv, threshold, ve)
        write_json(output / f'{name}-train.json', report(rows, pt, threshold, excluded))
        write_json(output / f'{name}-validation.json', reports[name])
        print(f'{name}: validation macro F1 {reports[name][METRIC]:.6f}, coverage {reports[name]["coverage"]:.6f}, {time.perf_counter()-tick:.1f}s', flush=True)
    winner = select_winner(reports)
    write_json(output / 'winner.json', dict(candidate=winner, confidence_threshold=thresholds[winner],
        selection_metric=METRIC, validation_score=reports[winner][METRIC], tie_break='coverage then fixed candidate order',
        protocol_digest=fingerprint(protocol), test_accessed_before_selection=False, test_status='exploratory_reused_test',
        validation_report_digests={name: fingerprint(reports[name]) for name in CANDIDATES},
        model_exported=winner != 'rich_hist_gradient_boosting'))
    if winner != 'rich_hist_gradient_boosting':
        model = baseline if winner == 'baseline_rf4' else export_forest(models[winner], NAMES)
        check_X = Xv[:, :4] if winner == 'baseline_rf4' else Xv
        expected_p = models[winner].probabilities(check_X) if winner == 'baseline_rf4' else models[winner].predict_proba(check_X)
        if not np.allclose(activity.CompiledForest(model).probabilities(check_X), expected_p, rtol=1e-12, atol=1e-12):
            raise ValueError('exported winner differs from fitted forest')
        write_json(output / 'winner-forest.json', dict(model, confidence_threshold=thresholds[winner],
            research_only=True, feature_provenance=PROVENANCE if winner != 'baseline_rf4' else baseline['encoder']))
    # Selection artifact is persisted before any test Session loads source arrays.
    Xt, tr, te = collect_partition(paths['test'], splits['test'], features, output, 'test', baseline['input_signature'])
    model = models[winner]
    probabilities = model.probabilities(Xt[:, :4]) if winner == 'baseline_rf4' else model.predict_proba(Xt)
    write_json(output / 'winner-test.json', dict(report(tr, probabilities, thresholds[winner], te),
        candidate=winner, test_status='exploratory_reused_test', clinical_validation=False))
    write_json(output / 'timing.json', dict(total_seconds=time.perf_counter()-started, cpu_threads=2,
        scope='offline extraction, training and scoring; not mobile latency'))
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'splits', 'protocol', 'baseline-model', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args)


if __name__ == '__main__':
    main()
