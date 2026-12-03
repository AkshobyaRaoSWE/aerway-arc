"""Deterministically refit the frozen HGB winner from local feature caches and verify export."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arc import activity
from arc.activity_features import NAMES, PROVENANCE
from arc.dataset import fingerprint, write_json
from scripts import improve_activity

WINNER = 'rich_hist_gradient_boosting'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_cache(path, participants, eligibility):
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != {'X', 'y', 'participant_ids', 'session_ids', 'start_s', 'end_s'}:
            raise ValueError('unexpected feature cache fields')
        data = {key: archive[key] for key in archive.files}
    X, y = data['X'], data['y']
    if X.ndim != 2 or X.shape[1] != len(NAMES) or X.dtype.kind not in 'fiu' or not np.isfinite(X).all():
        raise ValueError('invalid cached feature matrix')
    n = len(X)
    if n == 0 or y.shape != (n,) or y.dtype.kind not in 'iu' or not np.isin(y, range(5)).all():
        raise ValueError('invalid cached class labels')
    if any(data[key].shape != (n,) for key in ('participant_ids', 'session_ids', 'start_s', 'end_s')):
        raise ValueError('cache columns must have equal lengths')
    if data['participant_ids'].dtype.kind not in 'US' or data['session_ids'].dtype.kind not in 'US':
        raise ValueError('cached identities must be strings')
    if set(data['participant_ids'].tolist()) != set(participants):
        raise ValueError('cache participants differ from frozen partition')
    if any(data[key].dtype.kind not in 'fiu' or not np.isfinite(data[key]).all() for key in ('start_s', 'end_s')):
        raise ValueError('invalid cached timing')
    if not np.allclose(data['end_s'] - data['start_s'], .5, rtol=0, atol=1e-9):
        raise ValueError('cache must retain 500 ms windows')
    rows = [dict(participant_id=str(data['participant_ids'][i]), session_id=str(data['session_ids'][i]),
                 start_s=float(data['start_s'][i]), end_s=float(data['end_s'][i]), label=int(y[i])) for i in range(n)]
    keys = [(r['session_id'], r['start_s'], r['end_s'], r['label']) for r in rows]
    if len(set(keys)) != n or eligibility['windows'] != n or fingerprint(keys) != eligibility['window_identity_digest']:
        raise ValueError('cached eligible windows differ from frozen extraction')
    return X, y, rows


def assert_report_matches(actual, frozen, path='report'):
    """Compare all recomputed fields; frozen provenance-only fields may be additional."""
    if isinstance(actual, dict):
        if not isinstance(frozen, dict) or not set(actual).issubset(frozen):
            raise ValueError(f'{path}: missing frozen fields')
        for key, value in actual.items():
            assert_report_matches(value, frozen[key], f'{path}.{key}')
    elif isinstance(actual, list):
        if not isinstance(frozen, list) or len(actual) != len(frozen):
            raise ValueError(f'{path}: list mismatch')
        for i, value in enumerate(actual):
            assert_report_matches(value, frozen[i], f'{path}[{i}]')
    elif isinstance(actual, float):
        if isinstance(frozen, bool) or not isinstance(frozen, (int, float)) or not np.isfinite(actual) or not np.isfinite(frozen) or not np.isclose(actual, frozen, rtol=1e-12, atol=1e-12):
            raise ValueError(f'{path}: numeric mismatch')
    elif actual != frozen:
        raise ValueError(f'{path}: value mismatch')


def run(args):
    from arc import boosting
    from arc.boosting import CompiledBoosting, export_model
    source, output = Path(args.run), Path(args.output)
    if output.exists():
        raise FileExistsError('choose a fresh export directory')
    protocol = json.loads((source / 'protocol.json').read_text())
    winner = json.loads((source / 'winner.json').read_text())
    baseline = json.loads(Path(args.baseline_model).read_text())
    activity.validate(baseline, runtime=True)
    improve_activity.validate_protocol(protocol, baseline['splits'], baseline['dataset_digest'], NAMES, PROVENANCE)
    provenance = json.loads((source / 'provenance.json').read_text())
    digest = fingerprint(protocol)
    if provenance['baseline_model_digest'] != fingerprint(baseline) or provenance['protocol_digest'] != digest:
        raise ValueError('baseline or protocol changed since frozen candidate run')
    if winner['candidate'] != WINNER or winner['protocol_digest'] != digest or winner['test_status'] != 'exploratory_reused_test':
        raise ValueError('frozen exploratory HGB winner required')
    for name, expected in winner['validation_report_digests'].items():
        if fingerprint(json.loads((source / f'{name}-validation.json').read_text())) != expected:
            raise ValueError('frozen validation report changed')
    if set(winner['validation_report_digests']) != set(improve_activity.CANDIDATES):
        raise ValueError('all frozen candidate report digests required')
    threshold = winner['confidence_threshold']
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1.000001:
        raise ValueError('invalid frozen confidence threshold')
    started = time.perf_counter()
    train_eligibility = json.loads((source / 'train-eligibility.json').read_text())
    X, y, _ = load_cache(source / 'train-features.npz', protocol['splits']['train'], train_eligibility)
    if set(y.tolist()) != set(range(5)):
        raise ValueError('training must contain all five source classes')
    fitted = HistGradientBoostingClassifier(**improve_activity.PARAMETERS[WINNER])
    fitted.fit(X, y, sample_weight=compute_sample_weight('balanced', y))
    if fitted.classes_.tolist() != list(range(5)):
        raise ValueError('unexpected fitted class order')
    core = export_model(fitted, NAMES)
    model = dict(core, model_version='arc-public-activity-extended-1', encoder=PROVENANCE,
                 dataset_digest=baseline['dataset_digest'], splits=baseline['splits'],
                 input_signature=baseline['input_signature'], confidence_threshold=threshold,
                 synthetic_only=False, probability_calibration='uncalibrated_gradient_boosting_scores',
                 protocol_digest=digest, intended_use='public_swallowing_activity_research_not_press_quality',
                 test_status='exploratory_reused_test')
    # Round-trip the exact JSON artifact before testing its compiled prediction path.
    model = json.loads(json.dumps(model, allow_nan=False))
    compiled = CompiledBoosting(model)
    proofs = {}
    for partition in ('validation', 'test'):
        eligibility = json.loads((source / f'{partition}-eligibility.json').read_text())
        Xt, _, rows = load_cache(source / f'{partition}-features.npz', protocol['splits'][partition], eligibility)
        expected = fitted.predict_proba(Xt)
        actual = compiled.probabilities(Xt)
        if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.allclose(actual, expected, rtol=1e-12, atol=1e-12):
            raise ValueError(f'{partition}: exported predictions differ from fitted model')
        report = improve_activity.report(rows, actual, threshold, eligibility['exclusions'])
        filename = f'{WINNER}-validation.json' if partition == 'validation' else 'winner-test.json'
        frozen = json.loads((source / filename).read_text())
        assert_report_matches(report, frozen)
        proofs[partition] = dict(windows=len(rows), max_absolute_probability_error=float(np.max(np.abs(actual - expected))),
                                 all_probabilities_checked=True, frozen_report_digest=fingerprint(frozen),
                                 metrics_confusion_threshold_match=True)
    activity.validate(model, runtime=True)
    proof = dict(schema_version=1, candidate=WINNER, protocol_digest=digest, winner_digest=fingerprint(winner),
                 model_digest=fingerprint(model), partitions=proofs, cpu_threads=2,
                 cache_sha256={part: sha256(source / f'{part}-features.npz') for part in ('train', 'validation', 'test')},
                 parameters=improve_activity.PARAMETERS[WINNER], feature_source_sha256=improve_activity.feature_source_digest(),
                 training_weights='compute_sample_weight balanced on training labels only',
                 refit_seconds=time.perf_counter()-started, test_status='exploratory_reused_test',
                 selection_changed=False, clinical_validation=False,
                 proof_scope='refit reproduces frozen metrics; JSON matches refitted sklearn probabilities on all validation/test windows; original-run probability arrays were not saved',
                 code_sha256={
                     'export_activity_winner.py': sha256(__file__),
                     'improve_activity.py': sha256(improve_activity.__file__),
                     'boosting.py': sha256(boosting.__file__),
                     'activity.py': sha256(activity.__file__),
                 })
    output.mkdir(parents=True)
    write_json(output / 'model.json', model)
    write_json(output / 'export-proof.json', proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--baseline-model', required=True)
    parser.add_argument('--output', required=True)
    with threadpool_limits(limits=2):
        result = run(parser.parse_args())
    print(json.dumps(result['partitions'], indent=2))


if __name__ == '__main__':
    main()
