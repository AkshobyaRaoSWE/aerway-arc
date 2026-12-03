"""Public activity benchmark, separate from pressure-defined awake correctness."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .dataset import dataset_identity, fingerprint, is_clipped, write_json
from .evaluation import validate_splits
from .models import validate_bundle

CLASSES = ['source_null', 'swallow_preparation', 'swallow_reflex', 'cough', 'speech']
RATE = 2000
WINDOW = 1000
HOP = 200
NAMES = ['submental.rms_uV', 'submental.mav_uV', 'submental.waveform_length_uV_per_s',
         'submental.rms_slope_uV_per_s']


def features(windows):
    if np.iscomplexobj(windows):
        raise ValueError('real-valued activity windows required')
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (WINDOW, 1) or not np.isfinite(x).all():
        raise ValueError('activity features require finite [N,1000,1] windows in uV')
    x = x[:, :, 0] - x[:, :, 0].mean(axis=1, keepdims=True)
    rms = lambda a: np.sqrt(np.mean(a * a, axis=1))
    result = np.column_stack((rms(x), np.abs(x).mean(axis=1),
                             np.abs(np.diff(x, axis=1)).mean(axis=1) * RATE,
                             (rms(x[:, WINDOW // 2:]) - rms(x[:, :WINDOW // 2])) / .25))
    if not np.isfinite(result).all():
        raise ValueError('activity feature overflow')
    return result


def signature(session):
    stream = session.streams.get('emg', {})
    if stream.get('sample_rate_hz') != RATE or len(stream.get('channels', [])) != 1 or stream.get('units') != ['uV']:
        raise ValueError('activity benchmark requires one explicitly identified 2000 Hz EMG channel in uV')
    chain = session.metadata['acquisition_config'].get('signal_chain', {}).get('emg')
    if not isinstance(chain, dict) or not chain:
        raise ValueError('documented EMG signal chain required')
    return dict(sample_rate_hz=RATE, channels=stream['channels'], units=['uV'], signal_chain=chain)


def window_batches(session, labelled=False, batch_size=256):
    """Trailing windows. Predictions become available at end_s, never at onset."""
    if type(batch_size) is not int or not 1 <= batch_size <= 4096:
        raise ValueError('batch_size must be an integer in 1..4096')
    sig = signature(session)
    stream = session.streams['emg']
    origin = stream['start_time_s']
    if labelled:
        annotation = session.metadata.get('public_activity', {})
        if (type(annotation.get('schema_version')) is not int or annotation['schema_version'] != 1
                or annotation.get('stream') != 'source_activity'
                or annotation.get('ontology') != {str(i): name for i, name in enumerate(CLASSES)}
                or annotation.get('source_null_is_rest') is not False
                or annotation.get('pressure_hold_labels') is not False):
            raise ValueError('documented public activity ontology required; null is not rest or press quality')
        labels = session.streams.get('source_activity', {})
        if labels.get('channels') != ['source_activity_id'] or labels.get('units') != ['class_id']:
            raise ValueError('source_activity requires one class_id annotation channel')
        if labels.get('sample_rate_hz') != RATE or labels.get('start_time_s') != origin or labels.get('n_samples') != stream['n_samples']:
            raise ValueError('source_activity must align sample-for-sample with EMG')
    total = stream['n_samples']
    for first in range(0, max(0, total - WINDOW + 1), HOP * batch_size):
        starts = np.arange(first, min(first + HOP * batch_size, total - WINDOW + 1), HOP)
        end = int(starts[-1]) + WINDOW
        samples, valid = session.read('emg', origin + first / RATE, origin + end / RATE)
        if labelled:
            y, yvalid = session.read('source_activity', origin + first / RATE, origin + end / RATE)
        windows, rows = [], []
        for start in starts:
            left = int(start) - first
            x = samples[left:left + WINDOW]
            reason = None
            if not valid[left:left + WINDOW].all(): reason = 'missing_or_invalid_samples'
            elif is_clipped(x, sig['signal_chain']): reason = 'clipped'
            elif np.ptp(x) == 0: reason = 'flatline'
            row = dict(participant_id=session.metadata['participant_id'], session_id=session.metadata['session_id'],
                       start_s=float(origin + start / RATE), end_s=float(origin + (start + WINDOW) / RATE),
                       available_at_s=float(origin + (start + WINDOW) / RATE),
                       decision_start_s=float(origin + (start + WINDOW) / RATE),
                       decision_end_s=float(origin + (start + WINDOW + HOP) / RATE),
                       decision_scope='forward held decision; feature support is start_s/end_s',
                       valid=reason is None, reason=reason)
            if labelled:
                ys = y[left:left + WINDOW, 0]
                if not yvalid[left:left + WINDOW].all() or not np.isfinite(ys).all():
                    row['label'] = None
                    row['label_exclusion'] = 'invalid_annotation'
                elif np.any(ys != ys[0]):
                    row['label'] = None
                    row['label_exclusion'] = 'mixed_label_window'
                elif ys[0] != int(ys[0]) or not 0 <= ys[0] < len(CLASSES):
                    raise ValueError('unknown source activity label')
                else:
                    row['label'] = int(ys[0])
            windows.append(x if reason is None else np.zeros((WINDOW, 1)))
            rows.append(row)
        yield np.asarray(windows), rows


def collect(sessions, ids, transform=features):
    matrices, rows, excluded = [], [], {}
    for session in sessions:
        if session.metadata['participant_id'] not in ids: continue
        if not session.complete: raise ValueError('incomplete activity recording')
        for windows, annotations in window_batches(session, labelled=True):
            keep = [i for i, row in enumerate(annotations) if row['valid'] and row.get('label') is not None]
            for row in annotations:
                reason = row['reason'] or row.get('label_exclusion')
                if reason: excluded[reason] = excluded.get(reason, 0) + 1
            if keep:
                matrices.append(transform(windows[keep]))
                rows.extend(annotations[i] for i in keep)
    if not rows: raise ValueError('no eligible activity windows')
    return np.concatenate(matrices), rows, excluded


def fit(X, y, names=NAMES):
    x, y = np.asarray(X), np.asarray(y)
    if x.ndim != 2 or not np.isfinite(x).all() or len(names) != x.shape[1] or len(set(names)) != len(names):
        raise ValueError('invalid activity feature matrix/names')
    if y.shape != (len(x),) or set(y.tolist()) != set(range(len(CLASSES))):
        raise ValueError('training must contain all five documented source classes')
    forest = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2,
                                    class_weight='balanced', random_state=42, n_jobs=1).fit(x, y)
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        counts = tree.value[:, 0, :]
        trees.append(dict(left=tree.children_left.tolist(), right=tree.children_right.tolist(),
                          feature=tree.feature.tolist(), threshold=tree.threshold.tolist(),
                          probabilities=(counts / counts.sum(axis=1, keepdims=True)).tolist()))
    model = dict(schema_version=1, task='public_activity', model_version='arc-public-activity-1',
                 classes=CLASSES, feature_names=list(names), trees=trees,
                 probability_calibration='uncalibrated_forest_vote', training_rows=len(x),
                 parameters=dict(n_estimators=200, max_depth=8, min_samples_leaf=2, class_weight='balanced', seed=42))
    validate(model)
    return model


def binary_view(model, cls):
    return dict(schema_version=1, task='awake', algorithm='random_forest', feature_names=model['feature_names'],
                trees=[{**{k: t[k] for k in ('left', 'right', 'feature', 'threshold')},
                        'probability': [r[cls] for r in t['probabilities']]} for t in model['trees']])


def validate(model, runtime=False):
    if (not isinstance(model, dict) or type(model.get('schema_version')) is not int
            or model['schema_version'] != 1 or model.get('task') != 'public_activity'
            or model.get('classes') != CLASSES):
        raise ValueError('unsupported activity model/ontology')
    if model.get('algorithm') == 'hist_gradient_boosting':
        from .boosting import validate as validate_boosting
        validate_boosting(model)
    else:
        if model.get('algorithm') not in (None, 'random_forest'):
            raise ValueError('unsupported activity algorithm')
        trees = model.get('trees')
        if not isinstance(trees, list) or not 1 <= len(trees) <= 1000:
            raise ValueError('invalid activity forest')
        for tree in trees:
            if not isinstance(tree, dict) or not isinstance(tree.get('left'), list):
                raise ValueError('invalid activity tree')
            values = np.asarray(tree.get('probabilities'), dtype=float)
            if (values.shape != (len(tree['left']), len(CLASSES)) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))
                    or not np.allclose(values.sum(axis=1), 1, rtol=1e-12, atol=1e-12)):
                raise ValueError('invalid multiclass probabilities')
        try:
            validate_bundle(binary_view(model, 0))
        except (KeyError, TypeError) as exc:
            raise ValueError('incomplete activity forest') from exc
    if runtime:
        threshold = model.get('confidence_threshold')
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not np.isfinite(threshold) or not 0 <= threshold <= 1.000001):
            raise ValueError('invalid confidence threshold')
        if type(model.get('synthetic_only')) is not bool:
            raise ValueError('explicit synthetic model provenance required')
        encoder = model.get('encoder')
        if not isinstance(encoder, dict) or encoder.get('kind') not in ('handcrafted', 'tinymyo_frozen', 'handcrafted_extended'):
            raise ValueError('unsupported activity encoder')
        if encoder['kind'] == 'handcrafted' and model['feature_names'] != NAMES:
            raise ValueError('handcrafted feature contract changed')
        if encoder['kind'] == 'handcrafted_extended':
            from .activity_features import NAMES as extended_names, PROVENANCE
            if encoder != PROVENANCE or model['feature_names'] != extended_names:
                raise ValueError('extended feature contract changed')
        if model.get('algorithm') == 'hist_gradient_boosting' and encoder['kind'] != 'handcrafted_extended':
            raise ValueError('boosted activity model requires extended feature contract')
        sig = model.get('input_signature')
        if (not isinstance(sig, dict) or sig.get('sample_rate_hz') != RATE
                or not isinstance(sig.get('channels'), list) or len(sig['channels']) != 1
                or not isinstance(sig['channels'][0], str) or not sig['channels'][0].strip()
                or sig.get('units') != ['uV'] or not isinstance(sig.get('signal_chain'), dict)
                or not sig['signal_chain']):
            raise ValueError('invalid activity input signature')
        digest = model.get('dataset_digest')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('invalid activity dataset digest')
        if 'label_target' in model or 'swallow_decision' in model:
            from .swallow_events import validate_decision
            validate_decision(model)
        splits = model.get('splits')
        if not isinstance(splits, dict) or any(not isinstance(ids, list) for ids in splits.values()):
            raise ValueError('activity participant splits required')
        validate_splits(splits, [p for ids in splits.values() for p in ids])
    return model


class CompiledForest:
    """Validated forest snapshot; immutable buffers isolate later model edits."""

    def __init__(self, model):
        validate(model)
        if model.get('algorithm') == 'hist_gradient_boosting':
            raise ValueError('boosted models require compile_model dispatch')
        self._feature_count = len(model['feature_names'])
        self._trees = tuple(tuple(np.frombuffer(np.asarray(tree[key], dtype=dtype).tobytes(), dtype=dtype)
                                  .reshape(np.asarray(tree[key]).shape)
                                  for key, dtype in (('left', np.int64), ('right', np.int64),
                                                     ('feature', np.int64), ('threshold', np.float64),
                                                     ('probabilities', np.float64))) for tree in model['trees'])

    def probabilities(self, X):
        if np.iscomplexobj(X):
            raise ValueError('real-valued activity features required')
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self._feature_count or not np.isfinite(x).all():
            raise ValueError('finite activity features must match model contract')
        # Match sklearn float32 comparisons, traversing each tree once for all classes.
        with np.errstate(over='ignore'):
            x32 = x.astype(np.float32)
        if not np.isfinite(x32).all():
            raise ValueError('activity features exceed forest numeric range')
        output = np.zeros((len(x), len(CLASSES)))
        for left, right, feature, thresholds, values in self._trees:
            node = np.zeros(len(x), dtype=int)
            active = np.flatnonzero(left[node] != -1)
            while len(active):
                current = node[active]
                take_left = x32[active, feature[current]] <= thresholds[current]
                node[active] = np.where(take_left, left[current], right[current])
                active = active[left[node[active]] != -1]
            output += values[node]
        return output / len(self._trees)


def compile_model(model):
    if not isinstance(model, dict):
        raise ValueError('activity model must be a JSON object')
    if model.get('algorithm') == 'hist_gradient_boosting':
        from .boosting import CompiledBoosting
        return CompiledBoosting(model)
    return CompiledForest(model)


def probabilities(model, X):
    return compile_model(model).probabilities(X)


def _default_transform(model):
    if model['encoder']['kind'] == 'handcrafted':
        return features
    if model['encoder']['kind'] == 'handcrafted_extended':
        from .activity_features import features as extended_features
        return extended_features
    raise ValueError('transfer scoring requires its frozen encoder; use transfer runner')


def _check_transform(model, transform):
    if model['encoder']['kind'] == 'handcrafted':
        if transform is not features:
            raise ValueError('handcrafted model requires its exact feature transform')
    elif model['encoder']['kind'] == 'handcrafted_extended':
        from .activity_features import features as extended_features
        if transform is not extended_features:
            raise ValueError('extended model requires its exact feature transform')
    elif getattr(getattr(transform, '__self__', None), 'provenance', None) != model['encoder']:
        raise ValueError('frozen encoder provenance differs from trained model')


def metrics(rows, p, threshold, exclusions=None):
    y = np.array([r['label'] for r in rows])
    chosen, confidence = p.argmax(axis=1), p.max(axis=1)
    accepted = confidence >= threshold
    predicted = np.where(accepted, chosen, -1)
    pr, re, f1, support = precision_recall_fscore_support(y, predicted, labels=np.arange(len(CLASSES)), zero_division=0)
    result = dict(windows=len(y), coverage=float(accepted.mean()), accuracy_counting_abstention_wrong=float(np.mean(predicted == y)),
                  argmax_accuracy=float(accuracy_score(y, chosen)),
                  selective_accuracy=float(np.mean(predicted[accepted] == y[accepted])) if accepted.any() else None,
                  macro_f1_counting_abstention_missed=float(f1.mean()),
                  confusion_labels=['abstain'] + CLASSES,
                  confusion_matrix=confusion_matrix(y, predicted, labels=[-1, *range(len(CLASSES))]).tolist(),
                  per_class={name: dict(precision=float(pr[i]), recall=float(re[i]), f1=float(f1[i]), support=int(support[i])) for i, name in enumerate(CLASSES)},
                  multiclass_brier=float(np.mean(np.sum((p - np.eye(len(CLASSES))[y]) ** 2, axis=1))))
    total = len(y) + sum(exclusions.values()) if exclusions is not None else None
    result.update(total_windows=total, eligible_windows=len(y),
                  eligible_fraction=len(y) / total if total else None,
                  coverage_scope='confidence acceptance conditional on valid homogeneous labelled windows',
                  coverage_among_eligible_windows=float(accepted.mean()),
                  accepted_fraction_all_windows=float(accepted.sum() / total) if total else None)
    return result


def train(sessions, splits, output, transform=features, feature_names=NAMES, encoder=None):
    output = Path(output)
    if output.exists(): raise FileExistsError('choose a new activity run directory')
    validate_splits(splits, [s.metadata['participant_id'] for s in sessions])
    signatures = {fingerprint(signature(s)) for s in sessions}
    if len(signatures) != 1: raise ValueError('activity input contracts differ')
    synthetic = {s.metadata['synthetic'] for s in sessions}
    if len(synthetic) != 1: raise ValueError('mixed synthetic and real recordings')
    output.mkdir(parents=True)
    write_json(output / 'protocol.json', dict(splits=splits, dataset_digest=dataset_identity(sessions), window_s=.5, hop_s=.1,
               classes=CLASSES, threshold_rule='maximum validation coverage with selective accuracy >=0.80; otherwise abstain all',
               threshold_target_is_clinical=False, pressure_correctness=False, model_selection='fixed RF configuration; compare encoders on same splits'))
    started = time.perf_counter()
    X, rows, train_exclusions = collect(sessions, splits['train'], transform)
    model = fit(X, [r['label'] for r in rows], feature_names)
    del X
    Xv, vr, validation_exclusions = collect(sessions, splits['validation'], transform)
    pv = probabilities(model, Xv)
    candidates = []
    for threshold in np.linspace(0, 1, 101):
        accepted = pv.max(axis=1) >= threshold
        if accepted.any() and np.mean(pv.argmax(axis=1)[accepted] == np.array([r['label'] for r in vr])[accepted]) >= .8:
            candidates.append((float(accepted.mean()), float(threshold)))
    threshold = max(candidates, key=lambda v: (v[0], -v[1]))[1] if candidates else 1.000001
    model.update(input_signature=signature(sessions[0]), confidence_threshold=threshold, synthetic_only=synthetic.pop(),
                 encoder=encoder or {'kind': 'handcrafted'}, splits=splits, dataset_digest=dataset_identity(sessions),
                 intended_use='public_swallowing_activity_research_not_press_quality', training_seconds=time.perf_counter() - started)
    validate(model, runtime=True)
    _check_transform(model, transform)
    write_json(output / 'model.json', model)
    write_json(output / 'validation.json', dict(**metrics(vr, pv, threshold, validation_exclusions), exclusions=validation_exclusions,
                                               train_exclusions=train_exclusions, confidence_threshold=threshold))
    return model


def evaluate(sessions, model, transform=None, partition='test'):
    validate(model, runtime=True)
    if 'label_target' in model:
        raise ValueError('forward-bin model requires evaluate-swallows; homogeneous-window targets differ')
    transform = _default_transform(model) if transform is None else transform
    _check_transform(model, transform)
    if partition not in ('test', 'validation'): raise ValueError('held-out partition required')
    validate_splits(model['splits'], [s.metadata['participant_id'] for s in sessions])
    if dataset_identity(sessions) != model['dataset_digest']: raise ValueError('dataset changed after split/training')
    if any(s.metadata['synthetic'] != model['synthetic_only'] or signature(s) != model['input_signature'] for s in sessions):
        raise ValueError('activity model source/montage contract mismatch')
    X, rows, excluded = collect(sessions, model['splits'][partition], transform)
    started = time.perf_counter()
    p = probabilities(model, X)
    elapsed = time.perf_counter() - started
    report = dict(**metrics(rows, p, model['confidence_threshold'], excluded), partition=partition, exclusions=excluded,
                  synthetic_only=model['synthetic_only'], model_digest=fingerprint(model),
                  participants={}, classifier_seconds=elapsed, classifier_ms_per_window=elapsed / len(rows) * 1000,
                  limitations=['homogeneous labelled windows only; transition windows excluded',
                               'source_null is not confirmed rest', 'no tongue press or pressure-quality labels',
                               'uncalibrated probabilities; no unknown-muscle detection guarantee',
                               'quality screen does not independently establish contact or absence of clipping',
                               'source annotations do not independently prove exercise correctness'])
    for participant in model['splits'][partition]:
        selected = [i for i, row in enumerate(rows) if row['participant_id'] == participant]
        report['participants'][participant] = metrics([rows[i] for i in selected], p[selected], model['confidence_threshold']) if selected else {'windows': 0}
    return report


def predict(session, model):
    validate(model, runtime=True)
    transform = _default_transform(model)
    _check_transform(model, transform)
    if session.metadata['synthetic'] != model['synthetic_only'] or signature(session) != model['input_signature']:
        raise ValueError('activity model source/montage contract mismatch; local adaptation required')
    forest = compile_model(model)
    for windows, rows in window_batches(session):
        p = forest.probabilities(transform(windows))
        for row, values in zip(rows, p):
            row['decision_end_s'] = min(row['decision_end_s'], session.duration_s)
            if row['decision_end_s'] <= row['decision_start_s']:
                continue
            confidence = float(values.max())
            if row['valid'] and confidence < model['confidence_threshold']:
                row.update(valid=False, reason='low_confidence')
            yield {**row, 'class_label': CLASSES[int(values.argmax())] if row['valid'] else 'abstain',
                   'probability': confidence if row['valid'] else None,
                   'probabilities': dict(zip(CLASSES, map(float, values))) if row['valid'] else None,
                   'confidence_calibration': 'uncalibrated', 'press_quality': 'unavailable_without_reference_validation'}
