"""Forward-labelled activity training and cached causal swallow-event scoring."""
from __future__ import annotations

import numpy as np

from .activity import CLASSES, HOP, RATE, WINDOW, compile_model, signature, validate, window_batches
from .activity_features import PROVENANCE, features
from .activity_events import _audit_timeline, _source_runs
from .dataset import dataset_identity, fingerprint
from .evaluation import _timeline, validate_splits

PROTOCOL = dict(version='forward-activity-v1', context_samples=WINDOW, target_samples=HOP,
                sample_rate_hz=RATE, hop_samples=HOP, target_minimum_purity=.8,
                target='majority source class in next 100 ms; all target annotations valid',
                mixed_contexts_retained=True, iou_threshold=.3, min_event_duration_s=0,
                gap_merge_s=0, features='submental-window-local-v1')
TOTAL_KEYS = ('tp', 'fp', 'fn', 'reference_events', 'predicted_events',
              'censored_reference_events', 'excluded_predictions', 'scored_decision_seconds')
DECISION_FIXED = dict(rule='reflex_probability', source_target='swallow_reflex',
                      iou_threshold=.3, min_event_duration_s=0, gap_merge_s=0)


def validate_decision(model):
    """Validate an optional published decision profile; selection candidates omit it."""
    if 'label_target' in model and model['label_target'] != PROTOCOL:
        raise ValueError('forward activity target contract changed')
    if 'swallow_decision' not in model:
        return None
    decision = model['swallow_decision']
    if (not isinstance(decision, dict) or set(decision) != {*DECISION_FIXED, 'threshold'}
            or any(type(decision[key]) is not type(value) or decision[key] != value
                   for key, value in DECISION_FIXED.items())
            or isinstance(decision['threshold'], bool) or not isinstance(decision['threshold'], (int, float))
            or not 0 <= decision['threshold'] <= 1):
        raise ValueError('invalid published swallow decision profile')
    return decision


def _labels(session):
    signature(session)
    if not session.complete:
        raise ValueError('incomplete forward activity recording')
    annotation = session.metadata.get('public_activity', {})
    if (type(annotation.get('schema_version')) is not int or annotation['schema_version'] != 1
            or annotation.get('stream') != 'source_activity'
            or annotation.get('ontology') != {str(i): name for i, name in enumerate(CLASSES)}
            or annotation.get('source_null_is_rest') is not False
            or annotation.get('pressure_hold_labels') is not False):
        raise ValueError('documented public activity ontology required')
    emg, labels = session.streams['emg'], session.streams.get('source_activity', {})
    if (labels.get('channels') != ['source_activity_id'] or labels.get('units') != ['class_id']
            or any(labels.get(key) != emg[key] for key in ('sample_rate_hz', 'start_time_s', 'n_samples'))):
        raise ValueError('source_activity must align sample-for-sample with EMG')
    origin = emg['start_time_s']
    values, valid = session.read('source_activity', origin, origin + emg['n_samples'] / RATE)
    references, censored = _source_runs(values, valid, origin=origin)
    return values[:, 0], valid, references, censored


def _selected(sessions, ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('distinct participant IDs required')
    selected = [s for s in sessions if s.metadata['participant_id'] in ids]
    if {s.metadata['participant_id'] for s in selected} != set(ids):
        raise ValueError('requested participants missing from sessions')
    if len({s.metadata['session_id'] for s in selected}) != len(selected):
        raise ValueError('duplicate session IDs')
    return sorted(selected, key=lambda s: s.metadata['session_id'])


def collect_forward(sessions, ids):
    """Features end before their target starts; target labels never enter features."""
    matrices, rows, excluded = [], [], {}
    selected = _selected(sessions, ids)
    if len({fingerprint(signature(s)) for s in selected}) != 1 or len({s.metadata['synthetic'] for s in selected}) != 1:
        raise ValueError('forward training input contracts differ')
    for session in selected:
        labels, valid, _, _ = _labels(session)
        origin = session.streams['emg']['start_time_s']
        for windows, annotations in window_batches(session):
            keep, accepted = [], []
            for i, row in enumerate(annotations):
                start = round((row['available_at_s'] - origin) * RATE)
                stop = start + HOP
                reason = row['reason']
                if reason is None and stop > len(labels):
                    reason = 'incomplete_future_target'
                if reason is None and not valid[start:stop].all():
                    reason = 'invalid_future_annotation'
                if reason is None:
                    counts = np.bincount(labels[start:stop].astype(int), minlength=len(CLASSES))
                    label = int(counts.argmax())
                    purity = float(counts[label] / HOP)
                    if purity < PROTOCOL['target_minimum_purity']:
                        reason = 'ambiguous_future_target'
                if reason:
                    excluded[reason] = excluded.get(reason, 0) + 1
                    continue
                keep.append(i)
                accepted.append(dict(row, label=label, target_purity=purity,
                                     target_start_s=row['decision_start_s'], target_end_s=row['decision_end_s']))
            if keep:
                matrices.append(features(windows[keep]))
                rows.extend(accepted)
    if not rows:
        raise ValueError('no eligible forward activity windows')
    return np.concatenate(matrices), rows, excluded


def timelines(sessions, model, partition='test', dataset_digest=None):
    """Infer once, then sweep thresholds without recomputing features/model output.

    Partition-only callers must supply an independently verified full-cohort
    dataset_digest. Without it, sessions must contain the full frozen cohort.
    """
    validate(model, runtime=True)
    validate_decision(model)
    if model['encoder'] != PROVENANCE:
        raise ValueError('event comparison requires the exact extended feature encoder')
    if partition not in ('train', 'validation', 'test'):
        raise ValueError('unknown event partition')
    if dataset_digest is None:
        validate_splits(model['splits'], [s.metadata['participant_id'] for s in sessions])
        if dataset_identity(sessions) != model['dataset_digest']:
            raise ValueError('dataset changed after training')
    else:
        if dataset_digest != model['dataset_digest']:
            raise ValueError('verified cohort digest differs from model')
        if {s.metadata['participant_id'] for s in sessions} != set(model['splits'][partition]):
            raise ValueError('partition-only sessions must match frozen participant IDs')
    compiled = compile_model(model)
    records = []
    for session in _selected(sessions, model['splits'][partition]):
        if signature(session) != model['input_signature'] or session.metadata['synthetic'] != model['synthetic_only']:
            raise ValueError('event input contract mismatch')
        labels, labelled, references, censored = _labels(session)
        origin = session.streams['emg']['start_time_s']
        recording_end = origin + len(labels) / RATE
        starts, ends, probabilities, usable = [], [], [], []
        if labelled.any():
            for windows, rows in window_batches(session):
                keep = [i for i, row in enumerate(rows) if row['valid']]
                p = np.zeros((len(rows), len(CLASSES)))
                if keep:
                    p[keep] = compiled.probabilities(features(windows[keep]))
                for row, values in zip(rows, p):
                    left, right = row['decision_start_s'], min(row['decision_end_s'], recording_end)
                    if right <= left:
                        continue
                    a, b = round((left - origin) * RATE), round((right - origin) * RATE)
                    known = 0 <= a < b <= len(labelled) and labelled[a:b].all()
                    starts.append(left); ends.append(right); probabilities.append(values)
                    usable.append(bool(known and row['valid']))
        p = np.asarray(probabilities).reshape(-1, len(CLASSES))
        records.append(dict(session_id=session.metadata['session_id'], participant_id=session.metadata['participant_id'],
            source_digest=session.content_digest, model_digest=fingerprint(model), partition=partition,
            starts=starts, ends=ends, usable=usable, references=references, source_censored=censored,
            p_reflex=p[:, 2].tolist(), p_max=p.max(axis=1).tolist(), argmax=p.argmax(axis=1).tolist()))
    return records


def _aggregate(rows):
    totals = {key: sum(row[key] for row in rows) for key in TOTAL_KEYS}
    tp, fp, fn = (totals[key] for key in ('tp', 'fp', 'fn'))
    ratio = lambda a, b: float(a / b) if b else None
    matches = [match for row in rows for match in row['matches']]
    return dict(**totals, precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
        false_positives_per_minute=ratio(60 * fp, totals['scored_decision_seconds']),
        matched_onset_mae_s=float(np.mean([abs(m['onset_error_s']) for m in matches])) if matches else None,
        matched_offset_mae_s=float(np.mean([abs(m['offset_error_s']) for m in matches])) if matches else None,
        mean_absolute_recording_count_error=float(np.mean([abs(r['signed_count_error']) for r in rows
            if r['scored_decision_seconds'] > 0])) if any(r['scored_decision_seconds'] > 0 for r in rows) else None)


def event_report(cache, threshold, rule='reflex_probability'):
    """Apply fixed IoU=.3 and no smoothing; weak probabilities count as misses."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1.000001:
        raise ValueError('invalid swallow event threshold')
    if rule not in ('reflex_probability', 'argmax'):
        raise ValueError('unknown swallow decision rule')
    if not cache:
        raise ValueError('no event timelines')
    if len({record['model_digest'] for record in cache}) != 1 or len({record['partition'] for record in cache}) != 1:
        raise ValueError('event timelines mix models or partitions')
    rows, identity = [], []
    if len({record['session_id'] for record in cache}) != len(cache):
        raise ValueError('duplicate cached session IDs')
    for record in cache:
        if any(type(value) is not bool for value in record['usable']):
            raise ValueError('cached acquisition validity must be boolean')
        _, _, reflex, _ = _timeline(record['starts'], record['ends'], record['p_reflex'],
                                     np.asarray(record['usable'], dtype=bool))
        _, _, maximum, _ = _timeline(record['starts'], record['ends'], record['p_max'],
                                      np.asarray(record['usable'], dtype=bool))
        classes = np.asarray(record['argmax'])
        if (classes.shape != reflex.shape or not np.isfinite(classes).all()
                or np.any(classes != np.floor(classes)) or np.any((classes < 0) | (classes >= len(CLASSES)))):
            raise ValueError('invalid cached class predictions')
        scores = reflex >= threshold
        if rule == 'argmax':
            scores = (maximum >= threshold) & (classes == 2)
        result = _audit_timeline(record['starts'], record['ends'], scores.astype(float), record['usable'],
                                 record['references'], record['source_censored'])
        rows.append(dict(session_id=record['session_id'], participant_id=record['participant_id'], **result))
        identity.append({key: record[key] for key in ('session_id', 'participant_id', 'source_digest',
                         'starts', 'ends', 'usable', 'references', 'source_censored')})
    participants = {pid: _aggregate([r for r in rows if r['participant_id'] == pid])
                    for pid in sorted({r['participant_id'] for r in rows})}
    return dict(**_aggregate(rows), participants=participants, sessions=rows,
        mean_participant_f1=float(np.mean([r['f1'] for r in participants.values()])),
        empty_event_f1_convention=0., timeline_digest=fingerprint(identity),
        model_digest=cache[0]['model_digest'], partition=cache[0]['partition'], threshold=float(threshold), rule=rule,
        iou_threshold=.3, min_event_duration_s=0, gap_merge_s=0,
        scope='causal source swallow_reflex detection; not exercise correctness or apnea validation')
