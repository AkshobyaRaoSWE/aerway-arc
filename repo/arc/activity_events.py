"""Whole-record swallow-event audit; public swallows are not exercise repetitions."""
import math

import numpy as np

from .activity import (CLASSES, HOP, RATE, _check_transform, features, compile_model,
                       signature, validate, window_batches)
from .dataset import dataset_identity, fingerprint
from .evaluation import extract_events, match_events, validate_splits


def _source_runs(labels, valid, rate=RATE, origin=0., target=2):
    labels = np.asarray(labels)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    valid = np.asarray(valid)
    if labels.ndim != 1 or valid.dtype != np.bool_ or valid.shape != labels.shape:
        raise ValueError('label validity must match single-channel sample labels')
    if (not math.isfinite(rate) or rate <= 0 or not math.isfinite(origin) or origin < 0
            or type(target) is not int or not 0 <= target < len(CLASSES)):
        raise ValueError('invalid source-event timebase or target')
    known = labels[valid]
    if not np.isfinite(known).all() or np.any(known != np.floor(known)) or np.any((known < 0) | (known >= len(CLASSES))):
        raise ValueError('unknown source activity label')
    active = valid & (labels == target)
    edges = np.diff(np.r_[False, active, False].astype(int))
    events, censored = [], []
    for left, right in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        event = dict(start_s=origin + left / rate, end_s=origin + right / rate)
        # Preserve excluded spans so predictions there never become false positives.
        if left == 0 or right == len(labels) or not valid[left - 1] or not valid[right]:
            censored.append(event)
        else:
            events.append(event)
    return events, censored


def source_events(labels, valid, rate=RATE, origin=0., target=2):
    events, censored = _source_runs(labels, valid, rate, origin, target)
    return events, len(censored)


def _audit_timeline(starts, ends, scores, usable, references, source_censored):
    starts, ends = np.asarray(starts), np.asarray(ends)
    usable = np.asarray(usable, dtype=bool)
    predictions = extract_events(starts, ends, scores, usable, .5)
    eligible, censored = [], list(source_censored)
    for event in references:
        overlap = np.maximum(0, np.minimum(ends, event['end_s']) - np.maximum(starts, event['start_s']))
        observed = overlap[usable].sum()
        if (not len(starts) or event['start_s'] <= starts[0] + 1e-9 or event['end_s'] >= ends[-1] - 1e-9
                or observed < event['end_s'] - event['start_s'] - 1e-9):
            censored.append(event)
        else:
            eligible.append(event)
    kept = []
    for event in predictions:
        left = int(np.searchsorted(starts, event['start_s'] - 1e-9))
        right = int(np.searchsorted(ends, event['end_s'] + 1e-9)) - 1
        boundary_unknown = (left == 0 or right + 1 == len(starts)
                            or not usable[left - 1] or not usable[right + 1]
                            or starts[left] > ends[left - 1] + 1e-9
                            or starts[right + 1] > ends[right] + 1e-9)
        touches_censored = any(c['start_s'] < event['end_s'] and c['end_s'] > event['start_s'] for c in censored)
        if not boundary_unknown and not touches_censored:
            kept.append(event)
    matched = match_events(kept, eligible, iou_threshold=.3)
    return dict(**matched, reference_events=len(eligible), predicted_events=len(kept),
                censored_reference_events=len(censored), excluded_predictions=len(predictions) - len(kept),
                signed_count_error=len(kept) - len(eligible),
                scored_decision_seconds=float(((ends - starts) * usable).sum()))


def evaluate_events(sessions, model, transform=features):
    validate(model, runtime=True)
    _check_transform(model, transform)
    validate_splits(model['splits'], [s.metadata['participant_id'] for s in sessions])
    if dataset_identity(sessions) != model['dataset_digest']:
        raise ValueError('dataset changed after split/training')
    totals = dict(tp=0, fp=0, fn=0, reference_events=0, predicted_events=0,
                  censored_reference_events=0, excluded_predictions=0, scored_decision_seconds=0.)
    by_session, timing = [], []
    compiled = compile_model(model)
    for session in sessions:
        if session.metadata['participant_id'] not in model['splits']['test']:
            continue
        if not session.complete:
            raise ValueError('incomplete event recording')
        if signature(session) != model['input_signature'] or session.metadata['synthetic'] != model['synthetic_only']:
            raise ValueError('event input contract mismatch')
        descriptor = session.streams['source_activity']
        origin = descriptor['start_time_s']
        labels, labelled = session.read('source_activity', origin, origin + descriptor['n_samples'] / RATE)
        refs, source_censored = _source_runs(labels, labelled, origin=origin)
        starts, ends, scores, usable = [], [], [], []
        if labelled.any():
            # labelled=True enforces ontology and sample alignment without using labels as inputs.
            for windows, rows in window_batches(session, labelled=True):
                keep = [i for i, row in enumerate(rows) if row['valid']]
                p = np.zeros((len(rows), len(CLASSES)))
                if keep:
                    p[keep] = compiled.probabilities(transform(windows[keep]))
                for row, values in zip(rows, p):
                    left = row['decision_start_s']
                    right = min(row['decision_end_s'], session.duration_s)
                    if right <= left:
                        continue
                    a, b = round((left - origin) * RATE), round((right - origin) * RATE)
                    known = 0 <= a < b <= len(labelled) and labelled[a:b].all()
                    accepted = row['valid'] and values.max() >= model['confidence_threshold']
                    starts.append(left); ends.append(right)
                    scores.append(float(accepted and values.argmax() == 2))
                    # Low confidence stays evaluable (missed event); bad acquisition is censored.
                    usable.append(bool(known and row['valid']))
        result = _audit_timeline(starts, ends, scores, usable, refs, source_censored)
        timing.extend(result.pop('matches'))
        row = dict(session_id=session.metadata['session_id'], participant_id=session.metadata['participant_id'],
                   annotation_status='scored' if labelled.any() else 'unlabelled', **result)
        by_session.append(row)
        for key in totals:
            totals[key] += row[key]
    ratio = lambda a, b: a / b if b else None
    scored = [r for r in by_session if r['scored_decision_seconds'] > 0]
    return dict(**totals, precision=ratio(totals['tp'], totals['tp'] + totals['fp']),
                recall=ratio(totals['tp'], totals['tp'] + totals['fn']),
                mean_absolute_recording_count_error=float(np.mean([abs(r['signed_count_error']) for r in scored])) if scored else None,
                matched_onset_mae_s=float(np.mean([abs(r['onset_error_s']) for r in timing])) if timing else None,
                matched_offset_mae_s=float(np.mean([abs(r['offset_error_s']) for r in timing])) if timing else None,
                scope='held-out source swallow_reflex events; not palate-press reps; causal output after feature-window end',
                iou_threshold=.3, min_event_duration_s=0, gap_merge_s=0, model_digest=fingerprint(model),
                sessions=by_session,
                limitations=['unknown annotations, acquisition gaps and output-edge events censored symmetrically',
                             'confidence abstention is a missed opportunity, not an acquisition exclusion',
                             'source labels do not establish independent clinical ground truth',
                             'no exercise correctness or clinical apnea claim'])
