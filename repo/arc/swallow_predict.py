"""Published swallow-candidate inference without reference annotations."""
import numpy as np

from .activity import predict as activity_predict, validate
from .evaluation import extract_events
from .swallow_events import validate_decision


def predict(session, model):
    """Return quality-gated decisions and observed contiguous candidate intervals."""
    validate(model, runtime=True)
    decision = validate_decision(model)
    if decision is None:
        raise ValueError('published swallow decision profile required')
    # Event selection uses class-2 probability, not the generic argmax gate.
    scoring_model = dict(model, confidence_threshold=0.)
    stream = session.streams.get('emg')
    if stream is None:
        raise ValueError('EMG stream required for swallow inference')
    recording_end = stream['start_time_s'] + stream['n_samples'] / stream['sample_rate_hz']
    predictions = []
    for row in activity_predict(session, scoring_model):
        row['decision_end_s'] = min(row['decision_end_s'], recording_end)
        if row['decision_end_s'] <= row['decision_start_s']:
            continue
        probability = row['probabilities']['swallow_reflex'] if row['valid'] else None
        predictions.append(dict(row, swallow_probability=probability,
            swallow_candidate=bool(row['valid'] and probability >= decision['threshold'])))
    events = extract_events(
        [row['decision_start_s'] for row in predictions],
        [row['decision_end_s'] for row in predictions],
        [row['swallow_probability'] if row['valid'] else 0. for row in predictions],
        np.asarray([row['valid'] for row in predictions], dtype=bool),
        decision['threshold'], min_duration_s=decision['min_event_duration_s'],
        gap_merge_s=decision['gap_merge_s'])
    return dict(predictions=predictions, events=events, swallow_decision=dict(decision),
        confidence_calibration='uncalibrated',
        scope='source swallow candidates at decision time; not pressure correctness or apnea detection',
        limitations=['recording edges and acquisition gaps can truncate candidates',
                     'no reference labels used; candidate intervals are not validated swallow events'])
