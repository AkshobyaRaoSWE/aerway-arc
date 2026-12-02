import pytest
from arc.repetitions import RepCounter


def run(labels, valid=None):
    counter = RepCounter(min_press_s=.2, min_release_s=.2)
    events = []
    for i, label in enumerate(labels):
        event = counter.update(i / 10, (i + 1) / 10, label, .9, True if valid is None else valid[i])
        if event: events.append(event)
    return counter, events


P, R = 'tongue_palate_press', 'rest'


def test_counts_completed_press_once_after_release():
    counter, events = run([R]*2 + [P]*8 + [R]*5)
    assert counter.count == 1
    assert events[0]['start_s'] == .2 and events[0]['end_s'] == 1
    assert events[0]['confirmed_at_s'] == 1.2
    assert events[0]['press_quality'] == 'not_assessed'


def test_dropouts_confounds_and_initial_partial_press_never_count():
    assert run([P]*5+[R]*2)[0].count == 0
    assert run([R]*2+[P]*5+['swallow_reflex']+[R]*2)[0].count == 0
    labels = [R]*2+[P]*5+[R]*2
    valid = [True]*len(labels); valid[4] = False
    assert run(labels, valid)[0].count == 0
    assert run(['source_null']*2+[P]*5+[R]*2)[0].count == 0


def test_gap_and_overlapping_intervals():
    c = RepCounter(min_press_s=.2, min_release_s=.2)
    c.update(0,.2,R,.9); c.update(.2,.8,P,.9)
    assert c.update(1,1.4,R,.9) is None and c.count == 0
    with pytest.raises(ValueError, match='ordered'): c.update(1.3,1.5,R,.9)


def test_short_release_does_not_merge_two_presses_or_count_twice():
    assert run([R]*2+[P]*3+[R]+[P]*3+[R]*2)[0].count == 0
    assert run([R]*2+[P]*3+[R]*2+[P]*3+[R]*2)[0].count == 2


def test_first_valid_release_after_gap_can_rearm():
    counter = RepCounter(min_press_s=.2, min_release_s=.2)
    counter.update(0, .2, R, .9)
    counter.update(.2, .4, P, .9)
    counter.update(1, 1.2, R, .9)
    counter.update(1.2, 1.5, P, .9)
    event = counter.update(1.5, 1.7, R, .9)
    assert event is not None and event['start_s'] == 1.2
    assert counter.count == 1


@pytest.mark.parametrize('field,value', [('min_press_s', True), ('min_release_s', '0.3'),
                                       ('enter_confidence', True), ('stay_confidence', None)])
def test_rules_reject_non_numeric_and_boolean_values(field, value):
    with pytest.raises(ValueError): RepCounter(**{field: value})


@pytest.mark.parametrize('args', [(False, .2, R, .9), (0, .2, R, True),
                                 (0, .2, [], .9), (0, .2, '', .9)])
def test_malformed_decision_does_not_mutate_state(args):
    counter = RepCounter()
    with pytest.raises(ValueError): counter.update(*args)
    assert counter.previous_end is None


def test_batch_rejects_cross_recording_rep():
    from arc.repetitions import count_repetitions
    rows = [dict(start_s=i*.5, end_s=(i+1)*.5, class_label=label, probability=.9,
                 valid=True, session_id=session) for i, (label, session) in
            enumerate([(R, 'one'), (P, 'two'), (R, 'two')])]
    with pytest.raises(ValueError, match='session'):
        count_repetitions(rows)


def causal_rows():
    return [dict(start_s=i*.1, end_s=.5+i*.1, decision_start_s=.5+i*.1,
                 decision_end_s=.6+i*.1, available_at_s=.5+i*.1,
                 class_label=label, probability=.9, valid=True)
            for i, label in enumerate([R]*3+[P]*3+[R]*3)]


def test_batch_uses_causal_decisions_not_overlapping_feature_windows():
    from arc.repetitions import count_repetitions
    result = count_repetitions(causal_rows())
    assert result['count'] == 1
    assert result['repetitions'][0]['start_s'] == .8
    rows = causal_rows()
    for row in rows:
        row['class_label'] = 'source_null'
    assert count_repetitions(rows)['count'] == 0


@pytest.mark.parametrize('missing', ['decision_start_s', 'decision_end_s', 'available_at_s'])
def test_partial_causal_fields_rejected(missing):
    from arc.repetitions import count_repetitions
    rows = causal_rows(); del rows[0][missing]
    with pytest.raises(ValueError, match='together'): count_repetitions(rows)


def test_backdated_decision_rejected():
    from arc.repetitions import count_repetitions
    rows = causal_rows(); rows[0]['available_at_s'] = .6
    with pytest.raises(ValueError, match='availability'): count_repetitions(rows)


def test_maximum_duration_allows_timestamp_roundoff():
    counter = RepCounter(min_press_s=.2, min_release_s=.1, max_press_s=.3)
    counter.update(0, .1, R, .9)
    counter.update(.1, .4, P, .9)
    assert counter.update(.4, .5, R, .9) is not None
