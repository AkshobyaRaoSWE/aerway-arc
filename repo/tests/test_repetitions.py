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
