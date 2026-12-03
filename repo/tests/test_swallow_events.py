import copy

import numpy as np
import pytest

from arc.activity import CLASSES, signature
from arc.activity_features import NAMES, PROVENANCE, features
from arc.dataset import dataset_identity
from arc.session import Session, write_session
from arc.swallow_events import (DECISION_FIXED, PROTOCOL, collect_forward, event_report,
                                timelines, validate_decision)


def recording(path, labels, participant='p1', *, samples=None, valid=None, label_valid=None, origin=0):
    n = len(labels)
    meta = dict(participant_id=participant, session_id=path.name, placement_id='fixture', source='test',
        source_version='1', permission='generated', label_source='fixture', synthetic=True,
        acquisition_config={'signal_chain': {'emg': {'source': 'fixture'}}},
        public_activity=dict(schema_version=1, stream='source_activity',
            ontology={str(i): name for i, name in enumerate(CLASSES)},
            source_null_is_rest=False, pressure_hold_labels=False))
    descriptor = dict(sample_rate_hz=2000, start_time_s=origin)
    write_session(path, meta, {
        'emg': dict(descriptor, channels=['submental'], units=['uV'],
            samples=np.sin(np.arange(n)[:, None]) if samples is None else samples,
            valid=np.ones(n, dtype=bool) if valid is None else valid),
        'source_activity': dict(descriptor, channels=['source_activity_id'], units=['class_id'],
            samples=np.asarray(labels, dtype=float)[:, None],
            valid=np.ones(n, dtype=bool) if label_valid is None else label_valid)}, [])
    return Session(path)


def model_for(sessions):
    model = dict(schema_version=1, task='public_activity', classes=list(CLASSES), feature_names=list(NAMES),
        trees=[dict(left=[-1], right=[-1], feature=[-2], threshold=[-2], probabilities=[[.1, .1, .4, .3, .1]])],
        confidence_threshold=.99, synthetic_only=True, encoder=copy.deepcopy(PROVENANCE),
        input_signature=signature(sessions[0]), dataset_digest=dataset_identity(sessions),
        splits={'train':['p1'], 'validation':['p2'], 'test':['p3']})
    return model


def test_forward_target_and_mixed_context_without_future_signal_leakage(tmp_path):
    labels = [0] * 500 + [1] * 500 + [2] * 200 + [3] * 400
    samples = np.sin(np.arange(len(labels))[:, None])
    first = recording(tmp_path/'original', labels, samples=samples, origin=2)
    changed = samples.copy(); changed[1000:] *= 100
    second = recording(tmp_path/'changed', labels, samples=changed, origin=2)
    a, rows, excluded = collect_forward([first], ['p1'])
    b, _, _ = collect_forward([second], ['p1'])
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_allclose(a[:1], features(samples[:1000][None]), rtol=1e-14, atol=1e-12)
    assert rows[0]['label'] == 2 and rows[0]['target_purity'] == 1
    assert rows[0]['start_s'] == 2 and rows[0]['end_s'] == rows[0]['target_start_s'] == 2.5
    assert rows[0]['target_end_s'] == 2.6
    assert excluded == {'incomplete_future_target': 1}
    relabelled = recording(tmp_path/'relabelled', [4] * 1000 + [3] * 600, samples=samples, origin=2)
    c, changed_rows, _ = collect_forward([relabelled], ['p1'])
    np.testing.assert_array_equal(a, c)
    assert changed_rows[0]['label'] == 3


def test_target_purity_and_unknown_labels_are_training_exclusions(tmp_path):
    labels = [0] * 1000 + [2] * 160 + [3] * 40 + [2] * 100 + [3] * 100 + [0] * 200
    s = recording(tmp_path/'mixed', labels)
    _, rows, excluded = collect_forward([s], ['p1'])
    assert rows[0]['label'] == 2 and rows[0]['target_purity'] == .8
    assert excluded['ambiguous_future_target'] == 1
    label_valid = np.ones(len(labels), dtype=bool); label_valid[1000] = False
    unknown = recording(tmp_path/'unknown', labels, label_valid=label_valid)
    _, rows, excluded = collect_forward([unknown], ['p1'])
    assert excluded['invalid_future_annotation'] == 1
    assert rows[0]['available_at_s'] == .7


def test_training_rejects_bad_ontology_and_incomplete_recording(tmp_path):
    s = recording(tmp_path/'data', [0] * 1600)
    s.metadata['public_activity']['ontology']['0'] = 'rest'
    with pytest.raises(ValueError, match='ontology'):
        collect_forward([s], ['p1'])
    s.metadata['public_activity']['ontology']['0'] = 'source_null'
    s.complete = False
    with pytest.raises(ValueError, match='incomplete'):
        collect_forward([s], ['p1'])


def test_cached_inference_uses_same_eligibility_for_mixed_targets_and_thresholds(tmp_path, monkeypatch):
    labels = [0] * 1200 + [2] * 300 + [0] * 500
    sessions = [recording(tmp_path/p, labels, p) for p in ('p1','p2','p3')]
    model = model_for(sessions)
    cache = timelines(sessions, model)
    assert len(cache) == 1 and len(cache[0]['starts']) == 5
    assert all(cache[0]['usable'])  # mixed 100 ms target at .7 s remains evaluable
    assert cache[0]['p_reflex'] == [.4] * 5  # generic confidence=.99 does not censor
    subset = timelines([sessions[-1]], model, dataset_digest=model['dataset_digest'])
    assert subset == cache
    monkeypatch.setattr('arc.swallow_events.compile_model', lambda model: pytest.fail('threshold sweep recomputed model'))
    low, high = event_report(cache, .3), event_report(cache, .8)
    assert low['timeline_digest'] == high['timeline_digest']
    assert high['fn'] == 1 and high['censored_reference_events'] == 0
    assert high['mean_participant_f1'] == 0
    changed = copy.deepcopy(cache); changed[0]['p_reflex'] = [.2] * 5; changed[0]['model_digest'] = 'changed'
    assert event_report(changed, .3)['timeline_digest'] == low['timeline_digest']


def cached_record(participant='p1'):
    starts = (.5 + np.arange(8) / 10).tolist()
    return dict(session_id=participant, participant_id=participant, source_digest='source',
        model_digest='model', partition='validation', starts=starts, ends=(np.asarray(starts) + .1).tolist(),
        usable=[True] * 8, references=[{'start_s': .7, 'end_s': 1.}], source_censored=[],
        p_reflex=[.1, .1, .4, .4, .4, .1, .1, .1],
        p_max=[.9, .9, .5, .5, .5, .9, .9, .9], argmax=[0, 0, 3, 3, 3, 0, 0, 0])


def test_direct_reflex_can_recover_event_argmax_misses_and_aggregates_people():
    cache = [cached_record('p1'), cached_record('p2')]
    direct = event_report(cache, .3)
    assert direct['tp'] == 2 and direct['fp'] == direct['fn'] == 0
    assert direct['f1'] == direct['mean_participant_f1'] == 1
    assert direct['false_positives_per_minute'] == 0
    assert direct['matched_onset_mae_s'] < 1e-9
    assert direct['matched_offset_mae_s'] < 1e-9
    assert event_report(cache, .3, rule='argmax')['fn'] == 2
    cache[1]['references'] = []
    report = event_report(cache, .3)
    assert report['mean_participant_f1'] == .5
    assert report['false_positives_per_minute'] == pytest.approx(60 / 1.6)


def test_unknown_gap_censors_event_not_confidence(tmp_path):
    cache = [cached_record()]
    cache[0]['usable'][3] = False
    report = event_report(cache, .3)
    assert report['reference_events'] == 0 and report['censored_reference_events'] == 1
    assert report['tp'] == report['fp'] == report['fn'] == 0
    cache[0]['usable'][3] = True
    cache[0]['p_reflex'][3] = .01
    assert event_report(cache, .3)['reference_events'] == 1


def test_dataset_and_partition_contracts(tmp_path):
    sessions = [recording(tmp_path/p, [0]*1600, p) for p in ('p1','p2','p3')]
    model = model_for(sessions)
    with pytest.raises(ValueError, match='digest'):
        timelines([sessions[-1]], model, dataset_digest='wrong')
    with pytest.raises(ValueError, match='partition-only'):
        timelines([sessions[0]], model, dataset_digest=model['dataset_digest'])
    model['label_target'] = dict(PROTOCOL, target_samples=100)
    with pytest.raises(ValueError, match='target contract'):
        timelines(sessions, model)


def test_decision_profile_and_cached_probability_validation():
    model = dict(label_target=copy.deepcopy(PROTOCOL), swallow_decision=dict(DECISION_FIXED, threshold=.3))
    assert validate_decision(model)['threshold'] == .3
    model['swallow_decision']['threshold'] = float('nan')
    with pytest.raises(ValueError, match='profile'):
        validate_decision(model)
    cache = [cached_record()]; cache[0]['p_reflex'][2] = float('nan')
    with pytest.raises(ValueError, match='probabilities'):
        event_report(cache, .3)
    with pytest.raises(ValueError, match='threshold'):
        event_report([cached_record()], float('nan'))
    with pytest.raises(ValueError, match='threshold'):
        event_report([cached_record()], 10 ** 1000)
