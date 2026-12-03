import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from arc.activity import CLASSES, NAMES, signature
from arc.session import Session, write_session
from arc.swallow_events import DECISION_FIXED
from arc.swallow_predict import predict


def unlabelled(path, n=2300, *, gap=None):
    meta = dict(participant_id='p1', session_id='fixture', placement_id='fixture', source='test',
        source_version='1', permission='generated', label_source='none', synthetic=True,
        acquisition_config={'signal_chain': {'emg': {'source': 'fixture'}}})
    valid = np.ones(n, dtype=bool)
    if gap is not None:
        valid[gap] = False
    write_session(path, meta, {'emg': dict(sample_rate_hz=2000, start_time_s=0,
        channels=['submental'], units=['uV'], samples=np.sin(np.arange(n))[:, None], valid=valid)}, [])
    return Session(path)


def model_for(session):
    return dict(schema_version=1, task='public_activity', classes=list(CLASSES), feature_names=list(NAMES),
        trees=[dict(left=[-1], right=[-1], feature=[-2], threshold=[-2], probabilities=[[.1,.1,.4,.3,.1]])],
        confidence_threshold=.99, synthetic_only=True, encoder={'kind':'handcrafted'},
        input_signature=signature(session), dataset_digest='a'*64,
        splits={'train':['p1'],'validation':['p2'],'test':['p3']},
        swallow_decision=dict(DECISION_FIXED, threshold=.4))


def test_unlabelled_threshold_equality_generic_gate_bypass_and_last_bin_clip(tmp_path, monkeypatch):
    session = unlabelled(tmp_path/'recording')
    assert 'source_activity' not in session.streams
    model = model_for(session)
    before = copy.deepcopy(model)
    original_read = session.read

    def read_emg_only(stream, start, end):
        assert stream == 'emg'
        return original_read(stream, start, end)

    monkeypatch.setattr(session, 'read', read_emg_only)
    result = predict(session, model)
    assert model == before
    assert len(result['predictions']) == 7
    assert all(row['swallow_candidate'] and row['valid'] for row in result['predictions'])
    assert all(row['probabilities']['swallow_reflex'] == .4 for row in result['predictions'])
    assert all(row['confidence_calibration'] == 'uncalibrated' for row in result['predictions'])
    assert result['events'] == [{'start_s':.5, 'end_s':1.15, 'confidence':pytest.approx(.4)}]
    assert result['predictions'][-1]['decision_end_s'] == 1.15


def test_quality_gap_splits_observed_candidate_intervals(tmp_path):
    session = unlabelled(tmp_path/'gap', n=5000, gap=1400)
    result = predict(session, model_for(session))
    invalid = [row for row in result['predictions'] if not row['valid']]
    assert invalid and all(row['swallow_probability'] is None and not row['swallow_candidate'] for row in invalid)
    assert len(result['events']) == 2
    assert result['events'][0]['end_s'] <= result['events'][1]['start_s']
    for event in result['events']:
        assert all(not (row['decision_start_s'] < event['end_s'] and row['decision_end_s'] > event['start_s'])
                   for row in invalid)


def test_profile_required_and_threshold_above_probability_rejects_candidate(tmp_path):
    session = unlabelled(tmp_path/'recording')
    model = model_for(session)
    model['swallow_decision']['threshold'] = .41
    assert predict(session, model)['events'] == []
    del model['swallow_decision']
    with pytest.raises(ValueError, match='profile required'):
        predict(session, model)
    model['swallow_decision'] = dict(DECISION_FIXED, threshold=float('nan'))
    with pytest.raises(ValueError, match='profile'):
        predict(session, model)


def test_no_complete_context_yields_empty_predictions_and_events(tmp_path):
    session = unlabelled(tmp_path/'short', n=900)
    result = predict(session, model_for(session))
    assert result['predictions'] == result['events'] == []


def test_actual_cli_writes_unlabelled_predictions_and_original_model_digest(tmp_path):
    from arc.dataset import fingerprint
    session = unlabelled(tmp_path/'recording')
    model = model_for(session)
    model_path, output = tmp_path/'model.json', tmp_path/'predictions.json'
    model_path.write_text(json.dumps(model))
    command = subprocess.run([sys.executable, '-m', 'arc', 'predict-swallows', str(tmp_path/'recording'),
        '--model', str(model_path), '--output', str(output)], capture_output=True, text=True, check=True)
    result = json.loads(output.read_text())
    assert result['model_digest'] == fingerprint(model)
    assert len(result['predictions']) == 7 and len(result['events']) == 1
    assert result['clinical_validation'] is False and result['palate_press_supported'] is False
    assert json.loads(command.stdout)['candidate_events'] == 1
