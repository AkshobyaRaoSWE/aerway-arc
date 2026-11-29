import numpy as np
from arc.activity_events import source_events


def test_exact_source_events_and_unknown_edge_censoring():
    labels=np.array([0,2,2,0,2,2,0,2])
    valid=np.ones(8,dtype=bool)
    events,censored=source_events(labels,valid,rate=10)
    assert events==[{'start_s':.1,'end_s':.3},{'start_s':.4,'end_s':.6}]
    assert censored==1
    valid[3]=False
    events,censored=source_events(labels,valid,rate=10)
    assert events==[] and censored==3


def test_censored_reference_predictions_are_not_false_positives():
    from arc.activity_events import _audit_timeline
    starts=np.arange(5)/10; ends=starts+.1
    result=_audit_timeline(starts,ends,[0,1,1,0,0],np.ones(5,dtype=bool),[],
                           [{'start_s':.1,'end_s':.3}])
    assert result['fp']==0 and result['excluded_predictions']==1


def test_unknown_gap_does_not_fragment_reference_into_easier_events():
    from arc.activity_events import _audit_timeline
    starts=np.arange(8)/10; ends=starts+.1
    usable=np.ones(8,dtype=bool); usable[3]=False
    result=_audit_timeline(starts,ends,[0,1,1,0,1,1,0,0],usable,
                           [{'start_s':.1,'end_s':.6}],[])
    assert result['reference_events']==0 and result['censored_reference_events']==1
    assert result['predicted_events']==0 and result['excluded_predictions']==2
    assert result['tp']==result['fp']==result['fn']==0


def test_unknown_and_recording_edges_censor_prediction_fragments():
    from arc.activity_events import _audit_timeline
    starts=np.arange(6)/10; ends=starts+.1
    usable=np.array([True,True,False,True,True,True])
    result=_audit_timeline(starts,ends,[1,1,0,1,0,1],usable,[],[])
    assert result['fp']==0 and result['excluded_predictions']==3


def test_valid_reference_with_abstention_is_missed_not_censored():
    from arc.activity_events import _audit_timeline
    starts=np.arange(6)/10; ends=starts+.1
    result=_audit_timeline(starts,ends,[0]*6,np.ones(6,dtype=bool),
                           [{'start_s':.1,'end_s':.4}],[])
    assert result['fn']==1 and result['censored_reference_events']==0


def test_event_evaluation_checks_split_dataset_and_runtime(tmp_path):
    import pytest
    from test_activity import recording,runtime_model
    from arc.activity_events import evaluate_events
    from arc.dataset import dataset_identity
    sessions=[recording(tmp_path/p,[0]*1000,p) for p in ('p1','p2','p3')]
    model=runtime_model(); model['dataset_digest']=dataset_identity(sessions)
    assert evaluate_events(sessions,model)['reference_events']==0
    model['confidence_threshold']=float('nan')
    with pytest.raises(ValueError,match='threshold'): evaluate_events(sessions,model)
    model=runtime_model(); model['dataset_digest']='a'*64
    with pytest.raises(ValueError,match='dataset changed'): evaluate_events(sessions,model)
    model['splits']['test']=['p1']
    with pytest.raises(ValueError,match='leakage'): evaluate_events(sessions,model)


def test_complete_event_matches_with_exact_causal_timing():
    from arc.activity_events import _audit_timeline
    starts=1+np.arange(6)/10; ends=starts+.1
    result=_audit_timeline(starts,ends,[0,1,1,1,0,0],np.ones(6,dtype=bool),
                           [{'start_s':1.1,'end_s':1.4}],[])
    assert result['tp']==1 and result['fp']==result['fn']==0
    assert abs(result['matches'][0]['onset_error_s'])<1e-9
    assert abs(result['matches'][0]['offset_error_s'])<1e-9
