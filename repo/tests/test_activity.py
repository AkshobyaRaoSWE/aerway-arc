import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from arc.activity import CLASSES, features, fit, probabilities, metrics, window_batches
from arc.session import write_session, Session


def recording(path, labels, participant='p1'):
    n = len(labels)
    meta = dict(participant_id=participant, session_id=f's-{participant}', placement_id='fixture', source='test', source_version='1',
                permission='generated', label_source='fixture', synthetic=True,
                acquisition_config={'signal_chain': {'emg': {'source': 'fixture'}}},
                public_activity={'schema_version':1,'stream':'source_activity',
                                 'ontology':{str(i):name for i,name in enumerate(CLASSES)},
                                 'source_null_is_rest':False,'pressure_hold_labels':False})
    descriptor = dict(sample_rate_hz=2000, start_time_s=0)
    write_session(path,meta,{'emg':dict(descriptor,channels=['submental'],units=['uV'],
                  samples=np.sin(np.arange(n)[:,None]),valid=np.ones(n,dtype=bool)),
                  'source_activity':dict(descriptor,channels=['source_activity_id'],units=['class_id'],
                  samples=np.array(labels,dtype=float)[:,None],valid=np.ones(n,dtype=bool))},[])
    return Session(path)


def test_window_causality_transition_exclusion_and_null_kept(tmp_path):
    s = recording(tmp_path/'session',[0]*1000+[2]*1000)
    batches = list(window_batches(s,True))
    rows = [r for _, rs in batches for r in rs]
    assert rows[0]['label'] == 0 and CLASSES[0] == 'source_null'
    assert rows[0]['available_at_s'] == .5
    assert rows[1]['label'] is None
    assert rows[-1]['label'] == 2 and rows[-1]['end_s'] == 1


def test_features_are_channel_local_and_do_not_use_labels():
    x = np.arange(1000,dtype=float)[None,:,None]
    np.testing.assert_allclose(features(x),features(x+100))
    with pytest.raises(ValueError): features(np.zeros((1,1000,2)))


def test_safe_multiclass_forest_matches_sklearn_and_rejects_corruption():
    rng=np.random.default_rng(4); x=rng.normal(size=(100,4)); y=np.arange(100)%5
    model=fit(x,y)
    reference=RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=1).fit(x,y)
    np.testing.assert_allclose(probabilities(model,x),reference.predict_proba(x),atol=1e-14)
    model['trees'][0]['probabilities'][0][0]=-1
    with pytest.raises(ValueError): probabilities(model,x)


def test_abstention_is_not_silently_removed_from_accuracy():
    rows=[{'label':0},{'label':1}]
    p=np.array([[.6,.1,.1,.1,.1],[.1,.9,0,0,0]])
    result=metrics(rows,p,.8)
    assert result['coverage']==.5
    assert result['selective_accuracy']==1
    assert result['accuracy_counting_abstention_wrong']==.5


def runtime_model():
    from arc.activity import NAMES
    model = dict(schema_version=1,task='public_activity',classes=CLASSES,feature_names=NAMES,
                 trees=[dict(left=[-1],right=[-1],feature=[-2],threshold=[-2],probabilities=[[.2]*5])])
    model.update(input_signature={'sample_rate_hz':2000,'channels':['submental'],'units':['uV'],
                                 'signal_chain':{'source':'fixture'}},
                 confidence_threshold=.8,synthetic_only=True,encoder={'kind':'handcrafted'},
                 splits={'train':['p1'],'validation':['p2'],'test':['p3']},dataset_digest='a'*64)
    return model


def test_complex_signal_and_features_are_rejected_without_discarding_components():
    from arc.activity import CompiledForest
    with pytest.raises(ValueError, match='real-valued'):
        features(np.ones((1, 1000, 1), dtype=complex) * (1 + 2j))
    with pytest.raises(ValueError, match='real-valued'):
        CompiledForest(runtime_model()).probabilities(np.ones((1, 4), dtype=complex) * (1 + 2j))


@pytest.mark.parametrize('field,value', [('confidence_threshold',float('nan')),('confidence_threshold',-1),
                                       ('synthetic_only',1),('encoder',{'kind':'unverified'}),
                                       ('dataset_digest','changed')])
def test_runtime_contract_rejects_malformed_metadata(field,value):
    from arc.activity import validate
    model=runtime_model(); model[field]=value
    with pytest.raises(ValueError): validate(model,runtime=True)


def test_runtime_contract_required_and_decisions_do_not_overlap(tmp_path):
    from arc.activity import validate
    model=runtime_model(); del model['confidence_threshold']
    with pytest.raises(ValueError): validate(model,runtime=True)
    rows=[r for _, rs in window_batches(recording(tmp_path/'session',[0]*2000),True) for r in rs]
    assert rows[0]['start_s']==0 and rows[0]['end_s']==.5
    assert rows[0]['decision_start_s']==.5 and rows[0]['decision_end_s']==.6
    assert all(a['decision_end_s'] <= b['decision_start_s']+1e-9 for a,b in zip(rows,rows[1:]))


def test_wrong_annotation_ontology_is_rejected(tmp_path):
    s=recording(tmp_path/'session',[0]*1000)
    s.metadata['public_activity']['ontology']['0']='rest'
    with pytest.raises(ValueError,match='ontology'): list(window_batches(s,True))


def test_coverage_reports_excluded_windows():
    rows=[{'label':0},{'label':1}]
    p=np.array([[.6,.1,.1,.1,.1],[.1,.9,0,0,0]])
    result=metrics(rows,p,.8,exclusions={'mixed_label_window':2,'flatline':1})
    assert result['coverage_among_eligible_windows']==.5
    assert result['eligible_fraction']==.4
    assert result['accepted_fraction_all_windows']==.2
    assert result['total_windows']==5


def test_probability_validation_covers_every_class_and_numeric_range():
    model=runtime_model()
    node=model['trees'][0]['probabilities'][0]
    node[:]=[0,1.000001,0,0,0]
    with pytest.raises(ValueError,match='probabilities'): probabilities(model,np.zeros((1,4)))
    model=runtime_model()
    with pytest.raises(ValueError,match='numeric range'): probabilities(model,np.full((1,4),1e100))


def test_transfer_evaluation_requires_matching_encoder_provenance():
    from arc.activity import _check_transform
    model=runtime_model()
    with pytest.raises(ValueError,match='exact feature'): _check_transform(model,lambda x: features(x))
    model['encoder']={'kind':'tinymyo_frozen','checkpoint_sha256':'a'*64}
    with pytest.raises(ValueError,match='provenance'): _check_transform(model,features)


def test_unobserved_exclusions_are_not_reported_as_full_coverage():
    result=metrics([{'label':0}],np.array([[1,0,0,0,0]]),.8)
    assert result['coverage_among_eligible_windows']==1
    assert result['accepted_fraction_all_windows'] is None


def test_public_training_split_guard_and_runtime_roundtrip(tmp_path):
    from arc.activity import train, evaluate, predict
    sessions=[recording(tmp_path/p,np.repeat(np.arange(5),1000),p) for p in ('p1','p2','p3')]
    splits={'train':['p1'],'validation':['p2'],'test':['p3']}
    with pytest.raises(ValueError,match='leakage'):
        train(sessions,dict(splits,test=['p1']),tmp_path/'leaked')
    assert not (tmp_path/'leaked').exists()
    model=train(sessions,splits,tmp_path/'run')
    report=evaluate(sessions,model)
    assert report['eligible_windows']==5 and report['total_windows']==21
    assert report['exclusions']=={'mixed_label_window':16}
    assert list(report['participants'])==['p3']
    rows=list(predict(sessions[-1],model))
    assert len(rows)==20  # Final feature window has no recorded forward decision interval.
    assert rows[-1]["decision_end_s"] == sessions[-1].duration_s
    assert all(r['class_label']!='tongue_palate_press' for r in rows)
    model['synthetic_only']=False
    with pytest.raises(ValueError,match='source/montage'):
        evaluate(sessions,model)


def test_compiled_forest_parity_and_immutable_snapshot():
    from arc.activity import CompiledForest
    rng = np.random.default_rng(5)
    x = rng.normal(size=(50, 4))
    model = fit(x, np.arange(50) % 5)
    forest = CompiledForest(model)
    expected = probabilities(model, x)
    np.testing.assert_array_equal(forest.probabilities(x), expected)
    model['trees'][0]['probabilities'][0][0] = -1
    model['feature_names'] = [*model['feature_names'], 'changed']
    np.testing.assert_array_equal(forest.probabilities(x), expected)
    with pytest.raises(ValueError): CompiledForest(model)
    with pytest.raises(ValueError): forest._trees[0][0].setflags(write=True)
    with pytest.raises(ValueError): forest.probabilities(np.zeros((1, 5)))
    with pytest.raises(ValueError): forest.probabilities(np.full((1, 4), np.nan))
    with pytest.raises(ValueError): forest.probabilities(np.full((1, 4), 1e100))
    assert forest.probabilities(np.empty((0, 4))).shape == (0, 5)


def test_extended_runtime_uses_exact_feature_contract(tmp_path):
    import copy
    from arc import activity, activity_features
    model = runtime_model()
    model.update(feature_names=activity_features.NAMES, encoder=copy.deepcopy(activity_features.PROVENANCE),
                 confidence_threshold=0.)
    activity.validate(model, runtime=True)
    activity._check_transform(model, activity_features.features)
    with pytest.raises(ValueError, match='exact feature'):
        activity._check_transform(model, activity.features)
    rows = list(activity.predict(recording(tmp_path/'extended', [0]*2000), model))
    assert len(rows) == 5 and all(r['valid'] for r in rows)
    model['encoder']['version'] = 'different-transform'
    with pytest.raises(ValueError, match='contract changed'):
        activity.validate(model, runtime=True)


def test_unknown_activity_algorithm_rejected():
    from arc.activity import validate
    model = runtime_model(); model['algorithm'] = 'unverified'
    with pytest.raises(ValueError, match='unsupported activity algorithm'):
        validate(model, runtime=True)


def test_compiler_rejects_nonobject_model():
    from arc.activity import compile_model
    with pytest.raises(ValueError, match='object'):
        compile_model([])


def test_evaluate_dispatches_extended_features_by_default(tmp_path):
    from arc import activity, activity_features
    from arc.dataset import dataset_identity
    sessions = [recording(tmp_path/p, [0]*2000, p) for p in ['p1','p2','p3']]
    model = runtime_model()
    model.update(feature_names=activity_features.NAMES, encoder=activity_features.PROVENANCE,
                 dataset_digest=dataset_identity(sessions), confidence_threshold=0.)
    assert activity.evaluate(sessions, model)['windows'] == 6


def test_offline_predictions_do_not_claim_unrecorded_future(tmp_path):
    from arc.activity import predict
    session = recording(tmp_path/'bounded', [0]*2050)
    model = runtime_model(); model['confidence_threshold'] = 0.
    rows = list(predict(session, model))
    assert all(r['decision_start_s'] < r['decision_end_s'] <= session.duration_s for r in rows)
    exact = recording(tmp_path/'exact', [0]*2000)
    assert all(r['decision_start_s'] < exact.duration_s for r in predict(exact, model))


def test_forward_label_model_cannot_use_old_window_evaluation():
    from arc.activity import evaluate
    from arc.swallow_events import PROTOCOL
    model = runtime_model(); model['label_target'] = dict(PROTOCOL)
    with pytest.raises(ValueError, match='evaluate-swallows'):
        evaluate([], model)


def test_swallow_evaluation_requires_frozen_decision_profile(tmp_path, capsys):
    import json
    from arc.cli import main
    path = tmp_path/'model.json'; path.write_text(json.dumps(runtime_model()))
    assert main(['evaluate-swallows','unused-manifest','--model',str(path),'--output',str(tmp_path/'report.json')]) == 2
    assert 'frozen swallow decision' in capsys.readouterr().err
    assert not (tmp_path/'report.json').exists()
