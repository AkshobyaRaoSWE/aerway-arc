import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arc.dataset import fingerprint

spec = importlib.util.spec_from_file_location('improve_swallow_events',
    Path(__file__).resolve().parents[1] / 'scripts/improve_swallow_events.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def reports():
    return {name: [dict(threshold=t, mean_participant_f1=.2, false_positives_per_minute=1.)
                   for t in runner.THRESHOLDS] for name in runner.CANDIDATES}


def test_fixed_selection_metric_then_alarm_rate_threshold_candidate_order():
    values = reports()
    name, threshold, _ = runner.select_winner(values)
    assert (name, threshold) == ('original_hgb', .95)
    values['forward_bin_hgb'][0]['false_positives_per_minute'] = .9
    assert runner.select_winner(values)[:2] == ('forward_bin_hgb', .05)
    values['original_hgb'][3]['mean_participant_f1'] = .21
    assert runner.select_winner(values)[:2] == ('original_hgb', .2)


@pytest.mark.parametrize('change', ['missing_candidate', 'missing_threshold', 'wrong_threshold', 'nan', 'boolean'])
def test_incomplete_or_invalid_selection_rejected(change):
    values = reports()
    if change == 'missing_candidate': del values['original_hgb']
    elif change == 'missing_threshold': values['original_hgb'].pop()
    elif change == 'wrong_threshold': values['original_hgb'][0]['threshold'] = .4
    elif change == 'nan': values['original_hgb'][0]['mean_participant_f1'] = float('nan')
    else: values['original_hgb'][0]['false_positives_per_minute'] = True
    with pytest.raises(ValueError): runner.select_winner(values)


def test_protocol_freezes_target_threshold_grid_source_and_baseline(monkeypatch):
    monkeypatch.setattr(runner, 'source_hashes', lambda: {'runner': 'frozen'})
    splits = {'train':['a'], 'validation':['b'], 'test':['c']}
    baseline = {'model':'original'}
    protocol = runner.expected_protocol(baseline, 'dataset', splits)
    runner.validate_protocol(protocol, baseline, 'dataset', splits)
    for key in ('supervision','thresholds','candidate_parameters','source_sha256','baseline_model_digest',
                'tie_break','dataset_digest','splits_digest'):
        changed = copy.deepcopy(protocol); changed[key] = None
        with pytest.raises(ValueError, match=key): runner.validate_protocol(changed, baseline, 'dataset', splits)


def test_different_candidate_timelines_rejected(monkeypatch):
    monkeypatch.setattr(runner.swallow_events, 'timelines', lambda sessions, model, **kw: model)
    monkeypatch.setattr(runner.swallow_events, 'event_report', lambda cache, threshold: {'timeline_digest':cache})
    with pytest.raises(ValueError, match='timelines differ'):
        runner.checked_timelines([], {'a':'timeline-a','b':'timeline-b'}, 'validation', 'digest')


@pytest.mark.parametrize('selected_candidate', runner.CANDIDATES)
def test_run_persists_selection_before_test_access_and_uses_shared_timeline(tmp_path, monkeypatch, selected_candidate):
    splits = {'train':['a'], 'validation':['b'], 'test':['c']}
    baseline = dict(algorithm='hist_gradient_boosting', encoder=runner.PROVENANCE,
                    synthetic_only=False, confidence_threshold=.5, dataset_digest='dataset',
                    splits=splits, input_signature={'fixture':True})
    monkeypatch.setattr(runner, 'source_hashes', lambda: {'runner':'frozen'})
    protocol = runner.expected_protocol(baseline, 'dataset', splits)
    for name, value in [('baseline',baseline),('splits',splits),('protocol',protocol)]:
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    output = tmp_path/'run'
    args = SimpleNamespace(baseline_model=tmp_path/'baseline.json', splits=tmp_path/'splits.json',
                           protocol=tmp_path/'protocol.json',manifest='unused',output=output)
    monkeypatch.setattr(runner.activity, 'validate', lambda *args, **kw: None)
    monkeypatch.setattr(runner, 'inventory', lambda *args: ({key:[key] for key in splits},'dataset'))
    calls = []
    def load(paths, model, people):
        partition = paths[0]; calls.append(partition)
        if partition=='test':
            saved = json.loads((output/'winner.json').read_text())
            assert saved['test_accessed_before_selection'] is False
            for candidate, digest in saved['validation_report_digests'].items():
                assert fingerprint(json.loads((output/f'{candidate}-validation.json').read_text())) == digest
        return partition
    monkeypatch.setattr(runner,'load_partition',load)
    X = np.ones((10,len(runner.NAMES))); y = np.arange(10)%5
    monkeypatch.setattr(runner.swallow_events,'collect_forward',lambda sessions,ids:(X,[{'label':int(i)} for i in y],{}))
    class Estimator:
        classes_ = np.arange(5)
        def fit(self, x, labels, sample_weight):
            assert np.array_equal(labels,y) and len(sample_weight)==len(y)
        def predict_proba(self,x): return np.full((len(x),5),.2)
    monkeypatch.setattr(runner,'HistGradientBoostingClassifier',lambda **kw:Estimator())
    monkeypatch.setattr(runner,'export_model',lambda model,names:{'algorithm':'hist_gradient_boosting'})
    monkeypatch.setattr(runner.activity,'compile_model',lambda model:SimpleNamespace(probabilities=Estimator().predict_proba))
    monkeypatch.setattr(runner,'checked_timelines',lambda sessions,models,partition,digest:
                        {name: {'name':name,'partition':partition} for name in models})
    def event_report(cache, threshold, rule='reflex_probability'):
        return dict(threshold=threshold,mean_participant_f1=.4 if cache['name']==selected_candidate else .2,
                    false_positives_per_minute=1.,timeline_digest=cache['partition'],rule=rule)
    monkeypatch.setattr(runner.swallow_events,'event_report',event_report)
    winner=runner.run(args)
    assert calls==['train','validation','test']
    assert winner['candidate']==selected_candidate and winner['threshold']==.95
    deployed=json.loads((output/'winner-model.json').read_text())
    assert deployed['swallow_decision']==dict(rule='reflex_probability',threshold=.95,
        source_target='swallow_reflex',iou_threshold=.3,min_event_duration_s=0,gap_merge_s=0)
    if selected_candidate=='forward_bin_hgb':
        assert deployed['confidence_threshold']==0
        assert deployed['label_target']==runner.swallow_events.PROTOCOL
    else:
        assert deployed['confidence_threshold']==.5
        assert 'label_target' not in deployed
    assert winner['model_digest']==fingerprint(deployed)
    old=json.loads((output/'original-argmax-test.json').read_text())
    new=json.loads((output/'winner-test.json').read_text())
    assert old['timeline_digest']==new['timeline_digest']=='test'
    assert old['rule']=='argmax' and new['rule']=='reflex_probability'
    assert (output/'original_hgb-model.json').exists() and (output/'forward_bin_hgb-model.json').exists()
