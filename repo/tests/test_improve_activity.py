import json
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from arc import activity
from arc.dataset import fingerprint
spec = importlib.util.spec_from_file_location('improve_activity', Path(__file__).resolve().parents[1] / 'scripts/improve_activity.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_original_threshold_policy_abstention_and_low_threshold_tie():
    y = np.array([0, 1])
    assert runner.choose_threshold(y, np.array([[.9, .1], [.9, .1]])) == 1.000001
    assert runner.choose_threshold(y, np.eye(2)) == 0
    p = np.array([[.9, .1], [.6, .4]])
    assert runner.choose_threshold(y, p) == .61


def test_winner_uses_primary_metric_then_coverage_then_frozen_order():
    reports = {name: {runner.METRIC: .2, 'coverage': .3} for name in runner.CANDIDATES}
    assert runner.select_winner(reports) == 'baseline_rf4'
    reports['rich_rf']['coverage'] = .4
    assert runner.select_winner(reports) == 'rich_rf'
    reports['rich_extra_trees'][runner.METRIC] = .21
    assert runner.select_winner(reports) == 'rich_extra_trees'


def test_inventory_never_opens_signal_arrays(tmp_path, monkeypatch):
    splits = {'train': ['a'], 'validation': ['b'], 'test': ['c']}
    folders = []
    for person in 'abc':
        folder = tmp_path / person; folder.mkdir(); folders.append(person)
        (folder / 'session.json').write_text(json.dumps({'metadata': {'participant_id': person, 'session_id': person}}))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'schema_version': 1, 'sessions': folders}))
    def forbidden_session(*args, **kwargs):
        pytest.fail('Session opened before partition-specific collection')
    monkeypatch.setattr(runner, 'Session', forbidden_session)
    parts, digest = runner.inventory(manifest, splits)
    assert parts['test'] == [tmp_path / 'c'] and len(digest) == 64


def test_protocol_rejects_changed_splits_features_or_candidate_parameters():
    splits = {'train': ['a'], 'validation': ['b'], 'test': ['c']}
    protocol = dict(schema_version=1, seed=42, splits=splits, candidates=runner.CANDIDATES,
        selection_metric=runner.METRIC, threshold_policy=runner.POLICY, test_status='exploratory_reused_test',
        feature_names=['x'], candidate_parameters=runner.PARAMETERS, dataset_digest='digest',
        splits_digest=fingerprint(splits), feature_provenance={'version': 'v1'},
        tie_break='coverage then fixed candidate order', feature_source_sha256=runner.feature_source_digest())
    runner.validate_protocol(protocol, splits, 'digest', ['x'], {'version': 'v1'})
    for key in ['splits_digest', 'feature_names', 'candidate_parameters', 'tie_break', 'feature_source_sha256']:
        with pytest.raises(ValueError, match=key):
            runner.validate_protocol(dict(protocol, **{key: None}), splits, 'digest', ['x'], {'version': 'v1'})


def test_exported_forest_matches_sklearn_probabilities():
    from sklearn.ensemble import ExtraTreesClassifier
    x = np.arange(100, dtype=float).reshape(20, 5)
    y = np.arange(20) % 5
    forest = ExtraTreesClassifier(n_estimators=3, max_depth=4, random_state=42).fit(x, y)
    exported = runner.export_forest(forest, [f'f{i}' for i in range(5)])
    np.testing.assert_allclose(activity.probabilities(exported, x), forest.predict_proba(x), atol=1e-14)


def test_report_keeps_abstentions_as_misses_and_participant_metrics():
    rows = [{'participant_id': 'a', 'label': i} for i in range(5)]
    result = runner.report(rows, np.eye(5), 1.000001, {})
    assert result[runner.METRIC] == 0 and result['ungated_macro_f1'] == 1
    assert result['participants']['a'][runner.METRIC] == 0
