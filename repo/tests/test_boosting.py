import copy
import json

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from arc.boosting import CLASSES, INFINITY, CompiledBoosting, export_model, validate


@pytest.fixture(scope='module')
def fitted():
    x = np.random.default_rng(8).normal(size=(200, 3))
    y = np.arange(200) % 5
    x[:, 0] += y / 2
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(max_iter=8, max_leaf_nodes=5, min_samples_leaf=3,
                    early_stopping=False, categorical_features=None, random_state=42).fit(x, y, sample_weight=1 + y)
    return model, x


def core():
    tree = dict(value=[0., 1., -1.], feature=[0, 0, 0], threshold=[.5, 0., 0.],
                missing_go_to_left=[False] * 3, left=[1, 0, 0], right=[2, 0, 0],
                is_leaf=[False, True, True])
    return dict(schema_version=1, task='public_activity', algorithm='hist_gradient_boosting',
                classes=list(CLASSES), feature_names=['emg'], baseline_prediction=[0.] * 5,
                iterations=[[copy.deepcopy(tree) for _ in range(5)]])


def test_sklearn_parity_json_roundtrip_and_boundary_neighbors(fitted):
    model, x = fitted
    exported = export_model(model, ['a', 'b', 'c'])
    exported = json.loads(json.dumps(exported, allow_nan=False))
    probes = [*x]
    for iteration in model._predictors:
        for predictor in iteration:
            for node in predictor.nodes:
                if not node['is_leaf']:
                    for threshold in (np.nextafter(node['num_threshold'], -np.inf),
                                      node['num_threshold'], np.nextafter(node['num_threshold'], np.inf)):
                        probe = np.zeros(3)
                        probe[node['feature_idx']] = threshold
                        probes.append(probe)
    probes = np.asarray(probes)
    compiled = CompiledBoosting(exported)
    with threadpool_limits(limits=1):
        expected = model.predict_proba(probes)
    np.testing.assert_allclose(compiled.probabilities(probes), expected, rtol=0, atol=1e-14)
    assert not np.allclose(exported['baseline_prediction'], 0)
    assert compiled.probabilities(np.empty((0, 3))).shape == (0, 5)


def test_float64_threshold_semantics_are_not_float32():
    model = core()
    for tree in model['iterations'][0][1:]:
        tree['value'] = [0., 0., 0.]
    threshold = model['iterations'][0][0]['threshold'][0]
    p = CompiledBoosting(model).probabilities([[threshold], [np.nextafter(threshold, np.inf)]])
    assert p[0, 0] > p[1, 0]


def test_missing_only_split_exports_as_strict_json_and_scores_finite_inputs():
    x = np.zeros((250, 1))
    x[:50] = np.nan
    y = np.repeat(np.arange(5), 50)
    with threadpool_limits(limits=1):
        model = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=3,
                    early_stopping=False, categorical_features=None, random_state=42).fit(x, y)
    exported = export_model(model, ['emg'])
    assert any(INFINITY in tree['threshold'] for iteration in exported['iterations'] for tree in iteration)
    json.dumps(exported, allow_nan=False)
    probes = np.array([[-1e200], [0], [1e200]])
    with threadpool_limits(limits=1):
        expected = model.predict_proba(probes)
    np.testing.assert_allclose(CompiledBoosting(exported).probabilities(probes), expected, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match='finite'):
        CompiledBoosting(exported).probabilities([[np.nan]])


def test_compiled_snapshot_is_immutable():
    model = core()
    compiled = CompiledBoosting(model)
    expected = compiled.probabilities([[1.]])
    model['baseline_prediction'][0] = 500
    model['iterations'][0][0]['value'][2] = 500
    model['feature_names'].append('changed')
    np.testing.assert_array_equal(compiled.probabilities([[1.]]), expected)
    with pytest.raises(ValueError):
        compiled._baseline.setflags(write=True)
    for array in compiled._iterations[0][0]:
        with pytest.raises(ValueError):
            array.setflags(write=True)


@pytest.mark.parametrize('key,value', [
    ('left', [0, 0, 0]), ('right', [99, 0, 0]), ('right', [1, 0, 0]),
    ('feature', [1, 0, 0]), ('feature', [0.5, 0, 0]), ('feature', [True, 0, 0]),
    ('value', [0., float('nan'), 0.]), ('value', [0., float('inf'), 0.]),
    ('value', [0., 10 ** 1000, 0.]),
    ('threshold', [float('inf'), 0., 0.]), ('threshold', ['unexpected', 0., 0.]),
    ('threshold', [.5, 1., 0.]), ('missing_go_to_left', [1, False, False]),
    ('is_leaf', [0, True, True]), ('left', [1, 1, 0]), ('value', [0., 1.]),
])
def test_corrupt_trees_rejected(key, value):
    model = core()
    model['iterations'][0][0][key] = value
    with pytest.raises(ValueError):
        validate(model)


def test_unreachable_nodes_and_invalid_baseline_rejected():
    model = core()
    tree = model['iterations'][0][0]
    for key in tree:
        tree[key].append(tree[key][-1])
    with pytest.raises(ValueError, match='unreachable'):
        validate(model)
    model = core()
    model['baseline_prediction'][0] = float('nan')
    with pytest.raises(ValueError):
        validate(model)
    model['baseline_prediction'][0] = 1e308
    with pytest.raises(ValueError, match='numeric range'):
        validate(model)
    model['baseline_prediction'][0] = 10 ** 1000
    with pytest.raises(ValueError, match='baseline'):
        validate(model)


@pytest.mark.parametrize('x', [[[np.nan]], [[np.inf]], [[1 + 1j]], [[0., 1.]], [0.]])
def test_invalid_input_rejected(x):
    with pytest.raises(ValueError):
        CompiledBoosting(core()).probabilities(x)


def test_export_rejects_changed_feature_contract_and_categorical_preprocessing(fitted):
    model, _ = fitted
    with pytest.raises(ValueError, match='feature names'):
        export_model(model, ['wrong'])
    changed = copy.deepcopy(model)
    changed._preprocessor = object()
    with pytest.raises(ValueError, match='preprocessed'):
        export_model(changed, ['a', 'b', 'c'])
    changed = copy.deepcopy(model)
    changed._predictors[0][0].nodes['is_categorical'][0] = 1
    with pytest.raises(ValueError, match='categorical'):
        export_model(changed, ['a', 'b', 'c'])
