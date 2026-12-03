"""Numeric JSON deployment for the five-class activity histogram booster.

No pickle, sklearn objects, or executable model content is loaded at inference.
Only numeric splits are supported; nonfinite signal features are rejected.
"""
from __future__ import annotations

import math

import numpy as np

CLASSES = ['source_null', 'swallow_preparation', 'swallow_reflex', 'cough', 'speech']
INFINITY = 'positive_infinity'
FIELDS = ('value', 'feature', 'threshold', 'missing_go_to_left', 'left', 'right', 'is_leaf')


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate(model):
    """Validate the JSON inference core; application metadata is checked upstream."""
    if (not isinstance(model, dict) or type(model.get('schema_version')) is not int
            or model['schema_version'] != 1 or model.get('task') != 'public_activity'
            or model.get('algorithm') != 'hist_gradient_boosting' or model.get('classes') != CLASSES):
        raise ValueError('unsupported activity boosting model')
    names = model.get('feature_names')
    if (not isinstance(names, list) or not 1 <= len(names) <= 4096
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError('invalid boosting feature contract')
    baseline = model.get('baseline_prediction')
    if not isinstance(baseline, list) or len(baseline) != 5 or not all(map(_number, baseline)):
        raise ValueError('invalid boosting baseline logits')
    iterations = model.get('iterations')
    if not isinstance(iterations, list) or not 1 <= len(iterations) <= 1000:
        raise ValueError('invalid boosting iterations')
    total_nodes = 0
    bounds = np.abs(np.asarray(baseline, dtype=float))
    for iteration in iterations:
        if not isinstance(iteration, list) or len(iteration) != 5:
            raise ValueError('each boosting iteration must contain five class trees')
        for class_id, tree in enumerate(iteration):
            if not isinstance(tree, dict) or any(not isinstance(tree.get(key), list) for key in FIELDS):
                raise ValueError('invalid boosting node arrays')
            size = len(tree['value'])
            total_nodes += size
            if (not 1 <= size <= 100000 or total_nodes > 1000000
                    or any(len(tree[key]) != size for key in FIELDS)):
                raise ValueError('invalid boosting tree size')
            parents = np.zeros(size, dtype=np.int64)
            leaf_values = []
            for i in range(size):
                value, feature, threshold, missing, left, right, leaf = (tree[key][i] for key in FIELDS)
                if (not _number(value) or type(feature) is not int or type(left) is not int
                        or type(right) is not int or type(missing) is not bool or type(leaf) is not bool):
                    raise ValueError('invalid boosting node types')
                if leaf:
                    if feature != 0 or left != 0 or right != 0 or not _number(threshold) or threshold != 0 or missing:
                        raise ValueError('invalid boosting leaf')
                    leaf_values.append(abs(value))
                else:
                    if not 0 <= feature < len(names) or not i < left < size or not i < right < size or left == right:
                        raise ValueError('invalid boosting children, cycle or feature index')
                    if threshold != INFINITY and not _number(threshold):
                        raise ValueError('invalid boosting split threshold')
                    if threshold == INFINITY and missing:
                        raise ValueError('missing-only split must send missing values right')
                    parents[left] += 1
                    parents[right] += 1
            if parents[0] != 0 or np.any(parents[1:] != 1):
                raise ValueError('boosting tree has shared or unreachable nodes')
            with np.errstate(over='ignore'):
                bounds[class_id] += max(leaf_values)
    if not np.isfinite(bounds).all() or np.any(bounds > np.finfo(float).max / 4):
        raise ValueError('boosting logits exceed numeric range')
    return model


def export_model(fitted, feature_names):
    """Export a fitted sklearn 1.9.0 numeric multiclass model without refitting."""
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn._loss.loss import HalfMultinomialLoss

    if sklearn.__version__ != '1.9.0':
        raise ValueError('boosting exporter requires verified sklearn 1.9.0 internals')
    if (not isinstance(fitted, HistGradientBoostingClassifier) or not hasattr(fitted, '_predictors')
            or not isinstance(fitted._loss, HalfMultinomialLoss)
            or fitted.classes_.tolist() != list(range(5)) or fitted.n_trees_per_iteration_ != 5):
        raise ValueError('fitted five-class histogram activity model required')
    if (fitted._preprocessor is not None
            or (fitted.is_categorical_ is not None and np.any(fitted.is_categorical_))):
        raise ValueError('categorical or preprocessed boosters are unsupported')
    if len(feature_names) != fitted.n_features_in_:
        raise ValueError('boosting feature names differ from fitted input')
    iterations = []
    for predictors in fitted._predictors:
        trees = []
        for predictor in predictors:
            nodes = predictor.nodes
            if np.any(nodes['is_categorical']):
                raise ValueError('categorical boosting nodes are unsupported')
            leaf = nodes['is_leaf'].astype(bool)
            threshold = []
            for is_leaf, value in zip(leaf, nodes['num_threshold']):
                if is_leaf:
                    threshold.append(0.0)
                elif value == np.inf:
                    threshold.append(INFINITY)
                else:
                    threshold.append(float(value))
            trees.append(dict(value=nodes['value'].tolist(),
                feature=np.where(leaf, 0, nodes['feature_idx']).tolist(), threshold=threshold,
                missing_go_to_left=np.where(leaf, False, nodes['missing_go_to_left']).astype(bool).tolist(),
                left=np.where(leaf, 0, nodes['left']).tolist(), right=np.where(leaf, 0, nodes['right']).tolist(),
                is_leaf=leaf.tolist()))
        iterations.append(trees)
    baseline = np.asarray(fitted._baseline_prediction)
    if baseline.shape != (1, 5):
        raise ValueError('unexpected boosting baseline shape')
    model = dict(schema_version=1, task='public_activity', algorithm='hist_gradient_boosting',
                 classes=list(CLASSES), feature_names=list(feature_names),
                 baseline_prediction=baseline[0].tolist(), iterations=iterations,
                 exporter_sklearn_version=sklearn.__version__, probability_calibration='uncalibrated_boosted_logits')
    return validate(model)


def _immutable(values, dtype):
    array = np.asarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)


class CompiledBoosting:
    """Validated immutable model snapshot with float64 sklearn split semantics."""

    def __init__(self, model):
        validate(model)
        self._feature_count = len(model['feature_names'])
        self._baseline = _immutable(model['baseline_prediction'], np.float64)
        self._iterations = tuple(tuple((
            _immutable(tree['value'], np.float64),
            _immutable(tree['feature'], np.int64),
            _immutable([np.inf if v == INFINITY else v for v in tree['threshold']], np.float64),
            _immutable(tree['left'], np.int64), _immutable(tree['right'], np.int64),
            _immutable(tree['is_leaf'], bool),
        ) for tree in iteration) for iteration in model['iterations'])

    def probabilities(self, X):
        if np.iscomplexobj(X):
            raise ValueError('real-valued boosting features required')
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self._feature_count or not np.isfinite(x).all():
            raise ValueError('finite boosting features must match model contract')
        raw = np.broadcast_to(self._baseline, (len(x), 5)).copy()
        for iteration in self._iterations:
            for class_id, (values, feature, threshold, left, right, leaf) in enumerate(iteration):
                node = np.zeros(len(x), dtype=np.int64)
                active = np.flatnonzero(~leaf[node])
                while len(active):
                    current = node[active]
                    node[active] = np.where(x[active, feature[current]] <= threshold[current],
                                            left[current], right[current])
                    active = active[~leaf[node[active]]]
                raw[:, class_id] += values[node]
        raw -= raw.max(axis=1, keepdims=True)
        np.exp(raw, out=raw)
        raw /= raw.sum(axis=1, keepdims=True)
        return raw
