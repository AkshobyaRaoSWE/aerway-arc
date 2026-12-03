import importlib.util
from pathlib import Path

import numpy as np
import pytest

from arc.activity_features import NAMES
from arc.dataset import fingerprint

spec = importlib.util.spec_from_file_location('export_activity_winner', Path(__file__).resolve().parents[1] / 'scripts/export_activity_winner.py')
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


def cache(tmp_path, **changes):
    data = dict(X=np.ones((2, len(NAMES))), y=np.array([0, 1]), participant_ids=np.array(['a', 'a']),
                session_ids=np.array(['session', 'session']), start_s=np.array([0., .1]), end_s=np.array([.5, .6]))
    data.update(changes)
    path = tmp_path / 'features.npz'
    np.savez_compressed(path, **data)
    eligibility = dict(windows=2, window_identity_digest=fingerprint([('session', 0., .5, 0), ('session', .1, .6, 1)]))
    return path, eligibility


def test_cached_windows_preserve_frozen_order_and_identity(tmp_path):
    path, eligibility = cache(tmp_path)
    X, y, rows = exporter.load_cache(path, ['a'], eligibility)
    assert X.shape == (2, len(NAMES)) and y.tolist() == [0, 1]
    assert rows[1] == dict(participant_id='a', session_id='session', start_s=.1, end_s=.6, label=1)


@pytest.mark.parametrize('changes', [dict(X=np.full((2, len(NAMES)), np.nan)),
    dict(X=np.ones((2, len(NAMES)), dtype=complex)), dict(y=np.array([0, 6])),
    dict(participant_ids=np.array(['a', 'test-person'])), dict(start_s=np.array([0., .2])),
    dict(y=np.array([1, 0])), dict(session_ids=np.array(['session', 'other']))])
def test_changed_invalid_or_cross_partition_cache_rejected(tmp_path, changes):
    path, eligibility = cache(tmp_path, **changes)
    with pytest.raises(ValueError):
        exporter.load_cache(path, ['a'], eligibility)


def test_report_parity_covers_threshold_confusion_and_participants():
    report = dict(confidence_threshold=.5, confusion_matrix=[[1, 0], [0, 2]],
                  participants={'a': {'macro_f1_counting_abstention_missed': .4}})
    exporter.assert_report_matches(report, dict(report, test_status='exploratory_reused_test'))
    for frozen in [dict(report, confidence_threshold=.6), dict(report, confusion_matrix=[[0, 1], [0, 2]]),
                   dict(report, participants={'a': {'macro_f1_counting_abstention_missed': .5}})]:
        with pytest.raises(ValueError):
            exporter.assert_report_matches(report, frozen)


def test_report_parity_tolerates_roundoff_but_rejects_nonfinite_values():
    exporter.assert_report_matches({'score': .4}, {'score': .4 + 1e-14})
    for value in [float('nan'), float('inf'), True, '0.4']:
        with pytest.raises(ValueError):
            exporter.assert_report_matches({'score': .4}, {'score': value})
