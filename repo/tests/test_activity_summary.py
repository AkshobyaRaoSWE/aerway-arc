import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('summarize_activity', Path(__file__).parents[1] / 'scripts/summarize_activity.py')
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_summary_omits_individual_records_and_unknown_fields():
    report = {'windows': 5, 'confidence_threshold': .5, 'participants': {'person-private': {'windows': 5}},
              'sessions': [{'session_id': 'private'}], 'session_id': 'private',
              'sample_session': 'private', 'future_sensitive_field': 'private',
              'per_class': {'source_null': {'precision': .5, 'recall': .2, 'f1': .3,
                                            'support': 5, 'participant_id': 'private'}}}
    exported = summary.aggregate_report(report)
    assert exported == {'windows': 5, 'confidence_threshold': .5, 'per_class': {'source_null': {
        'precision': .5, 'recall': .2, 'f1': .3, 'support': 5}}}
    assert 'private' not in str(exported)


def test_nested_diagnostics_inside_allowed_maps_stay_private():
    exported = summary.aggregate_report({
        'exclusions': {'invalid_annotation': 3, 'participants': {'private-id': 1}},
        'packages': {'torch': '2.15.0', 'session_id': 'private-id'},
        'windows': {'participant_id': 'private-id'}})
    assert exported == {'exclusions': {'invalid_annotation': 3}, 'packages': {'torch': '2.15.0'}}
