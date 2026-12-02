import csv
import io

import numpy as np
import pytest
from scipy.io import savemat

from arc.kords import CLASSES, COLUMNS, clip_features, clip_windows, load_manifest, metrics


@pytest.fixture
def row():
    return dict(clip_id="HSD001_S1_Fluid_CLIP0001", participant_id="HSD001", session_id="HSD001_S1", activity="Fluid",
                sampling_frequency_hz="20000", n_samples="40001", n_columns="3",
                relative_path="Processed_2s_Clips/HSD001_S1/Fluid/HSD001_S1_Fluid_CLIP0001.mat")


def mat(row, compressed=False, **changes):
    x=np.zeros((40001,3));x[:,1]=np.sin(np.arange(40001)*2*np.pi*100/20000)
    data=dict(data=x,sampling_frequency_hz=20000.,column_names=np.array(COLUMNS,dtype=object),
              participant_id=row['participant_id'],session_id=row['session_id'],activity=row['activity'])
    data.update(changes);b=io.BytesIO();savemat(b,data,do_compression=compressed);return b.getvalue()


def test_clip_geometry_and_channel_selection(row):
    raw=mat(row);a=clip_windows(raw,row)
    assert a.shape==(4,1000,1)
    altered=np.zeros((40001,3));altered[:,1]=np.sin(np.arange(40001)*2*np.pi*100/20000)
    altered[:,0]=100000;altered[:,2]=-100000
    np.testing.assert_array_equal(a,clip_windows(mat(row,data=altered),row))
    result=clip_features(a)
    assert result.shape==(4,) and np.isfinite(result).all()
    assert .69 < result[0] < .72


@pytest.mark.parametrize('changes',[{'participant_id':'HSD002'},{'activity':'Cough'},
    {'sampling_frequency_hz':2000.},{'column_names':np.array(COLUMNS[::-1],dtype=object)},
    {'data':np.zeros((40001,3))},{'data':np.ones((40000,3))},{'data':np.full((40001,3),np.nan)}])
def test_wrong_montage_identity_geometry_and_quality_rejected(row,changes):
    with pytest.raises(ValueError):clip_windows(mat(row,**changes),row)


def test_manifest_preserves_clip_label_and_rejects_leakable_paths(tmp_path,row):
    path=tmp_path/'manifest.csv'
    def write(rows):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
    write([row]);assert load_manifest(path)[0]['activity']=='Fluid'
    write([row,row])
    with pytest.raises(ValueError,match='duplicate'):load_manifest(path)
    bad=dict(row,relative_path='../../private.mat');write([bad])
    with pytest.raises(ValueError,match='path'):load_manifest(path)
    bad=dict(row,participant_id='HSD002');write([bad])
    with pytest.raises(ValueError,match='session'):load_manifest(path)


def test_clip_metrics_keep_all_classes_and_uncalibrated_status():
    r=metrics(np.arange(5),np.eye(5))
    assert r['accuracy']==1 and r['macro_f1']==1
    assert list(r['per_class'])==CLASSES
    assert r['confidence_status'].startswith('uncalibrated')


def test_complex_clip_features_rejected_without_discarding_imaginary_signal():
    with pytest.raises(ValueError, match='real-valued'):
        clip_features(np.ones((4, 1000, 1), dtype=complex) * (1 + 2j))


def test_public_summary_omits_individual_identifiers_and_raw_content():
    import json
    from arc.kords import public_summary
    protocol_keys = ('source','license','archive_sha256','manifest_sha256','seed','classes','label_scope','source_units',
                     'input','transform','features','output_available_after_s','model','model_selection','limitations')
    protocol={key: None for key in protocol_keys};protocol['participant_id']='PRIVATE_PERSON'
    result=metrics(np.arange(5),np.eye(5))
    result.update(participant_macro_f1_mean=1.,participant_macro_f1_95pct_bootstrap_interval=[1.,1.],
                  uncertainty_scope='fixture',prediction_seconds=.1,milliseconds_per_clip=20.,
                  participant_ids=['PRIVATE_PERSON'],per_participant={'PRIVATE_PERSON':{}},raw_waveform=[12345])
    timing=dict(feature_extraction_seconds=1.,fit_seconds=1.,scope='fixture',model_exported=False,hostname='PRIVATE_HOST')
    report=public_summary(protocol,{'validation':result,'test':result},timing,{'train':24,'validation':7,'test':7})
    serialized=json.dumps(report)
    assert 'PRIVATE' not in serialized and 'raw_waveform' not in serialized and 'per_participant' not in serialized
    assert report['results']['test']['accuracy']==1.


def test_invalid_mat_dimensions_rejected_before_array_loading(row, monkeypatch):
    import arc.kords as kords
    raw = mat(row, compressed=True, data=np.zeros((400000, 3)))
    assert len(raw) < 100_000
    def forbidden_load(*args, **kwargs):
        pytest.fail("invalid array dimensions reached allocation")
    monkeypatch.setattr(kords, 'loadmat', forbidden_load)
    with pytest.raises(ValueError, match="dimensions"):
        clip_windows(raw, row)


def test_oversized_mat_metadata_rejected_before_array_loading(row, monkeypatch):
    import arc.kords as kords
    raw = mat(row, participant_id=np.zeros((1, 1000)))
    def forbidden_load(*args, **kwargs):
        pytest.fail("oversized metadata reached allocation")
    monkeypatch.setattr(kords, 'loadmat', forbidden_load)
    with pytest.raises(ValueError, match="metadata"):
        clip_windows(raw, row)
