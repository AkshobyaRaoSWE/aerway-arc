import hashlib

import numpy as np
import pytest

from arc.public_emg import import_recording, import_ucl_archive, parse_ucl_csv
from arc.session import Session


def test_source_labels_are_preserved_and_never_become_hold_labels(tmp_path):
    raw = b"0.001,2,3,4,5,0\n0.002,2,3,4,5,2\nnan,2,3,4,5,4\n"
    result = import_recording(raw, "sEMG_of_Swallow_Cough_and_Speech/Raw/P2_S3/01_speech.csv", tmp_path / "record", "a" * 64)
    session = Session(tmp_path / "record")
    x, valid = session.read("emg", 0, .0015)
    np.testing.assert_allclose(x[:2, 0], [1, 2])
    assert valid.tolist() == [True, True, False]
    y, labelled = session.read("source_activity", 0, .0015)
    assert y[:, 0].tolist() == [0, 2, 4] and labelled.all()
    assert session.labels == [] and session.metadata["synthetic"] is False
    assert session.metadata["participant_id"] == "ucl-person-02"
    assert session.metadata["public_activity"]["source_null_is_rest"] is False
    assert session.metadata["public_activity"]["pressure_hold_labels"] is False
    assert "reference_alignment" not in session.metadata["acquisition_config"]
    assert result["source_sha256"] == hashlib.sha256(raw).hexdigest()


def test_five_column_baseline_is_unlabelled_not_rest(tmp_path):
    raw = b"0.001,2,3,4,5\n0.002,2,3,4,5\n"
    import_recording(raw, "sEMG_of_Swallow_Cough_and_Speech/Raw/P1_S1/00_baseline.csv", tmp_path / "record", "b" * 64)
    session = Session(tmp_path / "record")
    y, labelled = session.read("source_activity", 0, .001)
    assert np.isnan(y).all() and not labelled.any()
    assert session.read("emg", 0, .001)[1].all()


@pytest.mark.parametrize("raw", [b"", b"x,2,3,4,5,0\n", b"1,2,3,4\n", b"1,2,3,4,5,6\n", b"1,2,3,4,5,1.5\n", b"1,2,3,4,5,0\n1,2,3\n"])
def test_invalid_csv_rejected(raw):
    with pytest.raises(ValueError): parse_ucl_csv(raw)


def test_unknown_label_is_invalid_without_destroying_signal():
    x, labels, valid, labelled = parse_ucl_csv(b"1,2,3,4,5,nan\n")
    assert valid.all() and not labelled.any() and np.isnan(labels).all()


def test_processed_or_traversal_source_rejected(tmp_path):
    for name in ["sEMG_of_Swallow_Cough_and_Speech/Processed/P1_S1/01.csv", "sEMG_of_Swallow_Cough_and_Speech/Raw/P1_S1/../../01.csv"]:
        with pytest.raises(ValueError): import_recording(b"1,2,3,4,5,0\n", name, tmp_path / "bad", "a" * 64)
    assert not (tmp_path / "bad").exists()


def test_changed_archive_rejected_before_writes(tmp_path):
    archive = tmp_path / "fake.zip"
    archive.write_bytes(b"not original archive")
    with pytest.raises(ValueError, match="MD5"):
        import_ucl_archive(archive, tmp_path / "import")
    assert not (tmp_path / "import").exists()


@pytest.mark.parametrize("gap", [b"\n", b" \t\n", b"\r\n"])
def test_blank_source_rows_cannot_compress_sample_clock(gap):
    raw = b"1,2,3,4,5,0\n" + gap + b"2,2,3,4,5,2\n"
    with pytest.raises(ValueError, match="blank"):
        parse_ucl_csv(raw)
