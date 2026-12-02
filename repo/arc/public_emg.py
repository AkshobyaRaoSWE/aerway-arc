"""Import UCL source activity labels without turning them into pressure-hold truth."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
import zipfile

import numpy as np

from .dataset import write_json
from .session import write_session

SOURCE_URL = "https://rdr.ucl.ac.uk/articles/dataset/sEMG_of_Swallowing_Coughing_and_Speech/24297766"
DOWNLOAD_URL = "https://ndownloader.figshare.com/files/42865813"
SOURCE_MD5 = "596fa1666c8048298b5fc83e0e28b751"
RATE = 2000
ONTOLOGY = {0: "source_null", 1: "swallow_preparation", 2: "swallow_reflex", 3: "cough", 4: "speech"}
MAX_CSV_BYTES = 128 * 1024 * 1024
RAW_MEMBER = re.compile(r"sEMG_of_Swallow_Cough_and_Speech/Raw/P([1-9][0-9]*)_S([1-9][0-9]*)/([^/]+)\.csv\Z")


def parse_ucl_csv(raw):
    """Return native columns and preserved labels; five-column files are unlabelled."""
    if not isinstance(raw, bytes) or not raw or len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV must be nonempty bytes within 128 MiB")
    # Source row index is the sample clock; loadtxt silently skips empty rows.
    if any(not line.strip() for line in io.BytesIO(raw)):
        raise ValueError("blank CSV rows would lose source sample timing")
    try:
        values = np.loadtxt(io.BytesIO(raw), delimiter=",", ndmin=2, comments=None)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("UCL CSV must contain numeric rows with consistent columns") from exc
    if values.shape[0] == 0 or values.shape[1] not in (5, 6):
        raise ValueError("UCL CSV must have five signal columns and optional sixth activity label")
    labels = values[:, 5].copy() if values.shape[1] == 6 else np.full(len(values), np.nan)
    labelled = np.isfinite(labels)
    if np.any(labelled & ~np.isin(labels, list(ONTOLOGY))):
        raise ValueError("unknown or fractional source activity label")
    # Nonfinite source values stay invalid, never interpolated or relabelled.
    return values[:, :5], labels, np.isfinite(values[:, 0]), labelled


def _identity(member):
    match = RAW_MEMBER.fullmatch(member)
    if not match:
        raise ValueError("expected a raw UCL participant/session CSV member")
    participant, visit, stem = match.groups()
    if not 1 <= int(participant) <= 11 or not 1 <= int(visit) <= 4:
        raise ValueError("participant/visit outside documented UCL cohort")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", stem):
        raise ValueError("unsupported recording filename")
    return int(participant), int(visit), stem


def import_recording(raw, member, destination, archive_sha256):
    """Pack one raw CSV. The source archive remains the unmodified primary record."""
    participant, visit, stem = _identity(member)
    signals, labels, valid, labelled = parse_ucl_csv(raw)
    csv_sha = hashlib.sha256(raw).hexdigest()
    record_id = f"ucl-P{participant:02d}-S{visit:02d}-{stem}"
    metadata = {
        "participant_id": f"ucl-person-{participant:02d}", "session_id": record_id,
        "placement_id": f"ucl-P{participant:02d}-S{visit:02d}-placement-not-independently-verified",
        "source": SOURCE_URL, "source_version": "1", "permission": "CC0 1.0: https://creativecommons.org/publicdomain/zero/1.0/",
        "synthetic": False, "label_source": "Original raw CSV activity column; annotation independence not established",
        "acquisition_config": {
            "signal_chain": {"emg": {"device": "BIOPAC BN-EMG2 BioNomadix", "gain": 2000,
                "acquisition_bandpass_hz": [5, 500], "sample_rate_hz": RATE,
                "placement": "submental midline posterior to mental protuberance; 20 mm bipolar spacing; sternum reference",
                "source_units": "mV", "stored_units": "uV", "unit_conversion": "source column 0 multiplied by 1000",
                "additional_filtering": "none", "source_branch": "Raw",
                "clipping_status": "hardware rails and clipping flags unavailable"}},
            "timebase_evidence": "EMG and activity label share original CSV row index at documented 2000 Hz; no independent reference error bound",
            "quality_evidence": "finite submental values only; no source lead-off/contact/rail flags available",
        },
        "public_activity": {"schema_version": 1, "stream": "source_activity", "ontology": ONTOLOGY,
            "source_null_is_rest": False, "pressure_hold_labels": False,
            "source_member": member, "source_sha256": csv_sha, "archive_sha256": archive_sha256,
            "source_columns": ["submental_mV", "intercostal_mV", "diaphragm_mV", "pneumotachometry_cmH2O", "contact_microphone_V"],
            "annotation_column_present": len(next(line for line in raw.splitlines() if line.strip()).split(b",")) == 6,
            "visit_id": f"P{participant}_S{visit}", "recording_name": stem,
            "cohort": "control" if participant <= 8 else "throat_cancer",
            "cohort_source": "Original archive README: P1-8 controls; P9-11 throat cancer",
            "limitations": ["source_null includes unspecified activity, not confirmed rest", "no tongue-press or pressure-quality labels",
                "no independent temporal alignment claim", "baseline/reattachment calibration not inferred", "chest and microphone columns excluded from EMG model input"]},
    }
    # A single-channel public benchmark deliberately excludes chest signals and labels from predictors.
    stream = dict(sample_rate_hz=RATE, start_time_s=0.)
    destination = write_session(destination, metadata, {
        "emg": dict(stream, channels=["submental_midline"], units=["uV"], samples=signals[:, :1] * 1000, valid=valid),
        "source_activity": dict(stream, channels=["source_activity_id"], units=["class_id"], samples=labels[:, None], valid=labelled),
    }, [], chunk_samples=200000)
    return {"session": str(destination), "participant_id": metadata["participant_id"], "session_id": record_id,
            "visit_id": f"P{participant}_S{visit}", "source_member": member, "source_sha256": csv_sha,
            "samples": len(signals), "duration_s": len(signals) / RATE, "invalid_emg_samples": int((~valid).sum()),
            "unlabelled_samples": int((~labelled).sum()),
            "class_samples": {str(key): int(np.sum(labels == key)) for key in ONTOLOGY}}


def import_ucl_archive(archive, output):
    """Import the complete official raw cohort after published archive checksum verification."""
    archive, output = Path(archive), Path(output)
    if output.exists():
        raise FileExistsError("output exists; choose a fresh import directory")
    md5, sha = hashlib.md5(), hashlib.sha256()
    with archive.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(block); sha.update(block)
    if md5.hexdigest() != SOURCE_MD5:
        raise ValueError("archive MD5 differs from official UCL file metadata; incomplete or changed download")
    archive_sha = sha.hexdigest()
    with zipfile.ZipFile(archive) as zipped:
        members = sorted((i for i in zipped.infolist() if RAW_MEMBER.fullmatch(i.filename)),
                         key=lambda item: _identity(item.filename))
        if not members or len({i.filename for i in members}) != len(members):
            raise ValueError("missing or duplicate raw recordings")
        for info in members:
            if info.flag_bits & 1 or not 0 < info.file_size <= MAX_CSV_BYTES:
                raise ValueError("encrypted, empty or oversized raw CSV")
            _identity(info.filename)
        output.mkdir(parents=True)
        reports = []
        for number, info in enumerate(members, 1):
            participant, visit, stem = _identity(info.filename)
            relative = Path("sessions") / f"ucl-P{participant:02d}-S{visit:02d}-{stem}"
            report = import_recording(zipped.read(info), info.filename, output / relative, archive_sha)
            report["session"] = relative.as_posix()
            reports.append(report)
            if number % 100 == 0:
                print(f"Imported {number}/{len(members)} raw recordings", flush=True)
    manifest = {"schema_version": 1, "sessions": [r["session"] for r in reports],
                "source": SOURCE_URL, "source_version": "1", "archive_sha256": archive_sha,
                "source_activity_ontology": ONTOLOGY, "synthetic": False}
    write_json(output / "manifest.json", manifest)
    summary = {"source": SOURCE_URL, "download_url": DOWNLOAD_URL, "license": "CC0-1.0",
               "archive_md5": md5.hexdigest(), "archive_sha256": archive_sha, "source_version": "1",
               "participants": sorted({r["participant_id"] for r in reports}),
               "visit_count": len({r["visit_id"] for r in reports}), "recording_count": len(reports),
               "total_duration_s": sum(r["duration_s"] for r in reports),
               "class_samples": {str(k): sum(r["class_samples"][str(k)] for r in reports) for k in ONTOLOGY},
               "unlabelled_samples": sum(r["unlabelled_samples"] for r in reports),
               "invalid_emg_samples": sum(r["invalid_emg_samples"] for r in reports),
               "clinical_validation": "none", "pressure_hold_training_allowed": False,
               "records": reports}
    write_json(output / "ingestion-report.json", summary)
    return output / "manifest.json"
