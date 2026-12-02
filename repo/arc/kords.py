"""KORDS event-clip benchmark. No frame labels, physical-unit claims or rep scoring."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import zipfile

import numpy as np
from scipy.io import loadmat, whosmat
from scipy.signal import resample_poly
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from .dataset import write_json
from .evaluation import make_splits

SOURCE = "https://kcl.figshare.com/articles/dataset/33952399"
DOWNLOAD = "https://ndownloader.figshare.com/files/69180217"
ARCHIVE_MD5 = "cae6eb3013bcd7e3d1afe0278c6143fd"
MANIFEST_MD5 = "3429792519df91b5769da21edf05e6e7"
CLASSES = ["Fluid", "Solid", "Saliva", "Cough", "ThroatClearing"]
COLUMNS = ["throat_sound", "upper_semg_filtered_20_400_hz", "lower_semg_filtered_20_400_hz"]
NAMES = ["suprahyoid.rms_source_units", "suprahyoid.mav_source_units",
         "suprahyoid.waveform_length_source_units_per_s", "suprahyoid.rms_slope_source_units_per_s"]


def load_manifest(path):
    """Validate public identities and clip-level labels before freezing participants."""
    path = Path(path)
    if not 0 < path.stat().st_size < 2_000_000:
        raise ValueError("bounded nonempty KORDS clip manifest required")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    if not rows:
        raise ValueError("clip manifest is empty")
    for row in rows:
        participant, session, clip = row.get("participant_id", ""), row.get("session_id", ""), row.get("clip_id", "")
        if not re.fullmatch(r"HSD(?:00[1-9]|0[12][0-9]|03[0-8])", participant):
            raise ValueError("unknown participant identity")
        if not re.fullmatch(re.escape(participant) + r"_S[12]", session):
            raise ValueError("session must link to the same participant")
        activity = row.get("activity")
        if activity not in CLASSES or not re.fullmatch(re.escape(f"{session}_{activity}_CLIP") + r"[0-9]{4}", clip):
            raise ValueError("unsupported clip identity or activity")
        expected = f"Processed_2s_Clips/{session}/{activity}/{clip}.mat"
        if row.get("relative_path") != expected or clip in seen:
            raise ValueError("duplicate clip or invalid manifest path")
        if (row.get("sampling_frequency_hz"), row.get("n_samples"), row.get("n_columns")) != ("20000", "40001", "3"):
            raise ValueError("unsupported source clip dimensions or sample rate")
        seen.add(clip)
    return rows


def clip_windows(raw, row):
    """Retain only upper EMG, anti-alias to 2 kHz, trim final endpoint, form 4 windows."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= 4_000_000:
        raise ValueError("MAT clip outside four MB limit")
    try:
        # A small compressed file can advertise a huge array. Check headers first.
        headers = whosmat(io.BytesIO(raw))
        fields = {"data", "sampling_frequency_hz", "column_names", "participant_id", "session_id", "activity"}
        if len(headers) != len(fields) or {name for name, _, _ in headers} != fields:
            raise ValueError("MAT fields must be unique and match source schema")
        for name, shape, kind in headers:
            if name == "data":
                if shape != (40001, 3) or kind not in {"double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}:
                    raise ValueError("MAT data dimensions/type differ from source schema")
            elif math.prod(shape) > 256:
                raise ValueError("MAT metadata dimensions exceed source schema bounds")
    except (TypeError, OSError) as exc:
        raise ValueError("invalid MATLAB clip header") from exc
    try:
        mat = loadmat(io.BytesIO(raw), simplify_cells=True)
    except (ValueError, TypeError, OSError) as exc:
        raise ValueError("invalid MATLAB clip") from exc
    for field in ("participant_id", "session_id", "activity"):
        if not isinstance(mat.get(field), str) or mat[field] != row[field]:
            raise ValueError("MAT identity/activity differs from clip manifest")
    rate = mat.get("sampling_frequency_hz")
    if not np.isscalar(rate) or not np.isfinite(rate) or rate != 20000:
        raise ValueError("MAT sampling frequency differs from manifest")
    if list(np.asarray(mat.get("column_names")).ravel()) != COLUMNS:
        raise ValueError("MAT channel order differs from documented montage")
    values = mat.get("data")
    if not isinstance(values, np.ndarray) or values.shape != (40001, 3) or values.dtype.kind not in "fiu":
        raise ValueError("MAT data must be 40001 by 3 numeric samples")
    x = values[:, 1].astype(float)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1e100 or np.ptp(x) == 0:
        raise ValueError("invalid or flatline upper EMG")
    # The published 40001-sample clips produce 4001 resampled samples; keep four complete windows.
    resampled = resample_poly(x, 1, 10, window=("kaiser", 5.0), padtype="constant")
    if resampled.shape != (4001,):
        raise ValueError("unexpected resampling geometry")
    return resampled[:-1].reshape(4, 1000, 1)


def clip_features(windows):
    """Same four baseline metrics, explicitly in unknown source units, pooled per clip."""
    if np.iscomplexobj(windows):
        raise ValueError("real-valued EMG windows required")
    x = np.asarray(windows, dtype=float)
    if x.shape != (4, 1000, 1) or not np.isfinite(x).all():
        raise ValueError("four finite 500 ms one-channel windows required")
    x = x[:, :, 0] - x[:, :, 0].mean(axis=1, keepdims=True)
    rms = lambda a: np.sqrt(np.mean(a * a, axis=1))
    result = np.column_stack((rms(x), np.abs(x).mean(axis=1),
        np.abs(np.diff(x, axis=1)).mean(axis=1) * 2000,
        (rms(x[:, 500:]) - rms(x[:, :500])) / .25)).mean(axis=0)
    if not np.isfinite(result).all():
        raise ValueError("feature overflow")
    return result


def _hash(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            md5.update(block); sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def metrics(y, probabilities):
    prediction = probabilities.argmax(axis=1)
    result = classification_report(y, prediction, labels=list(range(5)), target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {"clips": len(y), "accuracy": float(accuracy_score(y, prediction)),
            "macro_f1": result["macro avg"]["f1-score"], "macro_recall": result["macro avg"]["recall"],
            "per_class": {name: result[name] for name in CLASSES},
            "confusion_matrix": confusion_matrix(y, prediction, labels=list(range(5))).tolist(),
            "confidence_status": "uncalibrated random-forest score", "abstention_policy": "none for this fixed clip benchmark"}



def public_summary(protocol, reports, timing, split_sizes):
    """Allowlisted aggregate evidence: no subject IDs, clip IDs, predictions or waveforms."""
    metric_keys = ("clips", "accuracy", "macro_f1", "macro_recall", "per_class", "confusion_matrix",
                   "confidence_status", "abstention_policy", "participant_macro_f1_mean",
                   "participant_macro_f1_95pct_bootstrap_interval", "uncertainty_scope",
                   "prediction_seconds", "milliseconds_per_clip")
    protocol_keys = ("source", "license", "archive_sha256", "manifest_sha256", "seed", "classes", "label_scope",
                     "source_units", "input", "transform", "features", "output_available_after_s", "model",
                     "model_selection", "limitations")
    return {"schema_version": 1, "participants": 38, "visits": 41, "clips": 4053,
            "split_participant_counts": split_sizes,
            "protocol": {key: protocol[key] for key in protocol_keys},
            "results": {partition: {key: reports[partition][key] for key in metric_keys}
                        for partition in ("validation", "test")},
            "timing": {key: timing[key] for key in ("feature_extraction_seconds", "fit_seconds", "scope", "model_exported")},
            "clinical_validation": "none", "raw_signals_and_individual_records_included": False}


def benchmark(archive, manifest, output, seed=42):
    archive, manifest, output = Path(archive), Path(manifest), Path(output)
    if output.exists():
        raise FileExistsError("benchmark output exists; choose a fresh run")
    archive_md5, archive_sha = _hash(archive)
    manifest_md5, manifest_sha = _hash(manifest)
    if archive_md5 != ARCHIVE_MD5 or manifest_md5 != MANIFEST_MD5:
        raise ValueError("source archive or manifest differs from official release checksum")
    rows = load_manifest(manifest)
    if len(rows) != 4053 or len({r['participant_id'] for r in rows}) != 38 or len({r['session_id'] for r in rows}) != 41:
        raise ValueError("incomplete source cohort")
    splits = make_splits([r["participant_id"] for r in rows], seed=seed)
    # Publish the partition before looking at waveform features or model results.
    write_json(output / "splits.json", splits)
    write_json(output / "protocol.json", {"source": SOURCE, "license": "CC-BY-4.0", "archive_sha256": archive_sha,
        "manifest_sha256": manifest_sha, "seed": seed, "classes": CLASSES, "label_scope": "event-centred clip activity only",
        "source_units": "unknown; no uV conversion asserted", "input": "upper/suprahyoid EMG only",
        "transform": "20kHz40001 -> resample_poly(1,10,kaiser5,constant)4001 -> remove last endpoint -> four1000-sample windows -> average feature vectors",
        "features": NAMES, "output_available_after_s": 2.0, "model": {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 2, "class_weight": "balanced", "random_state": seed},
        "model_selection": "fixed model; validation reported separately, test not used for fitting or selection",
        "limitations": ["curated PASS event clips exclude continuous background", "no rest/noise/palate-press labels", "no onset/offset, rep accuracy or clinical quality claim",
                        "physical units and exact electrode geometry unverified", "cross-dataset participant overlap unknown; not pooled with UCL"]})
    start = time.perf_counter()
    X, source_hashes = [], []
    with zipfile.ZipFile(archive) as zipped:
        infos = zipped.infolist()
        if len(infos) != len(rows) or len({i.filename for i in infos}) != len(infos) or set(zipped.namelist()) != {r['relative_path'] for r in rows}:
            raise ValueError("archive members differ from manifest")
        for number, row in enumerate(rows, 1):
            info = zipped.getinfo(row["relative_path"])
            if info.flag_bits & 1 or not 0 < info.file_size <= 4_000_000:
                raise ValueError("encrypted or oversized MATLAB member")
            raw = zipped.read(info)
            X.append(clip_features(clip_windows(raw, row)))
            source_hashes.append({"clip_id": row["clip_id"], "sha256": hashlib.sha256(raw).hexdigest()})
            if number % 500 == 0:
                print(f"KORDS features {number}/{len(rows)}", flush=True)
    X = np.asarray(X)
    y = np.array([CLASSES.index(row["activity"]) for row in rows])
    people = np.array([row["participant_id"] for row in rows])
    np.savez_compressed(output / "features.npz", X=X, y=y, participants=people,
                        clip_ids=np.array([r["clip_id"] for r in rows]))
    write_json(output / "source-member-hashes.json", source_hashes)
    extraction_s = time.perf_counter() - start
    train = np.isin(people, splits["train"])
    if set(y[train]) != set(range(5)):
        raise ValueError("training participants do not cover every activity")
    model = RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=2,
                                   class_weight="balanced", random_state=seed, n_jobs=1)
    start = time.perf_counter(); model.fit(X[train], y[train]); fit_s = time.perf_counter() - start
    reports = {}
    for partition in ("validation", "test"):
        selected = np.isin(people, splits[partition])
        start = time.perf_counter(); p = model.predict_proba(X[selected]); inference_s = time.perf_counter() - start
        chosen = np.flatnonzero(selected)
        result = metrics(y[selected], p)
        result.update(partition=partition, participant_ids=splits[partition],
                      per_participant={who: metrics(y[selected][people[selected] == who], p[people[selected] == who]) for who in splits[partition]},
                      prediction_seconds=inference_s, milliseconds_per_clip=1000 * inference_s / len(chosen),
                      synthetic=False, task="KORDS five-class event-clip activity", clinical_validation="none")
        person_scores = np.array([result["per_participant"][who]["macro_f1"] for who in splits[partition]])
        bootstrap = np.random.default_rng(seed).choice(person_scores, size=(1000, len(person_scores)), replace=True).mean(axis=1)
        result["participant_macro_f1_mean"] = float(person_scores.mean())
        result["participant_macro_f1_95pct_bootstrap_interval"] = np.quantile(bootstrap, [.025, .975]).tolist()
        result["uncertainty_scope"] = "1000 participant bootstrap draws of mean per-person macro F1; small held-out cohort"
        write_json(output / f"{partition}.json", result)
        write_json(output / f"{partition}-predictions.json", [{"clip_id": rows[index]["clip_id"], "participant_id": people[index],
                   "label": int(y[index]), "prediction": int(prob.argmax()), "confidence": float(prob.max()),
                   "probabilities": prob.tolist()} for index, prob in zip(chosen, p)])
        reports[partition] = result
    write_json(output / "timing.json", {"feature_extraction_seconds": extraction_s, "fit_seconds": fit_s,
               "scope": "local offline benchmark, not phone/board latency", "model_exported": False})
    write_json(output / "public-summary.json", public_summary(json.loads((output / "protocol.json").read_text()),
               reports, json.loads((output / "timing.json").read_text()), {key: len(ids) for key, ids in splits.items()}))
    return {"output": str(output), "participants": 38, "clips": len(rows), "splits": {k: len(v) for k, v in splits.items()},
            "validation_macro_f1": reports["validation"]["macro_f1"], "test_macro_f1": reports["test"]["macro_f1"],
            "test_accuracy": reports["test"]["accuracy"], "clinical_validation": "none"}
