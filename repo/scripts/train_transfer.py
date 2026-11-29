"""Fit a local public-activity head on immutable TinyMyo representations."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from arc import activity
from arc.dataset import load_manifest, write_json
from arc.transfer import FrozenTinyMyo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest')
    parser.add_argument('--splits', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    sessions = load_manifest(args.manifest)
    splits = json.loads(Path(args.splits).read_text())
    extractor = FrozenTinyMyo(args.checkpoint)
    # One CPU thread makes the short-window latency check reproducible.
    extractor.torch.set_num_threads(1)
    count, last_log = 0, time.perf_counter()
    extraction_started = last_log

    class Progress:
        provenance = extractor.provenance

        def transform(self, windows):
            nonlocal count, last_log
            result = extractor.transform(windows)
            count += len(windows)
            now = time.perf_counter()
            if now - last_log >= 30:
                print(f'TinyMyo extracted {count} windows in {now - extraction_started:.1f}s', flush=True)
                last_log = now
            return result

    transform = Progress().transform
    print('Starting frozen TinyMyo extraction and public-activity training', flush=True)
    model = activity.train(sessions, splits, args.output, transform=transform,
                           feature_names=[f'tinymyo.mean_token_{i}' for i in range(192)],
                           encoder=extractor.provenance)
    print('Training/validation complete; evaluating frozen held-out participants', flush=True)
    report = activity.evaluate(sessions, model, transform=transform)
    write_json(Path(args.output) / 'test.json', report)
    sample = None
    for session in sessions:
        if session.metadata['participant_id'] not in splits['test']:
            continue
        for windows, rows in activity.window_batches(session, labelled=True):
            valid = [i for i, row in enumerate(rows) if row['valid'] and row.get('label') is not None]
            if valid:
                sample = windows[valid[:1]]
                break
        if sample is not None:
            break
    if sample is None:
        raise ValueError('no genuine test window for latency benchmark')
    forest = activity.CompiledForest(model)
    extractor.transform(sample)
    times = []
    for _ in range(100):
        started = time.perf_counter()
        features = extractor.transform(sample)
        forest.probabilities(features)
        times.append((time.perf_counter() - started) * 1000)
    write_json(Path(args.output) / 'latency.json', {
        'platform': platform.platform(), 'processor': platform.machine(), 'device': 'cpu', 'torch_threads': 1,
        'packages': {name: version(name) for name in ('torch', 'timm', 'safetensors', 'einops')},
        'scope': 'preprocessing, frozen encoder and compiled JSON forest head on one actual held-out window',
        'repeats': 100, 'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
        'window_duration_ms': 500, 'hop_ms': 100,
        'excludes': ['BLE transport', 'recording persistence', 'UI', 'phone or board execution'],
    })
    print(json.dumps({'output': str(Path(args.output).resolve()), 'test_windows': report['windows'],
                      'macro_f1': report['macro_f1_counting_abstention_missed'],
                      'coverage': report['coverage'], 'weights_modified': False}, indent=2))


if __name__ == '__main__':
    main()
