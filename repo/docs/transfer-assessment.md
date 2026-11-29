# Frozen TinyMyo transfer experiment

The adapter loads an actual released pretraining checkpoint and extracts 192 mean-pooled encoder features from one 2 kHz submental channel per 500 ms window. It does not output exercise labels, probabilities or pressure-quality scores. A separate public-activity classifier is trained on the same participant splits and eligible windows as the handcrafted baseline.

## Verified release and scope

- [Official implementation](https://github.com/pulp-bio/BioFoundation/blob/d4484feccf62eeec666380cb55b5d5b1d517cd71/models/TinyMyo.py), pinned commit `d4484feccf62eeec666380cb55b5d5b1d517cd71`, is vendored unmodified under `arc/vendor/tinymyo.py`, with Apache-2.0 license and attribution.
- [Actual pretraining checkpoint](https://huggingface.co/PulpBio/TinyMyo/resolve/bc14906a46f74e77d44a14062e696bbb4bf72ae5/pretraining/TinyMyo/TinyMyo.safetensors), 14,291,784 bytes, SHA-256 `33c44fb4db05b9673227400b1fcf89e4dee03e0bfaf1573772fc760a6c2287f6`.
- Loading checks both size and hash, uses safetensors rather than pickle, strips only the documented `model.` namespace and requires a strict state-dictionary match. No automatic remote-code loading or downloads occur during inference.
- Original configuration is 16 channels, 1,000 samples, 192 embedding dimensions and eight transformer layers. The official model supports fewer runtime channels. The unchanged checkpoint uses channel slot zero for the single submental channel; that slot does not imply an anatomical match. [Model card](https://huggingface.co/PulpBio/TinyMyo).
- All checkpoint parameters are frozen. Mean pooling occurs after the official final encoder normalization. A contract test compares features with the same layer captured during the complete official forward pass, confirms unchanged parameters and repeatable inference.

## Preprocessing is an explicit adaptation

`arc.transfer.preprocess` accepts finite `[batch, 1000, 1]` microvolt samples at exactly 2 kHz. It applies fourth-order 20-450 Hz Butterworth filtering, a 50 Hz/Q30 notch, then per-window min-max scaling to [-1,1]. All computation uses only the completed trailing window. Constant input is rejected for upstream quality abstention. Normalization removes absolute-amplitude information; the handcrafted baseline retains amplitude features.

The [paper](https://arxiv.org/html/2512.15729v2) describes min-max preprocessing, while the [released EMG2Pose preparation script](https://huggingface.co/PulpBio/TinyMyo/blob/bc14906a46f74e77d44a14062e696bbb4bf72ae5/scripts/emg2pose.py) uses whole-recording filtering and session z-score. Our causal-at-window-end adapter is therefore **not an exact reproduction of pretraining preprocessing**. Whole-recording forward/backward filters and session statistics would use future samples in a live comparison. This difference, window-edge effects, muscle domain shift and channel-slot choice must remain in the interpretation of any result.

The fixed 50 Hz notch follows the source-domain experiment. It is not automatically the right interference filter for future US hardware; a new input signature and evaluation are required when that acquisition chain changes.

## Local execution

Install the optional research dependencies only when needed:

```sh
uv sync --frozen --extra test --extra transfer
mkdir -p local-data/model-cache
curl --fail --location 'https://huggingface.co/PulpBio/TinyMyo/resolve/bc14906a46f74e77d44a14062e696bbb4bf72ae5/pretraining/TinyMyo/TinyMyo.safetensors' --output local-data/model-cache/TinyMyo.safetensors
ARC_TINYMYO_CHECKPOINT=local-data/model-cache/TinyMyo.safetensors .venv/bin/python -m pytest -q tests/test_transfer.py
.venv/bin/python scripts/train_transfer.py local-data/ucl-swallowing/imported/manifest.json --splits runs/activity/splits.json --checkpoint local-data/model-cache/TinyMyo.safetensors --output runs/activity-transfer
```

Use the actual frozen split-file path produced by the baseline, not a newly generated split. The runner writes model/head provenance, validation and test reports, and a CPU preprocessing-plus-encoder-plus-compiled-head latency benchmark. It does not export or alter the pretrained weights. Never combine its exported head with a different encoder or preprocessing specification.

The optional environment pins torch 2.15.0, timm 1.0.26, safetensors 0.7.0 and einops 0.8.2; `uv.lock` pins transitive dependencies. Installing `--all-extras` now includes this larger research stack. Plain bench work does not require it. Linux torch dependencies may include large CUDA libraries; only macOS arm64 execution has been checked here.

## Executed evidence

Ten adapter tests passed, including genuine released-checkpoint loading, official-encoder parity, unchanged weights, input rejection and local preprocessing checks. These are software checks, not classification accuracy.

An actual UCL raw-speech CSV was converted from mV to uV and used to verify finite `[20,192]` embeddings. The source hash and detailed measurements are in local `runs/transfer/encoder-probe.json`. No raw participant recording or pretrained checkpoint is included in the public source.

On this macOS arm64 machine with one CPU thread, a five-repeat warm throughput probe measured:

| Batch | Median batch time | Median time per window |
|---|---:|---:|
| 1 | 10.43 ms | 10.43 ms |
| 16 | 77.96 ms | 4.87 ms |
| 64 | 2,958.92 ms | 46.23 ms |

Batch 16 is selected for throughput, not accuracy. An earlier 100-repeat single-window run under concurrent work measured median 47.67 ms and p95 190.99 ms. This variability prevents a firm live-throughput claim. Both measurements include preprocessing and encoder only, not the classifier, BLE, storage, UI or phone/board execution. Every decision additionally waits for its 500 ms input window. Rebenchmark the full application on target hardware.

## Full UCL participant-held-out comparison

The completed comparison used all 1,243 raw recordings and the identical frozen 7/2/2 participant split for both methods. Eligible homogeneous windows were 109,323 training, 27,254 validation and 40,068 test. Both heads used the same RF configuration; no neural encoder parameters were updated. Local outputs are under `runs/ucl-public-activity/{baseline-full,tinymyo-full}/`.

| Method | Validation macro-F1 | Validation coverage | Test macro-F1 | Test coverage |
|---|---:|---:|---:|---:|
| Handcrafted baseline | 0.3283 | 60.77% | 0.2763 | 77.88% |
| Frozen TinyMyo + RF | 0.1977 | 43.66% | 0.1997 | 52.07% |

Macro-F1 counts abstentions as missed labels. Coverage is conditional on valid, homogeneous labelled windows, not the entire recording. The unchanged policy chooses maximum validation coverage at selective accuracy at least 0.80. Thresholds selected were 0.47 for the baseline and 0.40 for transfer.

The baseline was selected using validation macro-F1 and coverage **before reading transfer test results**; the decision and validation-file hashes were saved in `runs/ucl-public-activity/encoder-selection.json`. Both measures favored the baseline. This conclusion applies to the frozen adapter tested here, not to every possible fine-tuned TinyMyo model.

Neither result establishes reliable exercise recognition. The test set contains 29,855 source-null windows out of 40,068; source-null is not verified rest. Transfer's 92.72% selective accuracy applies only to its accepted 52.07% of eligible windows. Its swallow-reflex F1 is 0.1544 and recall 0.1283; the baseline reaches F1 0.2439 and recall 0.2119. Source labels and anatomical/domain mismatch remain important limitations. No palate-press class exists in this benchmark.

A subsequent 100-repeat benchmark of preprocessing + frozen encoder + compiled RF head on one actual held-out speech window measured **9.88 ms median / 10.64 ms p95** on one CPU thread. It excludes the 500 ms acquisition window, BLE, persistence and UI; no phone/board measurement is claimed. This compiled measurement is in `tinymyo-full/latency.json`; the earlier uncompiled-head measurement is preserved separately.

## Licensing and remaining gates

The [model card](https://huggingface.co/PulpBio/TinyMyo) assigns **CC BY-ND 4.0 to weights**, separately from Apache-2.0 code. [ND terms](https://creativecommons.org/licenses/by-nd/4.0/) prohibit sharing modified material. This experiment keeps the downloaded checkpoint unchanged and local. It is not a blanket legal conclusion about learned heads, embeddings or downstream products: resolve redistribution and deployment rights before publishing those artifacts. No fine-tuned weights are distributed.

No TinyMyo transfer accuracy is established by loading the model or timing it. Compare against the handcrafted baseline on identical frozen participants and windows. Public swallowing labels still do not supply palate-press correctness or calibrated pressure labels, and no source-selective muscle separation has been demonstrated.
