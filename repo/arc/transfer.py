"""Optional, frozen TinyMyo features for research comparison, never hold labels."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

CHECKPOINT_SHA256 = "33c44fb4db05b9673227400b1fcf89e4dee03e0bfaf1573772fc760a6c2287f6"
CHECKPOINT_BYTES = 14291784
CHECKPOINT_URL = ("https://huggingface.co/PulpBio/TinyMyo/resolve/"
                  "bc14906a46f74e77d44a14062e696bbb4bf72ae5/"
                  "pretraining/TinyMyo/TinyMyo.safetensors")
SOURCE_COMMIT = "d4484feccf62eeec666380cb55b5d5b1d517cd71"


def preprocess(windows):
    """Window-local 20-450 Hz / 50 Hz Q30 / min-max; no samples after window end.

    This is an explicit transfer adapter, not exact pretraining reproduction:
    the paper describes min-max but the released EMG2Pose script uses session
    z-score. Whole-session filtering/normalization would leak future context.
    """
    if np.iscomplexobj(windows):
        raise ValueError("real-valued microvolt windows required")
    values = np.asarray(windows, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (1000, 1):
        raise ValueError("TinyMyo adapter requires [batch, 1000, 1] at 2000 Hz")
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1e9):
        raise ValueError("finite representable microvolt windows required")
    if not len(values):
        return np.empty((0, 1, 1000), dtype=np.float32)
    if np.any(np.ptp(values, axis=1) == 0):
        raise ValueError("constant input requires upstream quality abstention")
    bandpass = butter(4, [20, 450], btype="bandpass", fs=2000, output="sos")
    filtered = sosfiltfilt(bandpass, values, axis=1)
    b, a = iirnotch(50, 30, fs=2000)
    filtered = filtfilt(b, a, filtered, axis=1)
    low = filtered.min(axis=1, keepdims=True)
    span = np.ptp(filtered, axis=1, keepdims=True)
    if np.any(span <= np.finfo(np.float64).tiny) or not np.isfinite(filtered).all():
        raise ValueError("unusable filtered input requires upstream abstention")
    return np.ascontiguousarray((2 * (filtered - low) / span - 1).transpose(0, 2, 1), dtype=np.float32)


class FrozenTinyMyo:
    """Strictly load the pinned safetensors and pool normalized encoder tokens.

    Weights remain unchanged and local. Output is a 192-value representation,
    not a probability or exercise score. A separately trained head is required.
    """

    def __init__(self, checkpoint, *, batch_size=16):
        path = Path(checkpoint)
        if path.stat().st_size != CHECKPOINT_BYTES:
            raise ValueError("TinyMyo checkpoint size differs from pinned release")
        checkpoint_bytes = path.read_bytes()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("TinyMyo checkpoint checksum differs from pinned release")
        if type(batch_size) is not int or not 1 <= batch_size <= 256:
            raise ValueError("batch_size must be between 1 and 256")
        try:
            import torch
            from safetensors.torch import load
            from .vendor.tinymyo import TinyMyo
        except ImportError as exc:
            raise RuntimeError("Install the pinned transfer extra to use TinyMyo") from exc
        self.torch = torch
        self.batch_size = batch_size
        self.model = TinyMyo(in_chans=16, img_size=1000, patch_size=20, embed_dim=192,
                             n_layer=8, n_head=3, mlp_ratio=4, qkv_bias=True,
                             attn_drop=.1, proj_drop=.1, drop_path=0.,
                             num_classes=0, task="pretraining")
        state = load(checkpoint_bytes)
        if not all(key.startswith("model.") for key in state):
            raise ValueError("unexpected TinyMyo checkpoint namespace")
        self.model.load_state_dict({key.removeprefix("model."): value for key, value in state.items()}, strict=True)
        self.model.eval().requires_grad_(False)
        self.provenance = {
            "kind": "tinymyo_frozen", "encoder": "TinyMyo-pretraining", "source_commit": SOURCE_COMMIT,
            "checkpoint_url": CHECKPOINT_URL, "checkpoint_sha256": CHECKPOINT_SHA256,
            "weight_license": "CC-BY-ND-4.0", "weights_modified": False,
            "sample_rate_hz": 2000, "window_samples": 1000, "channels": 1,
            "channel_slot": 0, "feature_count": 192, "device": "cpu",
            "preprocessing": "window-local-butter4-20-450Hz-notch50Hz-Q30-minmax-v1",
            "pretraining_preprocessing_reproduced": False,
            "scope": "public activity transfer experiment; no pressure or clinical validation",
        }

    def transform(self, windows):
        values = np.asarray(windows)
        if values.ndim != 3 or values.shape[1:] != (1000, 1):
            raise ValueError("TinyMyo adapter requires [batch, 1000, 1] at 2000 Hz")
        result = np.empty((len(values), 192), dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(values), self.batch_size):
                x = self.torch.from_numpy(preprocess(values[start:start + self.batch_size]))
                tokens = self.model.prepare_tokens(x)
                positions = self.torch.arange(50).unsqueeze(0).expand(len(x), -1)
                for block in self.model.blocks:
                    tokens = block(tokens, pos_ids=positions)
                result[start:start + len(x)] = self.model.norm(tokens).mean(dim=1).numpy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite TinyMyo embeddings")
        return result
