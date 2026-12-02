"""Adapter checks; generated windows do not measure transfer accuracy."""
import os

import numpy as np
import pytest

from arc.transfer import CHECKPOINT_BYTES, FrozenTinyMyo, preprocess


def windows():
    t = np.arange(1000) / 2000
    return np.stack([np.sin(2 * np.pi * f * t) for f in (100, 180)])[:, :, None]


def test_preprocessing_is_finite_window_local_and_scale_invariant():
    x = windows()
    result = preprocess(x)
    assert result.shape == (2, 1, 1000) and result.dtype == np.float32
    np.testing.assert_allclose(result.min(axis=2), -1)
    np.testing.assert_allclose(result.max(axis=2), 1)
    np.testing.assert_array_equal(result[:1], preprocess(x[:1]))
    np.testing.assert_allclose(result, preprocess(x * 1000), atol=1e-6)
    assert preprocess(np.empty((0, 1000, 1))).shape == (0, 1, 1000)


@pytest.mark.parametrize("value", [np.zeros((1, 1000, 1)), np.full((1, 1000, 1), np.nan),
                                    np.ones((1, 500, 1)), np.ones((1, 1000, 2)), np.full((1, 1000, 1), 1e20),
                                    np.ones((1, 1000, 1), dtype=complex)])
def test_bad_input_rejected(value):
    with pytest.raises(ValueError):
        preprocess(value)


def test_unknown_checkpoint_rejected_before_import(tmp_path):
    path = tmp_path / "not-model.safetensors"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="size"):
        FrozenTinyMyo(path)


def test_wrong_checkpoint_hash_rejected_before_import(tmp_path):
    path = tmp_path / "wrong-hash.safetensors"
    with path.open("wb") as handle:
        handle.truncate(CHECKPOINT_BYTES)
    with pytest.raises(ValueError, match="checksum"):
        FrozenTinyMyo(path)


def test_real_checkpoint_matches_official_encoder_and_remains_frozen(tmp_path, monkeypatch):
    checkpoint = os.environ.get("ARC_TINYMYO_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set ARC_TINYMYO_CHECKPOINT to run the genuine checkpoint contract")
    from pathlib import Path
    import arc.vendor.tinymyo as vendor
    candidate = tmp_path / 'checkpoint.safetensors'
    candidate.write_bytes(Path(checkpoint).read_bytes())
    official_constructor = vendor.TinyMyo

    def replace_after_verification(*args, **kwargs):
        candidate.write_bytes(b'replaced after checksum verification')
        return official_constructor(*args, **kwargs)

    monkeypatch.setattr(vendor, 'TinyMyo', replace_after_verification)
    extractor = FrozenTinyMyo(candidate, batch_size=1)
    before = {name: value.detach().clone() for name, value in extractor.model.state_dict().items()}
    pooled = []
    handle = extractor.model.norm.register_forward_hook(lambda module, inputs, output: pooled.append(output.mean(dim=1)))
    with extractor.torch.inference_mode():
        extractor.model(extractor.torch.from_numpy(preprocess(windows())))
    handle.remove()
    actual = extractor.transform(windows())
    np.testing.assert_allclose(actual, pooled[0].numpy(), rtol=1e-5, atol=1e-5)
    assert actual.shape == (2, 192)
    assert not any(parameter.requires_grad for parameter in extractor.model.parameters())
    assert not extractor.model.training
    for name, value in extractor.model.state_dict().items():
        assert extractor.torch.equal(value, before[name])
    np.testing.assert_array_equal(actual, extractor.transform(windows()))
