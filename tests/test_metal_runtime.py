"""Phase 2 verification tests for the native Apple Metal runtime and nanobind bridge."""

from pathlib import Path

import numpy as np
import pytest

from vina_metal import _metal_core, default_shader_dir


def test_metal_device_info(tmp_path: Path) -> None:
    ctx = _metal_core.MetalContext(str(default_shader_dir()), str(tmp_path / "cache"))
    info = ctx.device_info()

    assert info.name, "Expected non-empty Metal GPU device name"
    assert info.has_unified_memory is True, "Expected Apple Silicon Unified Memory"
    assert info.max_threads_per_threadgroup >= 256
    assert info.recommended_max_working_set_size > 0
    assert info.archive_cache_hit is False


def test_binary_archive_cache_hit(tmp_path: Path) -> None:
    cache_dir = str(tmp_path / "metal_cache")
    shader_dir = str(default_shader_dir())

    ctx1 = _metal_core.MetalContext(shader_dir, cache_dir)
    assert ctx1.device_info().archive_cache_hit is False

    ctx2 = _metal_core.MetalContext(shader_dir, cache_dir)
    assert ctx2.device_info().archive_cache_hit is True


@pytest.mark.parametrize("size", [1, 17, 1024, 65537])
def test_smoke_scale_add_numpy_roundtrip(tmp_path: Path, size: int) -> None:
    ctx = _metal_core.MetalContext(str(default_shader_dir()), str(tmp_path / "cache"))
    rng = np.random.default_rng(42)
    arr = rng.standard_normal(size).astype(np.float32)
    expected = arr * np.float32(2.5) + np.float32(-1.25)

    ctx.smoke_scale_add(arr, 2.5, -1.25)
    np.testing.assert_allclose(arr, expected, rtol=1e-6, atol=1e-6)
