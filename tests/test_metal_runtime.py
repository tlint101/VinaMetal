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


def test_metal_boundary_shape_validation_and_small_buffers(tmp_path: Path) -> None:
    ctx = _metal_core.MetalContext(str(default_shader_dir()), str(tmp_path / "cache"))
    z_f32_2d = np.zeros((1, 3), dtype=np.float32)
    z_i32_1d = np.zeros(1, dtype=np.int32)
    z_off = np.array([0, 1], dtype=np.int32)
    z_pre = np.zeros(4, dtype=np.float32)
    z_out = np.zeros(0, dtype=np.float32)

    # dims < 2 rejected before GPU trilinear clamp can underflow
    with pytest.raises(ValueError, match="dims must be >= 2"):
        ctx.build_affinity_grids(
            (0.0, 0.0, 0.0), (1, 3, 3), 0.375, 1e6, 64.0,
            (0.0, 0.0, 0.0), (1, 1, 1), 8.0, 1, 2, 32.0,
            z_i32_1d, z_f32_2d, z_i32_1d, z_off, z_i32_1d, z_pre, z_out,
        )

    # Valid small-buffer (4-byte active_xs_types / rec_charges) build succeeds
    ctx.build_affinity_grids(
        (0.0, 0.0, 0.0), (3, 3, 3), 0.375, 1e6, 64.0,
        (-8.0, -8.0, -8.0), (2, 2, 2), 8.0, 1, 2, 32.0,
        z_i32_1d, z_f32_2d, z_i32_1d, np.zeros(9, dtype=np.int32), z_i32_1d, z_pre, z_out,
        rec_charges=np.array([0.5], dtype=np.float32),
        atom_volumes=np.array([10.0], dtype=np.float32),
        solv_weight_q=0.01, solv_inv_4sigma2=0.02, charge_flags=1,
    )

    # Mismatched output buffer shapes raise ValueError instead of C++ memcpy corruption
    desc = np.array([[0, 1, 0, 1, 0, 0, 0]], dtype=np.int32)
    gyr = np.array([1.0], dtype=np.float32)
    meta = np.zeros((1, 3), dtype=np.int32)
    ngeom = np.zeros((1, 6), dtype=np.float32)
    nmeta = np.array([[-1, -1, 0, 1]], dtype=np.int32)
    intra = np.zeros((0, 3), dtype=np.int32)
    poses = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="out_energies"):
        ctx.score_poses(
            desc, gyr, z_i32_1d, z_f32_2d, meta, ngeom, nmeta, intra, poses, 1, 1, 1e30, True,
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((1, 6), dtype=np.float32),
            np.zeros((1, 1, 3), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="out_coords"):
        ctx.score_poses(
            desc, gyr, z_i32_1d, z_f32_2d, meta, ngeom, nmeta, intra, poses, 1, 1, 1e30, True,
            np.zeros((1, 2), dtype=np.float32),
            np.zeros((1, 6), dtype=np.float32),
            np.zeros((1, 2, 3), dtype=np.float32),
        )
    with pytest.raises(ValueError, match="inout_poses"):
        ctx.run_docking_chunks(
            desc, gyr, z_i32_1d, z_f32_2d, meta, ngeom, nmeta, intra,
            (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1, 1, 5, 42, 0, 1.2, 2.0, 1, 1, 0, 1,
            np.zeros((2, 7), dtype=np.float32),
            np.zeros((1, 2), dtype=np.float32),
        )
