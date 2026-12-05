"""Shared session-scoped pytest fixtures and test helpers for VinaMetal."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from vina_metal.prep import get_grid_centroid, prep_receptor, prep_sdf_ligand

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_increment(q: np.ndarray, rot_vec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rot_vec))
    if angle < 1e-12:
        return q.copy()
    axis = rot_vec / angle
    half = 0.5 * angle
    dq = np.array([np.cos(half), *(axis * np.sin(half))], dtype=np.float64)
    qn = _quat_mul(dq, q)
    return qn / np.linalg.norm(qn)


@pytest.fixture(scope="session")
def prepared_6t41(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, str, tuple[float, float, float]]:
    """Prepare the 6T41 receptor PDBQT, in-memory ligand PDBQT string, and centroid once per session."""
    td = tmp_path_factory.mktemp("6t41")
    rec_pdbqt = td / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    lig_prep = prep_sdf_ligand(LIGAND_SDF)
    center = get_grid_centroid(LIGAND_SDF)
    return rec_pdbqt, lig_prep.pdbqt, center


@pytest.fixture(scope="session")
def prepared_6t41_files(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Path, str, tuple[float, float, float], Path]:
    """Provide on-disk 6T41 receptor/ligand PDBQTs, ligand string, centroid, and shared Metal cache."""
    rec_pdbqt, lig_pdbqt_str, center = prepared_6t41
    td = tmp_path_factory.mktemp("6t41_files")
    lig_pdbqt = td / "6t41_ligand.pdbqt"
    lig_pdbqt.write_text(lig_pdbqt_str, encoding="utf-8")
    cache_dir = td / "metal_cache"
    return rec_pdbqt, lig_pdbqt, lig_pdbqt_str, center, cache_dir


@pytest.fixture(scope="session")
def quat_increment() -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Return quaternion incremental-rotation helper for finite-difference gradient checks."""
    return _quat_increment
