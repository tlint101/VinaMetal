"""Phase 6 verification: BFGS / RILC-BFGS local opt, determinism & 6T41 crystal redocking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vina_metal import VinaMetal
from vina_metal.prep import (
    calculate_rmsd,
    get_grid_centroid,
    pdbqt_poses_to_rdkit,
    prep_receptor,
    prep_sdf_ligand,
    stream_dock_results_sdf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"


@pytest.fixture(scope="module")
def prepared_6t41(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, tuple[float, float, float]]:
    td = tmp_path_factory.mktemp("docking_6t41")
    rec_pdbqt = td / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    lig_prep = prep_sdf_ligand(LIGAND_SDF)
    center = get_grid_centroid(LIGAND_SDF)
    return rec_pdbqt, lig_prep.pdbqt, center


@pytest.mark.oracle
def test_local_optimize_parity_vs_conda_vina(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    vina = pytest.importorskip("vina")
    rec_pdbqt, lig_pdbqt, center = prepared_6t41

    vm = VinaMetal(sf_name="vina", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")
    before = vm.score()
    after = vm.optimize()
    assert after[0] <= before[0] + 1e-4, f"optimize() did not reduce affinity: {before[0]} -> {after[0]}"

    v = vina.Vina(sf_name="vina", cpu=1, seed=42, verbosity=0)
    v.set_receptor(str(rec_pdbqt))
    v.set_ligand_from_string(lig_pdbqt)
    v.compute_vina_maps(center=list(center), box_size=[20, 20, 20])
    v_after = v.optimize()

    assert abs(after[0] - float(v_after[0])) < 0.15, (
        f"Local opt affinity mismatch: metal={after[0]:.3f} vs vina={float(v_after[0]):.3f}"
    )


def test_deterministic_seeded_docking(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    rec_pdbqt, lig_pdbqt, center = prepared_6t41

    def _run() -> tuple[list[float], np.ndarray]:
        vm = VinaMetal(sf_name="vina", seed=12345, optimizer="bfgs", cache_dir=tmp_path / "cache")
        vm.set_receptor(rec_pdbqt)
        vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
        vm.set_ligand_from_string(lig_pdbqt, name="6t41")
        poses = vm.dock(exhaustiveness=4, n_poses=5, num_chains=128, mc_steps=24)
        assert len(poses) >= 1
        return [p.affinity for p in poses], poses[0].coords

    aff1, c1 = _run()
    aff2, c2 = _run()
    np.testing.assert_allclose(aff1, aff2, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(c1, c2, rtol=0.0, atol=1e-6)


@pytest.mark.oracle
@pytest.mark.parametrize("optimizer", ["bfgs", "rilc-bfgs"])
def test_crystal_redocking_6t41_accuracy(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
    optimizer: str,
) -> None:
    vina = pytest.importorskip("vina")
    rec_pdbqt, lig_pdbqt, center = prepared_6t41

    vm = VinaMetal(sf_name="vina", seed=42, optimizer=optimizer, cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")
    poses = vm.dock(exhaustiveness=8, n_poses=9)
    assert len(poses) >= 1

    # Export top poses in memory -> single SDF -> symmetry-aware heavy-atom RMSD vs crystal
    records = pdbqt_poses_to_rdkit(vm.poses(n_poses=9), compound_name="6t41")
    out_sdf = tmp_path / f"redock_{optimizer}.sdf"
    assert stream_dock_results_sdf(records, out_sdf) >= 1
    assert list(tmp_path.glob("*.pdbqt")) == []

    # On 6T41 (CDK8), even official CPU AutoDock Vina ranks a secondary pocket at ~-8.74 (mode 1)
    # and recovers the crystal pose at ~-8.19 / ~0.24 A RMSD in mode 2. Verify BOTH:
    #   (1) best affinity matches CPU Vina within ±0.25 kcal/mol, AND
    #   (2) crystal binding pose is recovered within top 5 modes (RMSD < 2.0 A).
    top_rmsds = [calculate_rmsd(LIGAND_SDF, out_sdf, query_num=i) for i in range(min(5, len(records)))]
    assert min(top_rmsds) < 2.0, f"[{optimizer}] Failed to recover crystal pose in top 5: {top_rmsds}"

    # Compare best affinity against conda-forge CPU Vina
    v = vina.Vina(sf_name="vina", cpu=4, seed=42, verbosity=0)
    v.set_receptor(str(rec_pdbqt))
    v.set_ligand_from_string(lig_pdbqt)
    v.compute_vina_maps(center=list(center), box_size=[20, 20, 20])
    v.dock(exhaustiveness=8, n_poses=9)
    vina_best = float(v.energies(n_poses=1)[0, 0])

    metal_best = poses[0].affinity
    assert abs(metal_best - vina_best) < 0.25, (
        f"[{optimizer}] Affinity mismatch: metal={metal_best:.3f} vs vina={vina_best:.3f}"
    )


def test_vinardo_docking_6t41(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    rec_pdbqt, lig_pdbqt, center = prepared_6t41
    vm = VinaMetal(sf_name="vinardo", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")
    poses = vm.dock(exhaustiveness=4, n_poses=5, num_chains=128, mc_steps=24)
    assert len(poses) >= 1
    assert poses[0].affinity < -5.0
