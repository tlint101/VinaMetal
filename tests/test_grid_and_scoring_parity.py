"""Phases 4 & 5 verification: Metal Kernel 1 grid parity, analytical gradients & GPU score parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vina_metal import VinaMetal
from vina_metal.atom_types import XS_TYPE_SIZE, triangular_pair_index
from vina_metal.dock import initial_pose_vector
from vina_metal.pdbqt import parse_ligand_pdbqt, parse_receptor_pdbqt
from vina_metal.prep import get_grid_centroid, prep_receptor, prep_sdf_ligand
from vina_metal.scoring import build_precalc_table, eval_precalc_fast_cpu

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"


@pytest.fixture(scope="module")
def prepared_6t41(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, tuple[float, float, float]]:
    td = tmp_path_factory.mktemp("grid_parity_6t41")
    rec_pdbqt = td / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    lig_prep = prep_sdf_ligand(LIGAND_SDF)
    center = get_grid_centroid(LIGAND_SDF)
    return rec_pdbqt, lig_prep.pdbqt, center


def test_metal_affinity_grid_matches_cpu_reference(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    rec_pdbqt, _, center = prepared_6t41
    vm = VinaMetal(sf_name="vina", seed=42, cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    grids = vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0], return_grids=True)
    assert grids is not None
    assert vm.grid_dims is not None
    assert vm.grid_origin is not None

    nx, ny, nz = vm.grid_dims
    assert grids.shape == (XS_TYPE_SIZE, nx, ny, nz)
    assert np.isfinite(grids).all()

    # Compare 200 random (type, ix, iy, iz) voxels against exact CPU direct pairwise sum
    rec = parse_receptor_pdbqt(rec_pdbqt)
    table = build_precalc_table("vina")
    ox, oy, oz = vm.grid_origin
    spacing = 0.375

    rng = np.random.default_rng(123)
    max_abs_err = 0.0
    for _ in range(200):
        t = int(rng.integers(0, XS_TYPE_SIZE))
        ix = int(rng.integers(0, nx))
        iy = int(rng.integers(0, ny))
        iz = int(rng.integers(0, nz))
        pos = np.array([ox + ix * spacing, oy + iy * spacing, oz + iz * spacing], dtype=np.float64)

        diffs = rec.coords.astype(np.float64) - pos[None, :]
        r2s = np.sum(diffs * diffs, axis=1)
        mask = r2s < table.cutoff_sq
        cpu_val = 0.0
        for rj in np.where(mask)[0]:
            pidx = triangular_pair_index(t, int(rec.xs_types[rj]), table.num_types)
            cpu_val += eval_precalc_fast_cpu(table, pidx, float(r2s[rj]))

        gpu_val = float(grids[t, ix, iy, iz])
        err = abs(gpu_val - cpu_val)
        max_abs_err = max(max_abs_err, err)

    assert max_abs_err < 1e-3, f"GPU vs CPU affinity grid max abs error too high: {max_abs_err}"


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


@pytest.mark.parametrize("use_non_cache", [False, True])
def test_metal_analytical_gradients_vs_finite_difference(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
    use_non_cache: bool,
) -> None:
    rec_pdbqt, lig_pdbqt, center = prepared_6t41
    vm = VinaMetal(sf_name="vina", seed=42, cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])

    lig = parse_ligand_pdbqt(lig_pdbqt, is_string=True, name="6t41")
    pose_stride = 7 + lig.num_torsions
    dof = 6 + lig.num_torsions

    # Start slightly perturbed from crystal pose so all DOFs have non-trivial gradients
    base_pose = initial_pose_vector(lig, pose_stride).astype(np.float64)
    base_pose[0:3] += np.array([0.35, -0.22, 0.18])
    base_pose[3:7] = _quat_increment(base_pose[3:7], np.array([0.15, -0.1, 0.2]))
    for t in range(lig.num_torsions):
        base_pose[7 + t] = 0.4 * (t + 1)

    # Evaluate base pose + 2*dof perturbed poses in one GPU batch
    h = 2e-3
    all_poses = [base_pose]
    for d in range(dof):
        for sign in (+1.0, -1.0):
            p = base_pose.copy()
            if d < 3:
                p[d] += sign * h
            elif d < 6:
                rot = np.zeros(3, dtype=np.float64)
                rot[d - 3] = sign * h
                p[3:7] = _quat_increment(p[3:7], rot)
            else:
                p[7 + (d - 6)] += sign * h
            all_poses.append(p)

    poses_arr = np.asarray(all_poses, dtype=np.float32)
    lids = np.zeros(len(all_poses), dtype=np.int32)
    energies, grads, coords = vm.score_pose_batch_gpu(
        [lig], lids, poses_arr, v_curl=1000.0, use_non_cache=use_non_cache
    )

    assert np.isfinite(energies).all()
    assert np.isfinite(grads).all()
    assert np.isfinite(coords).all()

    g_analytic = grads[0, :dof].astype(np.float64)
    g_numeric = np.zeros(dof, dtype=np.float64)
    for d in range(dof):
        e_plus = float(energies[1 + 2 * d, 0] + energies[1 + 2 * d, 1])
        e_minus = float(energies[2 + 2 * d, 0] + energies[2 + 2 * d, 1])
        g_numeric[d] = (e_plus - e_minus) / (2.0 * h)

    # Check direction alignment + per-DOF relative tolerance.
    # Note: Vina's precalc lookup table is piecewise-linear in r^2 with central-diff dor,
    # so pairs sitting near a bin boundary/slope kink can differ by ~3% under finite-diff.
    cos_sim = float(
        np.dot(g_analytic, g_numeric)
        / max(1e-12, float(np.linalg.norm(g_analytic) * np.linalg.norm(g_numeric)))
    )
    assert cos_sim > 0.999, f"Gradient cosine similarity too low (non_cache={use_non_cache}): {cos_sim}"

    tol = 4e-2 if use_non_cache else 1.5e-2
    for d in range(dof):
        denom = max(1.0, abs(g_numeric[d]), abs(g_analytic[d]))
        rel_err = abs(g_analytic[d] - g_numeric[d]) / denom
        assert rel_err < tol, (
            f"Gradient mismatch on DOF {d} (non_cache={use_non_cache}): "
            f"analytic={g_analytic[d]:.5f}, numeric={g_numeric[d]:.5f}"
        )


@pytest.mark.oracle
@pytest.mark.parametrize("sf_name", ["vina", "vinardo"])
def test_metal_gpu_score_parity_vs_conda_vina(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
    sf_name: str,
) -> None:
    vina = pytest.importorskip("vina")
    rec_pdbqt, lig_pdbqt, center = prepared_6t41

    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")
    aff_m, inter_m, intra_m = vm.score()

    v = vina.Vina(sf_name=sf_name, cpu=1, seed=42, verbosity=0)
    v.set_receptor(str(rec_pdbqt))
    v.set_ligand_from_string(lig_pdbqt)
    v.compute_vina_maps(center=list(center), box_size=[20, 20, 20])
    e = v.score()
    aff_v, inter_v, intra_v = float(e[0]), float(e[1]), float(e[5])

    assert abs(inter_m - inter_v) < 0.01, f"[{sf_name}] GPU inter={inter_m:.5f} vs Vina={inter_v:.5f}"
    assert abs(intra_m - intra_v) < 0.01, f"[{sf_name}] GPU intra={intra_m:.5f} vs Vina={intra_v:.5f}"
    assert abs(aff_m - aff_v) < 0.01, f"[{sf_name}] GPU aff={aff_m:.5f} vs Vina={aff_v:.5f}"


@pytest.mark.oracle
def test_multidrug_gpu_docked_pose_score_parity_vs_conda_vina(
    prepared_6t41: tuple[Path, str, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    """Verify GPU-docked pose-1 scores match official CPU Vina 1.2.7 across diverse FDA drugs.

    Explicitly covers rigid drugs, terminal -OH/-SH/-NH2 rotors (0.5 torsion weight),
    1-heavy-atom ROOT compounds (CHEMBL660, CHEMBL720), flexible chains, and macrocycles/
    7+-membered rings (CHEMBL1755, CHEMBL4298138, CHEMBL2035187, CHEMBL1683590, CHEMBL18442).
    """
    import pandas as pd
    from meeko import MoleculePreparation, PDBQTWriterLegacy
    from rdkit import Chem

    from vina_metal.prep import prep_compounds

    vina = pytest.importorskip("vina")
    rec_pdbqt, _, center = prepared_6t41

    drugs_csv = DATASET_DIR / "small-molecule-drugs.csv"
    df = pd.read_csv(drugs_csv)
    target_ids = [
        "CHEMBL1098319",  # terminal -OH & -SH (TORSDOF=4, Vina N_rot=3.0)
        "CHEMBL660",      # 1-heavy-atom ROOT amine (N_rot=0.5)
        "CHEMBL720",      # 1-heavy-atom ROOT benzyl alcohol (N_rot=1.5)
        "CHEMBL417",      # flexible multi-polar rotor (N_rot=8.0 vs TORSDOF=11)
        "CHEMBL495",      # flexible drug (N_rot=14.5)
        "CHEMBL1509",     # rigid steroid (N_rot=0)
        "CHEMBL2106825",  # 1-torsion steroid
        "CHEMBL1755",     # 7-membered ring (Conivaptan)
        "CHEMBL4298138",  # macrocycle (Lorlatinib)
        "CHEMBL2035187",  # macrocycle
        "CHEMBL1683590",  # macrocycle (Eribulin)
        "CHEMBL18442",    # macrocycle
        "CHEMBL3545363",  # macrocycle (Glecaprevir)
        "CHEMBL1380",     # Abacavir
        "CHEMBL2205807",  # Abametapir
    ]
    sub_df = df[df["ChEMBL ID"].isin(target_ids)].drop_duplicates("ChEMBL ID")
    prepped = prep_compounds(sub_df, smi_col="SMILES", name_col="ChEMBL ID", seed=42, show_progress=False)
    assert len(prepped) == len(target_ids)

    out_sdf = tmp_path / "audit_panel.sdf"
    vm = VinaMetal(sf_name="vina", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.dock_batch(
        prepped,
        exhaustiveness=8,
        n_poses=2,
        sdf_out=out_sdf,
    )

    v = vina.Vina(sf_name="vina", cpu=1, seed=42, verbosity=0)
    v.set_receptor(str(rec_pdbqt))
    v.compute_vina_maps(center=list(center), box_size=[20, 20, 20])

    pose1_mols = [
        m
        for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False)
        if m is not None and m.GetProp("POSE_RANK") == "1"
    ]
    assert len(pose1_mols) == len(target_ids)

    for m in pose1_mols:
        gpu_aff = float(m.GetProp("VINA RESULT"))
        pq, ok, err = PDBQTWriterLegacy.write_string(
            MoleculePreparation(rigid_macrocycles=True).prepare(m)[0]
        )
        assert ok, err
        v.set_ligand_from_string(pq)
        cpu_aff = float(v.score()[0])
        assert abs(gpu_aff - cpu_aff) < 0.02, (
            f"Score mismatch on {m.GetProp('_Name')}: GPU={gpu_aff:.3f} vs Official CPU Vina={cpu_aff:.3f}"
        )
