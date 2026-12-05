"""SMINA built-in scoring math, numerical stability, gradients, tiled grids, autobox & hot-switching."""

from __future__ import annotations

import contextlib
import io
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner, Result
from rdkit import Chem

from vina_metal import VinaMetal
from vina_metal.atom_types import (
    SMINA_AD_SOLVATION,
    SMINA_AD_VOLUME,
    SMINA_TAXONOMY,
    SMINA_TYPE_SIZE,
    SMINA_XS_RADIUS,
    SMINA_TYPE_AliphaticCarbonXSHydrophobe,
    SMINA_TYPE_Chlorine,
    SMINA_TYPE_NitrogenXSDonor,
    SMINA_TYPE_OxygenXSAcceptor,
    triangular_pair_index,
)
from vina_metal.cli import main as cli_main
from vina_metal.dock import BatchDockResult, _compute_grid_geometry, initial_pose_vector
from vina_metal.pdbqt import parse_ligand_pdbqt, parse_receptor_pdbqt
from vina_metal.prep import (
    PreparedLigand,
    get_autobox,
    get_grid_centroid,
    prep_compounds,
)
from vina_metal.scoring import (
    AD4_SCORING_WEIGHTS,
    DKOES_FAST_WEIGHTS,
    DKOES_SCORING_WEIGHTS,
    SUPPORTED_SCORING_FUNCTIONS,
    ChargeSpec,
    ConfIndependentSpec,
    ConfIndepTerm,
    build_precalc_table,
    compute_single_point_cpu,
    eval_ad4_solvation_base,
    eval_elec_pair_cpu,
    eval_non_dir_h_bond_lj,
    eval_pair_energy_exact,
    eval_precalc_fast_cpu,
    eval_solv_q_pair_cpu,
    eval_vdw,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"
DRUGS_CSV = DATASET_DIR / "small-molecule-drugs.csv"


@pytest.fixture(scope="module")
def stratified_smina_drugs() -> list[PreparedLigand]:
    """Prepare a stratified 6-drug FDA panel once per module (rigid through >16-torsion L-BFGS)."""
    df = pd.read_csv(DRUGS_CSV)
    rot = pd.to_numeric(df["Rotatable bonds"], errors="coerce")
    sample_df = pd.concat(
        [
            df[rot == 0].head(1),
            df[(rot >= 2) & (rot <= 6)].head(2),
            df[(rot >= 9) & (rot <= 14)].head(1),
            df[(rot >= 17) & (rot <= 26)].head(2),
        ],
        ignore_index=True,
    )
    prepped = prep_compounds(
        sample_df, smi_col="SMILES", name_col="ChEMBL ID", seed=42, show_progress=False, n_jobs=1
    )
    assert len(prepped) >= 5
    return prepped


def _invoke_cli(
    runner: CliRunner,
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    *extra_args: str,
) -> Result:
    return runner.invoke(
        cli_main,
        ["--receptor", str(rec_pdbqt), "--ligand", str(lig_pdbqt), *extra_args, "--score_only"],
    )


# ============================================================================
# 1. Per-Term Reference Math & ConfIndependentSpec
# ============================================================================


def test_smina_per_term_reference_math() -> None:
    """Verify every SMINA pairwise term equation against hand-calculated reference values."""
    r = np.array([0.1, 1.0, 2.5, 4.0, 7.99, 8.01], dtype=np.float64)

    # 1a. vdw(4, 8) and vdw(6, 12): uses xs_radius (NOT ad_radius) and depth=1.0
    # C_H (xs=1.9, ad=2.0) + Cl (xs=1.8, ad=2.045) -> d0_xs = 3.7 != d0_ad = 4.045
    t_c = SMINA_TYPE_AliphaticCarbonXSHydrophobe
    t_cl = SMINA_TYPE_Chlorine
    d0_vdw = float(SMINA_XS_RADIUS[t_c] + SMINA_XS_RADIUS[t_cl])
    assert math.isclose(d0_vdw, 3.7, abs_tol=1e-12)

    vdw48 = eval_vdw(t_c, t_cl, r, i=4, j=8, cap=100.0, cutoff=8.0)
    vdw612 = eval_vdw(t_c, t_cl, r, i=6, j=12, cap=100.0, cutoff=8.0)
    expected_48 = np.where(
        r >= 8.0,
        0.0,
        np.minimum(100.0, (d0_vdw / r) ** 8 - 2.0 * (d0_vdw / r) ** 4),
    )
    expected_612 = np.where(
        r >= 8.0,
        0.0,
        np.minimum(100.0, (d0_vdw / r) ** 12 - 2.0 * (d0_vdw / r) ** 6),
    )
    np.testing.assert_allclose(vdw48, expected_48, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(vdw612, expected_612, rtol=1e-11, atol=1e-12)
    assert vdw48[0] == 100.0 and vdw612[0] == 100.0
    assert vdw48[-1] == 0.0 and vdw612[-1] == 0.0
    # Confirm exact well depth -1.0 at r = d0 for both (4, 8) and (6, 12)
    r_d0 = np.array([d0_vdw], dtype=np.float64)
    assert math.isclose(float(eval_vdw(t_c, t_cl, r_d0, i=4, j=8)[0]), -1.0, abs_tol=1e-12)
    assert math.isclose(float(eval_vdw(t_c, t_cl, r_d0, i=6, j=12)[0]), -1.0, abs_tol=1e-12)

    # 1b. non_dir_h_bond_lj: xs_radius + offset (-0.7), depth=5.0, gated by H-bond predicate
    t_nd = SMINA_TYPE_NitrogenXSDonor
    t_oa = SMINA_TYPE_OxygenXSAcceptor
    d0_hb = float(SMINA_XS_RADIUS[t_nd] + SMINA_XS_RADIUS[t_oa] - 0.7)  # 1.8 + 1.7 - 0.7 = 2.8
    assert math.isclose(d0_hb, 2.8, abs_tol=1e-12)

    r_hb = np.array([0.1, 1.0, 2.5, d0_hb, 4.0, 7.99, 8.01], dtype=np.float64)
    hb_lj = eval_non_dir_h_bond_lj(t_nd, t_oa, r_hb, offset=-0.7, cap=100.0, cutoff=8.0)
    expected_hb = np.where(
        r_hb >= 8.0,
        0.0,
        np.minimum(100.0, 5.0 * (5.0 * (d0_hb / r_hb) ** 12 - 6.0 * (d0_hb / r_hb) ** 10)),
    )
    np.testing.assert_allclose(hb_lj, expected_hb, rtol=1e-11, atol=1e-12)
    assert math.isclose(float(hb_lj[3]), -5.0, abs_tol=1e-12)
    assert math.isclose(
        AD4_SCORING_WEIGHTS["hbond_lj"] * float(hb_lj[3]),
        0.0974 * (-5.0),
        abs_tol=1e-12,
    )
    # Non-H-bond pair must evaluate identically to zero
    np.testing.assert_array_equal(
        eval_non_dir_h_bond_lj(t_c, t_oa, r_hb, offset=-0.7, cap=100.0, cutoff=8.0),
        np.zeros_like(r_hb),
    )

    # 1c. ad4_solvation: exp(-r^2 / (4 * sigma^2)), base + |q|
    s_nd, v_nd = float(SMINA_AD_SOLVATION[t_nd]), float(SMINA_AD_VOLUME[t_nd])
    s_oa, v_oa = float(SMINA_AD_SOLVATION[t_oa]), float(SMINA_AD_VOLUME[t_oa])
    for sigma, w_solv in (
        (AD4_SCORING_WEIGHTS["solvation_sigma"], AD4_SCORING_WEIGHTS["solvation"]),
        (DKOES_SCORING_WEIGHTS["solvation_sigma"], DKOES_SCORING_WEIGHTS["solvation"]),
    ):
        solv_base = eval_ad4_solvation_base(t_nd, t_oa, r, sigma=sigma, cutoff=8.0)
        exp_base = np.where(
            r >= 8.0,
            0.0,
            (s_nd * v_oa + s_oa * v_nd) * np.exp(-(r * r) / (4.0 * sigma * sigma)),
        )
        np.testing.assert_allclose(solv_base, exp_base, rtol=1e-12, atol=1e-15)

        cs_solv = ChargeSpec(
            has_solv_q=True,
            solv_weight_q=w_solv * 0.01097,
            solv_inv_4sigma2=1.0 / (4.0 * sigma * sigma),
        )
        q1, q2 = -0.45, 0.35
        for rv in r:
            got = eval_solv_q_pair_cpu(q1, v_nd, q2, v_oa, float(rv * rv), cs_solv)
            exp = (
                0.0
                if rv >= 8.0
                else w_solv
                * 0.01097
                * (abs(q1) * v_oa + abs(q2) * v_nd)
                * math.exp(-(rv * rv) / (4.0 * sigma * sigma))
            )
            assert math.isclose(got, exp, rel_tol=1e-12, abs_tol=1e-15)

    # 1d. electrostatic: w * q1 * q2 * min(cap, 1 / r), scale=1.0 (NO 332.0)
    cs_elec = ChargeSpec(
        has_elec=True,
        elec_weight=AD4_SCORING_WEIGHTS["electrostatic"],
        elec_cap=100.0,
    )
    q_pos, q_neg = 0.60, -0.50
    for rv in (0.005, 0.01, 0.1, 1.0, 2.5, 4.0, 7.99, 8.01):
        got_opp = eval_elec_pair_cpu(q_pos, q_neg, float(rv * rv), cs_elec)
        got_same = eval_elec_pair_cpu(q_pos, q_pos, float(rv * rv), cs_elec)
        radial = 0.0 if rv >= 8.0 else min(100.0, 1.0 / rv)
        assert math.isclose(got_opp, 0.1465 * q_pos * q_neg * radial, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(got_same, 0.1465 * q_pos * q_pos * radial, rel_tol=1e-12, abs_tol=1e-15)
    # Confirm symmetric radial cap on opposite charges at r = 0.005 A
    assert math.isclose(
        eval_elec_pair_cpu(q_pos, q_neg, 0.005**2, cs_elec),
        0.1465 * q_pos * q_neg * 100.0,
        rel_tol=1e-12,
    )

    # 1e. Pin hardcoded verbatim upstream preset weight literals (SMINA builtinscoring.cpp)
    # and verify exact composite pair energies against literal weights (protecting against
    # accidental weight-table edits, especially the positive hbond signs in dkoes_fast/old).
    assert AD4_SCORING_WEIGHTS == {
        "vdw": 0.1560,
        "hbond_lj": 0.0974,
        "solvation": 0.1159,
        "solvation_sigma": 3.5,
        "solvation_q": 0.01097,
        "electrostatic": 0.1465,
        "tors_add": 0.2744,
    }
    assert DKOES_SCORING_WEIGHTS == {
        "vdw": 0.009900,
        "hydrogen": -0.153055,
        "solvation": 0.048934,
        "solvation_sigma": 3.6,
        "solvation_q": 0.01097,
        "tors_sqr": 0.317267,
        "constant": -2.469020,
    }
    assert DKOES_FAST_WEIGHTS == {
        "vdw": 0.008962,
        "hydrogen": 0.387739,
        "tors_sqr": 0.285035,
        "constant": -2.467357,
    }

    ad4_got = eval_pair_energy_exact(t_nd, t_oa, r, sf_name="ad4_scoring")
    ad4_exp = (
        0.1560 * eval_vdw(t_nd, t_oa, r, i=6, j=12)
        + 0.0974 * eval_non_dir_h_bond_lj(t_nd, t_oa, r, offset=-0.7)
        + 0.1159 * eval_ad4_solvation_base(t_nd, t_oa, r, sigma=3.5)
    )
    np.testing.assert_allclose(ad4_got, ad4_exp, rtol=1e-12, atol=1e-15)

    # Verify sign-flipped non_dir_h_bond ramp across dkoes_scoring (-0.153055) vs
    # dkoes_fast (+0.387739) on H-bond pair (N_D, O_A)
    d_hb = r - float(SMINA_XS_RADIUS[t_nd] + SMINA_XS_RADIUS[t_oa])
    hb_ramp = np.where(r >= 8.0, 0.0, np.clip((0.0 - d_hb) / 0.7, 0.0, 1.0))
    vdw48_hb = eval_vdw(t_nd, t_oa, r, i=4, j=8)
    np.testing.assert_allclose(
        eval_pair_energy_exact(t_nd, t_oa, r, sf_name="dkoes_scoring"),
        0.009900 * vdw48_hb
        + (-0.153055) * hb_ramp
        + 0.048934 * eval_ad4_solvation_base(t_nd, t_oa, r, sigma=3.6),
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        eval_pair_energy_exact(t_nd, t_oa, r, sf_name="dkoes_fast"),
        0.008962 * vdw48_hb + 0.387739 * hb_ramp,
        rtol=1e-12,
        atol=1e-15,
    )


def test_conf_independent_spec_reference_math() -> None:
    """Verify ConfIndependentSpec and every preset's conformation-independent formula."""
    e = -7.5
    n_tors = 6.5

    # Direct ConfIndependentSpec tests
    spec_sqr = ConfIndependentSpec(
        terms=(ConfIndepTerm("num_tors_sqr", 0.317267), ConfIndepTerm("constant_term", -2.469020))
    )
    assert math.isclose(
        spec_sqr.evaluate(e, n_tors),
        e + 0.02 * 0.317267 * (n_tors**2) - 2.469020,
        rel_tol=1e-12,
    )

    # Every built-in preset table
    t_vina = build_precalc_table("vina")
    t_def = build_precalc_table("default")
    t_vin = build_precalc_table("vinardo")
    t_ad4 = build_precalc_table("ad4_scoring")
    t_dk = build_precalc_table("dkoes_scoring")
    t_fast = build_precalc_table("dkoes_fast")

    assert math.isclose(t_vina.eval_affinity(e, n_tors), e / (1.0 + 0.05846 * n_tors), rel_tol=1e-12)
    assert t_def.eval_affinity(e, n_tors) == t_vina.eval_affinity(e, n_tors)
    assert math.isclose(t_vin.eval_affinity(e, n_tors), e / (1.0 + 0.05846 * n_tors), rel_tol=1e-12)
    assert math.isclose(
        t_ad4.eval_affinity(e, n_tors),
        e + 0.2744 * n_tors,
        rel_tol=1e-12,
    )
    assert math.isclose(
        t_dk.eval_affinity(e, n_tors),
        e + 0.02 * 0.317267 * (n_tors**2) - 2.469020,
        rel_tol=1e-12,
    )
    assert math.isclose(
        t_fast.eval_affinity(e, n_tors),
        e + 0.02 * 0.285035 * (n_tors**2) - 2.467357,
        rel_tol=1e-12,
    )


# ============================================================================
# 2. Extreme Clash float32 Numerical Stability
# ============================================================================


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring"])
def test_smina_extreme_clash_float32_stability(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify zero NaN/Inf in energies, gradients, and coords under r < 0.3 A extreme clashes."""
    _, _, _, _, cache_dir = prepared_6t41_files

    # Synthetic charged receptor + flexible charged ligand placed with direct r < 0.25 A overlaps
    rec_pdbqt = (
        "ATOM      1  N1  RES A   1       0.000   0.000   0.000  1.00  0.00    -0.650 N \n"
        "ATOM      2  HD1 RES A   1       0.000   0.000   1.000  1.00  0.00     0.350 HD\n"
        "ATOM      3  O1  RES A   1       2.000   0.000   0.000  1.00  0.00    -0.750 OA\n"
        "ATOM      4  C1  RES A   1       0.000   2.000   0.000  1.00  0.00     0.800 C \n"
    )
    lig_pdbqt = (
        "ROOT\n"
        "ATOM      1  O1  LIG A   1       0.050   0.020   0.000  1.00  0.00     0.750 OA\n"
        "ATOM      2  C1  LIG A   1       1.850   0.050   0.000  1.00  0.00    -0.550 C \n"
        "ENDROOT\n"
        "BRANCH   2   3\n"
        "ATOM      3  N1  LIG A   1       0.020   2.150   0.050  1.00  0.00    -0.700 N \n"
        "ATOM      4  HD1 LIG A   1       0.020   2.150   1.050  1.00  0.00     0.400 HD\n"
        "ENDBRANCH   2   3\n"
        "TORSDOF 1\n"
    )

    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor_from_string(rec_pdbqt)
    vm.compute_vina_maps(center=(1.0, 1.0, 0.5), box_size=(12.0, 12.0, 12.0))
    vm.set_ligand_from_string(lig_pdbqt, name="clash_lig")
    lig = parse_ligand_pdbqt(lig_pdbqt, is_string=True, name="clash_lig")

    # Build poses at r = 0.00, 0.05, 0.15, 0.25 A clash offsets
    base = initial_pose_vector(lig, 7 + lig.num_torsions)
    poses = np.stack(
        [
            base,
            base + np.array([-0.05, -0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            base + np.array([0.10, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], dtype=np.float32),
            base + np.array([0.20, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5], dtype=np.float32),
        ],
        axis=0,
    )
    lids = np.zeros(len(poses), dtype=np.int32)

    for use_non_cache in (True, False):
        energies, grads, coords = vm.score_pose_batch_gpu(
            [lig], lids, poses, v_curl=1000.0, use_non_cache=use_non_cache
        )
        assert np.isfinite(energies).all(), f"[{sf_name} nc={use_non_cache}] non-finite energies"
        assert np.isfinite(grads).all(), f"[{sf_name} nc={use_non_cache}] non-finite grads"
        assert np.isfinite(coords).all(), f"[{sf_name} nc={use_non_cache}] non-finite coords"

        vm.set_ligand_from_string(lig_pdbqt, name="clash_lig")
        opt = vm.optimize(max_steps=40, use_non_cache=use_non_cache)
        assert np.isfinite(opt).all(), f"[{sf_name} nc={use_non_cache}] non-finite optimize: {opt}"
        assert len(vm._poses) == 1 and np.isfinite(vm._poses[0].coords).all()


# ============================================================================
# 3. Analytical vs Central Finite-Difference Gradients (All DOFs)
# ============================================================================


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring", "dkoes_fast"])
@pytest.mark.parametrize("use_non_cache", [False, True])
def test_smina_analytical_gradients_vs_finite_difference(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    quat_increment: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sf_name: str,
    use_non_cache: bool,
) -> None:
    """Verify analytical GPU gradients vs central finite differences across all DOFs."""
    rec_pdbqt, _, lig_pdbqt, center, cache_dir = prepared_6t41_files
    lig = parse_ligand_pdbqt(lig_pdbqt, is_string=True, name="6t41")
    pose_stride = 7 + lig.num_torsions
    dof = 6 + lig.num_torsions

    # Realistic pocket perturbation so all DOFs (translation, quaternion, torsions) have
    # strong non-zero gradients without hitting r < 0.5 A steric-clash curvature kinks.
    base_pose = initial_pose_vector(lig, pose_stride).astype(np.float64)
    base_pose[0:3] += np.array([0.12, -0.08, 0.06])
    base_pose[3:7] = quat_increment(base_pose[3:7], np.array([0.05, -0.04, 0.06]))
    for t in range(lig.num_torsions):
        base_pose[7 + t] = 0.1 * (t + 1)

    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    if use_non_cache:
        # SMINA terms (especially ad4_solvation and electrostatic) are non-zero up to the
        # hard r = 8.0 A cutoff. Exclude only receptor atoms in the [7.90, 8.10] A shell
        # around base_pose (>95% of 6T41 atoms retained) so ±h central finite differences
        # do not straddle the Heaviside cutoff step discontinuity.
        vm.set_receptor(rec_pdbqt)
        vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
        _, _, c_base = vm.score_pose_batch_gpu(
            [lig],
            np.array([0], dtype=np.int32),
            base_pose[None, :].astype(np.float32),
            v_curl=1000.0,
            use_non_cache=True,
        )
        base_coords = c_base[0, : lig.num_atoms].astype(np.float64)
        kept_lines = []
        for line in rec_pdbqt.read_text(encoding="utf-8").splitlines():
            if line.startswith(("ATOM  ", "HETATM")):
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
                dists = np.linalg.norm(base_coords - xyz[None, :], axis=1)
                if np.all((dists < 7.90) | (dists > 8.10)):
                    kept_lines.append(line)
        assert len(kept_lines) > 3000
        vm.set_receptor_from_string("\n".join(kept_lines) + "\n")
    else:
        vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])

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
                p[3:7] = quat_increment(p[3:7], rot)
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

    assert float(np.linalg.norm(g_analytic)) > 0.25, "Expected non-trivial gradient norm"

    cos_sim = float(
        np.dot(g_analytic, g_numeric)
        / max(1e-12, float(np.linalg.norm(g_analytic) * np.linalg.norm(g_numeric)))
    )
    assert cos_sim > 0.999, (
        f"[{sf_name} non_cache={use_non_cache}] Gradient cosine similarity too low: {cos_sim}"
    )

    tol = 4e-2 if use_non_cache else 1.5e-2
    for d in range(dof):
        denom = max(1.0, abs(g_numeric[d]), abs(g_analytic[d]))
        rel_err = abs(g_analytic[d] - g_numeric[d]) / denom
        assert rel_err < tol, (
            f"[{sf_name} non_cache={use_non_cache}] Gradient mismatch on DOF {d}: "
            f"analytic={g_analytic[d]:.5f}, numeric={g_numeric[d]:.5f}"
        )


# ============================================================================
# 4. Tiled GPU Grid Parity (>19 SMINA Types + d_grid + e_grid)
# ============================================================================


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring", "dkoes_fast"])
def test_smina_tiled_affinity_and_charge_grids_match_cpu(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Compare tiled 26-type SMINA grids + d_grid/e_grid against CPU across 200 random voxels."""
    rec_pdbqt, _, _, center, cache_dir = prepared_6t41_files
    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    type_grids, charge_grids = vm.compute_vina_maps(
        center=center,
        box_size=[20.0, 20.0, 20.0],
        return_charge_grids=True,
    )
    assert vm.grid_dims is not None and vm.grid_origin is not None
    nx, ny, nz = vm.grid_dims
    assert type_grids.shape == (SMINA_TYPE_SIZE, nx, ny, nz)
    assert np.isfinite(type_grids).all()

    table = build_precalc_table(sf_name)
    cs = table.charge_spec
    expected_keys: set[str] = set()
    if cs is not None and cs.has_solv_q:
        expected_keys.add("d_grid")
    if cs is not None and cs.has_elec:
        expected_keys.add("e_grid")
    assert set(charge_grids.keys()) == expected_keys
    for arr in charge_grids.values():
        assert arr.shape == (nx, ny, nz) and np.isfinite(arr).all()

    # Build flat channel list covering all 26 type channels + optional d_grid + e_grid
    channel_names: list[int | str] = list(range(SMINA_TYPE_SIZE))
    if "d_grid" in charge_grids:
        channel_names.append("d_grid")
    if "e_grid" in charge_grids:
        channel_names.append("e_grid")

    rec = parse_receptor_pdbqt(rec_pdbqt)
    rec_coords, rec_types, rec_charges = rec.heavy_atoms_for("smina")
    rec_coords_f64 = rec_coords.astype(np.float64)
    rec_charges_f64 = rec_charges.astype(np.float64)
    vols = SMINA_TAXONOMY.ad_volume
    assert vols is not None

    ox, oy, oz = vm.grid_origin
    spacing = 0.375
    rng = np.random.default_rng(2026)

    max_abs_err = 0.0
    for sample_idx in range(200):
        # Guarantee every channel (including second-tile types 19..25, d_grid, e_grid) is sampled
        ch = channel_names[sample_idx] if sample_idx < len(channel_names) else channel_names[
            int(rng.integers(0, len(channel_names)))
        ]
        ix = int(rng.integers(0, nx))
        iy = int(rng.integers(0, ny))
        iz = int(rng.integers(0, nz))
        pos = np.array([ox + ix * spacing, oy + iy * spacing, oz + iz * spacing], dtype=np.float64)

        diffs = rec_coords_f64 - pos[None, :]
        r2s = np.sum(diffs * diffs, axis=1)

        if isinstance(ch, int):
            cpu_val = 0.0
            for rj in np.where(r2s < table.cutoff_sq)[0]:
                pidx = triangular_pair_index(ch, int(rec_types[rj]), table.num_types)
                cpu_val += eval_precalc_fast_cpu(table, pidx, float(r2s[rj]))
            if cs is not None and cs.has_solv_q:
                mask_s = r2s < table.cutoff_sq
                cpu_val += float(
                    np.sum(
                        vols[ch]
                        * np.abs(rec_charges_f64[mask_s])
                        * cs.solv_weight_q
                        * np.exp(-r2s[mask_s] * cs.solv_inv_4sigma2)
                    )
                )
            gpu_val = float(type_grids[ch, ix, iy, iz])
        elif ch == "d_grid":
            assert cs is not None
            mask_s = r2s < table.cutoff_sq
            cpu_val = float(
                np.sum(
                    vols[rec_types[mask_s]]
                    * cs.solv_weight_q
                    * np.exp(-r2s[mask_s] * cs.solv_inv_4sigma2)
                )
            )
            gpu_val = float(charge_grids["d_grid"][ix, iy, iz])
        else:
            assert cs is not None
            mask_e = r2s < table.cutoff_sq
            r_pow = np.sqrt(r2s[mask_e])
            inv_r = np.where(r_pow <= 1e-6, cs.elec_cap, np.minimum(cs.elec_cap, 1.0 / r_pow))
            cpu_val = float(np.sum(cs.elec_weight * rec_charges_f64[mask_e] * inv_r))
            gpu_val = float(charge_grids["e_grid"][ix, iy, iz])

        max_abs_err = max(max_abs_err, abs(gpu_val - cpu_val))

    assert max_abs_err < 1e-3, f"[{sf_name}] Tiled GPU vs CPU grid max error too high: {max_abs_err}"


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring"])
def test_return_grids_without_charge_grids_backward_compat(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify return_grids=True, return_charge_grids=False returns a plain 4D type-grid array."""
    rec_pdbqt, _, _, center, cache_dir = prepared_6t41_files
    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)

    grids = vm.compute_vina_maps(
        center=center,
        box_size=[12.0, 12.0, 12.0],
        return_grids=True,
        return_charge_grids=False,
    )
    assert isinstance(grids, np.ndarray) and vm.grid_dims is not None
    assert grids.shape == (SMINA_TYPE_SIZE, *vm.grid_dims)
    assert np.isfinite(grids).all()

    sub_grids = vm.compute_vina_maps(
        center=center,
        box_size=[12.0, 12.0, 12.0],
        atom_types=[0, 2],
        return_grids=True,
        return_charge_grids=False,
    )
    assert isinstance(sub_grids, np.ndarray)
    assert sub_grids.shape == (2, *vm.grid_dims)


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring"])
def test_smina_charge_grid_vs_non_cache_single_point_parity(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify trilinear charge grids (d_grid + e_grid) converge quadratically to exact non_cache."""
    rec_pdbqt, _, lig_pdbqt, center, cache_dir = prepared_6t41_files
    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")

    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0], spacing=0.375)
    s_exact = vm.score(use_non_cache=True)
    s_grid_coarse = vm.score(use_non_cache=False)
    assert np.isfinite(s_exact).all() and np.isfinite(s_grid_coarse).all()
    # Intramolecular energy is always exact pairwise -> matches within float32 tolerance
    assert abs(s_exact[2] - s_grid_coarse[2]) < 1e-4

    err_coarse = abs(float(s_exact[0] - s_grid_coarse[0]))
    rel_coarse = err_coarse / max(1.0, abs(float(s_exact[0])))
    assert rel_coarse < 0.05, (
        f"[{sf_name}] 0.375 A grid={s_grid_coarse[0]:.4f} vs exact={s_exact[0]:.4f} (rel={rel_coarse:.3%})"
    )

    # Halving grid spacing (0.375 -> 0.1875 A) must exhibit O(dx^2) ~4x error reduction
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0], spacing=0.1875)
    s_grid_fine = vm.score(use_non_cache=False)
    err_fine = abs(float(s_exact[0] - s_grid_fine[0]))
    assert err_fine < 0.25, f"[{sf_name}] 0.1875 A grid={s_grid_fine[0]:.4f} vs exact={s_exact[0]:.4f}"
    if err_coarse > 0.05:
        assert err_fine < 0.4 * err_coarse, (
            f"[{sf_name}] expected quadratic grid convergence: err(0.375)={err_coarse:.4f}, err(0.1875)={err_fine:.4f}"
        )


# ============================================================================
# 5. Smoke, CPU Parity, Determinism, Stratified Batch & CLI Tests
# ============================================================================


def test_default_alias_equals_vina_bit_for_bit(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
) -> None:
    """Assert 'default' canonicalizes to 'vina' and matches bit-for-bit across all operations."""
    rec_pdbqt, _, lig_pdbqt, center, cache_dir = prepared_6t41_files

    vm_def = VinaMetal(sf_name="default", seed=42, cache_dir=cache_dir)
    vm_vina = VinaMetal(sf_name="vina", seed=42, cache_dir=cache_dir)
    assert vm_def.sf_name == "vina"

    for vm in (vm_def, vm_vina):
        vm.set_receptor(rec_pdbqt)
        vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
        vm.set_ligand_from_string(lig_pdbqt, name="6t41")

    np.testing.assert_array_equal(vm_def.score(use_non_cache=True), vm_vina.score(use_non_cache=True))
    np.testing.assert_array_equal(vm_def.score(use_non_cache=False), vm_vina.score(use_non_cache=False))

    p_def = vm_def.dock(exhaustiveness=2, n_poses=3, num_chains=48, mc_steps=10)
    p_vina = vm_vina.dock(exhaustiveness=2, n_poses=3, num_chains=48, mc_steps=10)
    assert len(p_def) == len(p_vina) >= 1
    np.testing.assert_array_equal([p.affinity for p in p_def], [p.affinity for p in p_vina])
    np.testing.assert_array_equal(p_def[0].coords, p_vina[0].coords)


@pytest.mark.parametrize("sf_name", SUPPORTED_SCORING_FUNCTIONS)
def test_gpu_score_matches_cpu_reference_all_presets(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify GPU non_cache score() matches float64 CPU reference (< 1e-3) for all 6 presets."""
    rec_pdbqt, _, lig_pdbqt, center, cache_dir = prepared_6t41_files
    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_string(lig_pdbqt, name="6t41")
    gpu_aff, gpu_inter, gpu_intra = vm.score(use_non_cache=True)

    rec = parse_receptor_pdbqt(rec_pdbqt)
    lig = parse_ligand_pdbqt(lig_pdbqt, is_string=True, name="6t41")
    tax = vm._table.taxonomy
    rc, rt, rq = rec.heavy_atoms_for(tax)
    lt = lig.smina_types if tax == "smina" else lig.xs_types
    li = lig.intra_pairs_for(tax)
    cpu_aff, cpu_inter, cpu_intra = compute_single_point_cpu(
        receptor_coords=rc,
        receptor_xs=rt,
        ligand_coords=lig.orig_coords,
        ligand_xs=lt,
        intra_pairs=li,
        table=vm._table,
        num_movable_torsions=lig.num_movable_torsions,
        receptor_charges=rq,
        ligand_charges=lig.charges,
    )
    assert abs(gpu_inter - cpu_inter) < 1e-3, f"[{sf_name}] inter GPU={gpu_inter} vs CPU={cpu_inter}"
    assert abs(gpu_intra - cpu_intra) < 1e-3, f"[{sf_name}] intra GPU={gpu_intra} vs CPU={cpu_intra}"
    assert abs(gpu_aff - cpu_aff) < 1e-3, f"[{sf_name}] aff GPU={gpu_aff} vs CPU={cpu_aff}"


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring", "dkoes_fast"])
def test_smina_seeded_determinism_and_optimize_monotone(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify monotonic optimize() energy reduction and bit-reproducible seeded docking."""
    rec_pdbqt, _, lig_pdbqt, center, cache_dir = prepared_6t41_files

    def _run() -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray]:
        vm = VinaMetal(sf_name=sf_name, seed=2025, optimizer="bfgs", cache_dir=cache_dir)
        vm.set_receptor(rec_pdbqt)
        vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
        vm.set_ligand_from_string(lig_pdbqt, name="6t41")
        before = vm.score(use_non_cache=True)
        after = vm.optimize(use_non_cache=True)

        vm.set_ligand_from_string(lig_pdbqt, name="6t41")
        poses = vm.dock(exhaustiveness=2, n_poses=3, num_chains=48, mc_steps=12)
        assert len(poses) >= 1
        return before, after, [p.affinity for p in poses], poses[0].coords

    b1, a1, aff1, c1 = _run()
    assert (a1[1] + a1[2]) <= (b1[1] + b1[2]) + 1e-4, (
        f"[{sf_name}] optimize() increased total energy: {b1[1] + b1[2]:.4f} -> {a1[1] + a1[2]:.4f}"
    )

    _, _, aff2, c2 = _run()
    np.testing.assert_allclose(aff1, aff2, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(c1, c2, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("sf_name", ["ad4_scoring", "dkoes_scoring", "dkoes_fast"])
def test_smina_stratified_batch_docking_with_lbfgs_ligands(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    stratified_smina_drugs: list[PreparedLigand],
    tmp_path: Path,
    sf_name: str,
) -> None:
    """Verify dock_batch() on a stratified FDA drug sample including >16-torsion L-BFGS ligands."""
    rec_pdbqt, _, _, center, cache_dir = prepared_6t41_files
    out_sdf = tmp_path / f"batch_{sf_name}.sdf"
    vm = VinaMetal(sf_name=sf_name, seed=42, optimizer="bfgs", cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])

    results = vm.dock_batch(
        stratified_smina_drugs,
        exhaustiveness=2,
        n_poses=2,
        chains_per_ligand=32,
        mc_steps=10,
        sdf_out=out_sdf,
    )
    assert len(results) == len(stratified_smina_drugs)
    assert any(r.ligand.num_torsions > 16 for r in results), "Expected >16 torsion L-BFGS ligand"
    for r in results:
        assert len(r.poses) >= 1 and r.best_affinity is not None and math.isfinite(r.best_affinity)

    assert list(tmp_path.glob("*.pdbqt")) == []
    assert out_sdf.is_file()
    mols = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(mols) >= len(results)


@pytest.mark.parametrize("bad_sf", ["smina", "gnina", "unknown_sf", "dkoes_scoring_old"])
def test_unknown_scoring_presets_rejected(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    bad_sf: str,
) -> None:
    """Verify unsupported presets (including removed dkoes_scoring_old) fail cleanly on API & CLI."""
    rec_pdbqt, lig_pdbqt, _, _, _ = prepared_6t41_files
    with pytest.raises(ValueError, match="Unsupported scoring function"):
        VinaMetal(sf_name=bad_sf)

    res = _invoke_cli(
        CliRunner(), rec_pdbqt, lig_pdbqt, "--autobox_ligand", str(LIGAND_SDF), "--scoring", bad_sf
    )
    assert res.exit_code != 0 and "Invalid value for '--scoring'" in res.output


@pytest.mark.parametrize("sf_name", ["default", "ad4_scoring", "dkoes_scoring", "DKOES_FAST"])
def test_cli_valid_scoring_presets(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
) -> None:
    """Verify CLI --scoring works across SMINA presets (including case-insensitive names)."""
    rec_pdbqt, lig_pdbqt, _, _, _ = prepared_6t41_files
    res = _invoke_cli(
        CliRunner(), rec_pdbqt, lig_pdbqt, "--autobox_ligand", str(LIGAND_SDF), "--scoring", sf_name
    )
    assert res.exit_code == 0 and "Affinity:" in res.output, res.output


def test_cli_yaml_scoring_validation(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    tmp_path: Path,
) -> None:
    """Verify YAML config scoring validation for both valid and invalid preset names."""
    rec_pdbqt, lig_pdbqt, _, _, _ = prepared_6t41_files
    runner = CliRunner()

    for sf, ok in (("smina", False), ("dkoes_scoring_old", False), ("ad4_scoring", True)):
        cfg = tmp_path / f"{sf}.yaml"
        cfg.write_text(
            f"receptor: {rec_pdbqt}\n"
            f"ligand: {lig_pdbqt}\n"
            f"autobox_ligand: {LIGAND_SDF}\n"
            f"scoring: {sf}\n"
            "score_only: true\n",
            encoding="utf-8",
        )
        res = runner.invoke(cli_main, ["--config", str(cfg)])
        if ok:
            assert res.exit_code == 0 and "Affinity:" in res.output, res.output
        else:
            assert res.exit_code != 0 and "Invalid value for '--scoring'" in res.output


# ============================================================================
# 6. get_autobox, --autobox_add, set_scoring_function() Hot-Switching & Warnings
# ============================================================================


def test_get_autobox_sdf_pdbqt_and_validation(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    tmp_path: Path,
) -> None:
    """Verify get_autobox() geometry on .sdf/.pdbqt, validation errors, and get_grid_centroid()."""
    _, lig_pdbqt, _, _, _ = prepared_6t41_files

    # Exact SDF bounding box check
    mol = next(m for m in Chem.SDMolSupplier(str(LIGAND_SDF), sanitize=False, removeHs=False) if m is not None)
    sdf_pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    exp_center = 0.5 * (sdf_pos.min(axis=0) + sdf_pos.max(axis=0))
    exp_span = sdf_pos.max(axis=0) - sdf_pos.min(axis=0)

    for pad in (0.0, 4.0, 6.0):
        c, s = get_autobox(LIGAND_SDF, autobox_add=pad)
        np.testing.assert_allclose(c, exp_center, atol=1e-6)
        np.testing.assert_allclose(s, exp_span + 2.0 * pad, atol=1e-6)

    # Exact PDBQT bounding box check
    lm = parse_ligand_pdbqt(lig_pdbqt)
    p_center = 0.5 * (lm.orig_coords.min(axis=0) + lm.orig_coords.max(axis=0))
    p_span = lm.orig_coords.max(axis=0) - lm.orig_coords.min(axis=0)
    pc, ps = get_autobox(lig_pdbqt, autobox_add=3.5)
    np.testing.assert_allclose(pc, p_center, atol=1e-6)
    np.testing.assert_allclose(ps, p_span + 7.0, atol=1e-6)

    # Multi-model PDBQT stops at first ENDMDL
    mm_pdbqt = tmp_path / "multi.pdbqt"
    mm_pdbqt.write_text(
        "MODEL 1\n"
        "ATOM      1  C1  LIG A   1       1.000   2.000   3.000  1.00  0.00     0.000 C \n"
        "ATOM      2  C2  LIG A   1       5.000   6.000   9.000  1.00  0.00     0.000 C \n"
        "ENDMDL\n"
        "MODEL 2\n"
        "ATOM      1  C1  LIG A   1     100.000 100.000 100.000  1.00  0.00     0.000 C \n"
        "ENDMDL\n",
        encoding="utf-8",
    )
    mc, ms = get_autobox(mm_pdbqt, autobox_add=2.0)
    np.testing.assert_allclose(mc, (3.0, 4.0, 6.0), atol=1e-6)
    np.testing.assert_allclose(ms, (8.0, 8.0, 10.0), atol=1e-6)

    # Validation errors
    for bad_add in (-0.1, -4.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="autobox_add"):
            get_autobox(LIGAND_SDF, autobox_add=bad_add)

    with pytest.raises(FileNotFoundError):
        get_autobox(tmp_path / "does_not_exist.sdf")

    bad_ext = tmp_path / "lig.mol2"
    bad_ext.write_text("dummy", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported autobox ligand format"):
        get_autobox(bad_ext)

    empty_sdf = tmp_path / "empty.sdf"
    empty_sdf.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        get_autobox(empty_sdf)
    with pytest.raises(ValueError):
        get_grid_centroid(empty_sdf)

    blank_sdf = tmp_path / "blank.sdf"
    blank_sdf.write_text("\n$$$$\n", encoding="utf-8")
    with pytest.raises(ValueError):
        get_autobox(blank_sdf)

    empty_pdbqt = tmp_path / "empty.pdbqt"
    empty_pdbqt.write_text("REMARK empty\n", encoding="utf-8")
    with pytest.raises(ValueError):
        get_autobox(empty_pdbqt)

    # Unchanged get_grid_centroid() behavior (heavy-atom centroid)
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    np.testing.assert_allclose(get_grid_centroid(LIGAND_SDF), sdf_pos[heavy_idx].mean(axis=0), atol=1e-5)


def test_cli_and_yaml_autobox_add_behavior(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    tmp_path: Path,
) -> None:
    """Verify SMINA-style --autobox_ligand / --autobox_add rules on CLI and YAML configs."""
    rec_pdbqt, lig_pdbqt, _, center, _ = prepared_6t41_files
    runner = CliRunner()

    ab4_c, ab4_s = get_autobox(LIGAND_SDF, autobox_add=4.0)
    _, ab6_s = get_autobox(LIGAND_SDF, autobox_add=6.0)
    pab4_c, pab4_s = get_autobox(lig_pdbqt, autobox_add=4.0)

    _, dims_20, _ = _compute_grid_geometry(center, (20.0, 20.0, 20.0))
    _, dims_ab4, _ = _compute_grid_geometry(ab4_c, ab4_s)
    _, dims_ab6, _ = _compute_grid_geometry(ab4_c, ab6_s)
    _, dims_pab4, _ = _compute_grid_geometry(pab4_c, pab4_s)
    _, dims_ov_x, _ = _compute_grid_geometry(ab4_c, (25.0, ab4_s[1], ab4_s[2]))
    _, dims_ov_y, _ = _compute_grid_geometry(ab4_c, (ab4_s[0], 26.0, ab4_s[2]))
    assert dims_ab4 != dims_20

    center_args = (
        "--center_x",
        f"{center[0]:.4f}",
        "--center_y",
        f"{center[1]:.4f}",
        "--center_z",
        f"{center[2]:.4f}",
    )
    empty_sdf = tmp_path / "empty_cli.sdf"
    empty_sdf.write_text("", encoding="utf-8")

    # Direct CLI autobox cases: (extra_args, expected_exit_code, expected_substring)
    cli_cases: list[tuple[tuple[str, ...], int, str]] = [
        (center_args, 0, str(dims_20)),
        ((*center_args, "--autobox_add", "6.0"), 2, "--autobox_add requires --autobox_ligand"),
        (("--autobox_ligand", str(LIGAND_SDF)), 0, str(dims_ab4)),
        (("--autobox_ligand", str(lig_pdbqt)), 0, str(dims_pab4)),
        (("--autobox_ligand", str(LIGAND_SDF), "--autobox_add", "6.0"), 0, str(dims_ab6)),
        (("--autobox_ligand", str(LIGAND_SDF), "--size_x", "25.0"), 0, str(dims_ov_x)),
        (("--autobox_ligand", str(LIGAND_SDF), "--autobox_add", "-1.0"), 2, "'--autobox_add'"),
        (("--autobox_ligand", str(empty_sdf)), 2, "'--autobox_ligand'"),
        (("--autobox_ligand", str(tmp_path)), 2, "is a directory"),
    ]
    for extra_args, exp_code, exp_sub in cli_cases:
        res = _invoke_cli(runner, rec_pdbqt, lig_pdbqt, *extra_args)
        assert res.exit_code == exp_code and exp_sub in res.output, (
            f"args={extra_args}: code={res.exit_code} output={res.output}"
        )

    # YAML autobox_add without autobox_ligand -> UsageError (exit 2)
    yaml_err = tmp_path / "autobox_add_no_lig.yaml"
    yaml_err.write_text(
        f"receptor: {rec_pdbqt}\n"
        f"ligand: {lig_pdbqt}\n"
        f"center_x: {center[0]:.4f}\n"
        f"center_y: {center[1]:.4f}\n"
        f"center_z: {center[2]:.4f}\n"
        "autobox_add: 6.0\n"
        "score_only: true\n",
        encoding="utf-8",
    )
    r_err_yaml = runner.invoke(cli_main, ["--config", str(yaml_err)])
    assert r_err_yaml.exit_code == 2 and "--autobox_add requires --autobox_ligand" in r_err_yaml.output

    # YAML size_x/y/z: 20.0 + autobox_ligand -> autoboxed; CLI --size_y overrides Y only
    yaml_ab = tmp_path / "yaml_ab.yaml"
    yaml_ab.write_text(
        f"receptor: {rec_pdbqt}\n"
        f"ligand: {lig_pdbqt}\n"
        f"autobox_ligand: {LIGAND_SDF}\n"
        "size_x: 20.0\n"
        "size_y: 20.0\n"
        "size_z: 20.0\n"
        "scoring: dkoes_scoring\n"
        "score_only: true\n",
        encoding="utf-8",
    )
    r_yaml_ab = runner.invoke(cli_main, ["--config", str(yaml_ab)])
    assert r_yaml_ab.exit_code == 0 and str(dims_ab4) in r_yaml_ab.output, r_yaml_ab.output

    r_yaml_ov_y = runner.invoke(cli_main, ["--config", str(yaml_ab), "--size_y", "26.0"])
    assert r_yaml_ov_y.exit_code == 0 and str(dims_ov_y) in r_yaml_ov_y.output, r_yaml_ov_y.output


@pytest.fixture(scope="module")
def _smina_fresh_baselines(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[float, np.ndarray]]]:
    """Compute fresh-instance reference scores and top poses once for hot-switching parity tests."""
    rec_pdbqt, _, lig_str, center, cache_dir = prepared_6t41_files
    fresh_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    fresh_dock: dict[str, tuple[float, np.ndarray]] = {}
    for sf in ("vina", "ad4_scoring", "dkoes_scoring", "dkoes_fast"):
        vf = VinaMetal(sf_name=sf, seed=77, cache_dir=cache_dir)
        vf.set_receptor(rec_pdbqt)
        vf.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
        vf.set_ligand_from_string(lig_str, name="6t41")
        fresh_scores[sf] = (vf.score(use_non_cache=True), vf.score(use_non_cache=False))
        poses_f = vf.dock(exhaustiveness=2, n_poses=3, num_chains=32, mc_steps=6)
        fresh_dock[sf] = (poses_f[0].affinity, poses_f[0].coords)
    return fresh_scores, fresh_dock


def test_hot_switching_single_ligand_api(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    _smina_fresh_baselines: tuple[
        dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[float, np.ndarray]]
    ],
) -> None:
    """Verify single-ligand set_scoring_function() hot-switching parity across score() and dock()."""
    rec_pdbqt, _, lig_str, center, cache_dir = prepared_6t41_files
    fresh_scores, fresh_dock = _smina_fresh_baselines

    # Start from a subset atom_types=[0, 1] grid to ensure hot-switching rebuilds full taxonomy maps
    vm = VinaMetal(sf_name="vina", seed=77, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0], atom_types=[0, 1])

    for sf in ("ad4_scoring", "dkoes_scoring", "dkoes_fast", "vina", "ad4_scoring"):
        vm.set_ligand_from_string(lig_str, name="6t41")
        vm.set_scoring_function(sf)
        np.testing.assert_allclose(vm.score(use_non_cache=True), fresh_scores[sf][0], atol=1e-6)
        np.testing.assert_allclose(vm.score(use_non_cache=False), fresh_scores[sf][1], atol=1e-6)

        vm.set_ligand_from_string(lig_str, name="6t41")
        poses_h = vm.dock(exhaustiveness=2, n_poses=3, num_chains=32, mc_steps=6)
        np.testing.assert_allclose(poses_h[0].affinity, fresh_dock[sf][0], atol=1e-6)
        np.testing.assert_allclose(poses_h[0].coords, fresh_dock[sf][1], atol=1e-5)

    # Away-and-back switch without intermediate map build must still rebuild cleanly
    vm.set_scoring_function("vina")
    vm.set_scoring_function("ad4_scoring")
    vm.set_scoring_function("vina")
    vm.set_ligand_from_string(lig_str, name="6t41")
    np.testing.assert_allclose(vm.score(use_non_cache=False), fresh_scores["vina"][1], atol=1e-6)


def test_hot_switching_batch_and_crystal_check_api(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    _smina_fresh_baselines: tuple[
        dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[float, np.ndarray]]
    ],
) -> None:
    """Verify set_scoring_function() hot-switching before batch dock() + crystal_lig check and dock_batch()."""
    rec_pdbqt, lig_pdbqt, _, center, cache_dir = prepared_6t41_files
    fresh_scores, _ = _smina_fresh_baselines

    vm_batch = VinaMetal(sf_name="vina", seed=77, cache_dir=cache_dir)
    vm_batch.set_scoring_function("ad4_scoring")
    buf_ad4 = io.StringIO()
    with contextlib.redirect_stdout(buf_ad4):
        res_ad4 = vm_batch.dock(
            receptor=rec_pdbqt,
            to_dock=[lig_pdbqt],
            centroid=center,
            crystal_lig=lig_pdbqt,
            exhaustiveness=2,
            pose_number=2,
            num_chains=32,
            mc_steps=6,
            show_progress=False,
        )
    assert f"{fresh_scores['ad4_scoring'][0][0]:.3f}" in buf_ad4.getvalue()
    assert res_ad4[0].best_affinity is not None

    # Second batch call omitting centroid after switching SF -> auto-rebuilds from _last_map_*
    vm_batch.set_scoring_function("dkoes_scoring")
    buf_dk = io.StringIO()
    with contextlib.redirect_stdout(buf_dk):
        res_dk = vm_batch.dock(
            to_dock=[lig_pdbqt],
            crystal_lig=lig_pdbqt,
            exhaustiveness=2,
            pose_number=2,
            num_chains=32,
            mc_steps=6,
            show_progress=False,
        )
    assert f"{fresh_scores['dkoes_scoring'][0][0]:.3f}" in buf_dk.getvalue()

    vm_dk_fresh = VinaMetal(sf_name="dkoes_scoring", seed=77, cache_dir=cache_dir)
    res_dk_fresh = vm_dk_fresh.dock(
        receptor=rec_pdbqt,
        to_dock=[lig_pdbqt],
        centroid=center,
        exhaustiveness=2,
        pose_number=2,
        num_chains=32,
        mc_steps=6,
        show_progress=False,
    )
    np.testing.assert_allclose(res_dk[0].best_affinity, res_dk_fresh[0].best_affinity, atol=1e-6)

    # Direct dock_batch() after set_scoring_function() hot-switch
    vm_batch.set_scoring_function("dkoes_fast")
    res_fast = vm_batch.dock_batch(
        [lig_pdbqt], exhaustiveness=2, n_poses=2, chains_per_ligand=32, mc_steps=6
    )
    vm_fast_fresh = VinaMetal(sf_name="dkoes_fast", seed=77, cache_dir=cache_dir)
    vm_fast_fresh.set_receptor(rec_pdbqt)
    vm_fast_fresh.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    res_fast_fresh = vm_fast_fresh.dock_batch(
        [lig_pdbqt], exhaustiveness=2, n_poses=2, chains_per_ligand=32, mc_steps=6
    )
    np.testing.assert_allclose(res_fast[0].best_affinity, res_fast_fresh[0].best_affinity, atol=1e-6)


def test_python_autobox_and_grid_size_precedence(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
) -> None:
    """Verify Python API autobox / grid_size precedence in both batch and single-ligand dock()."""
    rec_pdbqt, lig_pdbqt, lig_str, center, cache_dir = prepared_6t41_files

    # 1. Batch / MolMiner mode precedence
    vm_ab = VinaMetal(sf_name="vina", seed=42, cache_dir=cache_dir)
    ab_c, ab_s4 = vm_ab.get_autobox(LIGAND_SDF, autobox_add=4.0)
    _, ab_s6 = get_autobox(LIGAND_SDF, autobox_add=6.0)
    assert vm_ab.centroid_coords == ab_c and vm_ab.autobox_size == ab_s4

    vm_ab.dock(receptor=rec_pdbqt, to_dock=[lig_pdbqt], exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False)
    np.testing.assert_allclose(vm_ab._last_map_box_size, ab_s4, atol=1e-6)

    vm_ab.dock(
        receptor=rec_pdbqt, to_dock=[lig_pdbqt], grid_size=24.0, exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False
    )
    np.testing.assert_allclose(vm_ab._last_map_box_size, (24.0, 24.0, 24.0), atol=1e-6)

    # Explicit centroid without grid_size falls back to 20.0 A (does not leak stale autobox_size)
    vm_ab.dock(
        receptor=rec_pdbqt, to_dock=[lig_pdbqt], centroid=center, exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False
    )
    np.testing.assert_allclose(vm_ab._last_map_box_size, (20.0, 20.0, 20.0), atol=1e-6)

    vm_ab.dock(
        receptor=rec_pdbqt, to_dock=[lig_pdbqt], autobox_ligand=LIGAND_SDF, exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False
    )
    np.testing.assert_allclose(vm_ab._last_map_box_size, ab_s4, atol=1e-6)
    vm_ab.dock(
        receptor=rec_pdbqt, to_dock=[lig_pdbqt], autobox_ligand=LIGAND_SDF, autobox_add=6.0, exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False
    )
    np.testing.assert_allclose(vm_ab._last_map_box_size, ab_s6, atol=1e-6)

    # get_grid_centroid() clears autobox_size
    vm_ab.get_grid_centroid(LIGAND_SDF)
    assert vm_ab.autobox_size is None
    vm_ab.dock(receptor=rec_pdbqt, to_dock=[lig_pdbqt], exhaustiveness=1, num_chains=16, mc_steps=2, show_progress=False)
    np.testing.assert_allclose(vm_ab._last_map_box_size, (20.0, 20.0, 20.0), atol=1e-6)

    with pytest.raises(ValueError, match="autobox_add requires autobox_ligand"):
        vm_ab.dock(receptor=rec_pdbqt, to_dock=[lig_pdbqt], autobox_add=4.0)

    # 2. Single-ligand mode: dock(grid_size=...) without center -> RuntimeError; autobox + resize work
    vm_s = VinaMetal(sf_name="vina", seed=42, cache_dir=cache_dir)
    vm_s.set_receptor(rec_pdbqt)
    vm_s.set_ligand_from_string(lig_str, name="6t41")
    with pytest.raises(RuntimeError, match="Grid center must be set"):
        vm_s.dock(grid_size=18.0, exhaustiveness=1, num_chains=16, mc_steps=2)

    poses_ab4 = vm_s.dock(autobox_ligand=LIGAND_SDF, exhaustiveness=1, num_chains=16, mc_steps=2)
    assert len(poses_ab4) >= 1
    np.testing.assert_allclose(vm_s._last_map_box_size, ab_s4, atol=1e-6)

    poses_ab6 = vm_s.dock(
        autobox_ligand=LIGAND_SDF, autobox_add=6.0, exhaustiveness=1, num_chains=16, mc_steps=2
    )
    assert len(poses_ab6) >= 1
    np.testing.assert_allclose(vm_s._last_map_box_size, ab_s6, atol=1e-6)

    prev_dims = vm_s.grid_dims
    prev_center = vm_s._last_map_center
    poses_resized = vm_s.dock(grid_size=18.0, exhaustiveness=1, num_chains=16, mc_steps=2)
    assert len(poses_resized) >= 1
    np.testing.assert_allclose(vm_s._last_map_box_size, (18.0, 18.0, 18.0), atol=1e-6)
    assert vm_s._last_map_center == prev_center
    assert vm_s.grid_dims != prev_dims


@pytest.mark.parametrize(
    ("sf_name", "should_warn"),
    [
        ("vina", False),
        ("vinardo", False),
        ("dkoes_fast", False),
        ("dkoes_scoring", True),
        ("ad4_scoring", True),
    ],
)
def test_zero_charge_receptor_warnings(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    sf_name: str,
    should_warn: bool,
) -> None:
    """Verify zero-charge receptor UserWarning fires ONLY for charge-dependent presets."""
    _, _, _, _, cache_dir = prepared_6t41_files
    uncharged_rec = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00     0.000 C \n"
        "ATOM      2  O   ALA A   1       2.000   0.000   0.000  1.00  0.00     0.000 OA\n"
    )
    vm_w = VinaMetal(sf_name=sf_name, cache_dir=cache_dir)
    vm_w.set_receptor_from_string(uncharged_rec)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        vm_w.compute_vina_maps((0.0, 0.0, 0.0), (8.0, 8.0, 8.0))
    user_warns = [w for w in caught if issubclass(w.category, UserWarning)]
    assert bool(user_warns) == should_warn, f"[{sf_name}] expected warn={should_warn}, got {user_warns}"


@pytest.mark.parametrize("sf_name", ["vina", "ad4_scoring"])
@pytest.mark.parametrize("via_file", [False, True])
def test_set_receptor_invalidates_stale_affinity_maps(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    tmp_path: Path,
    sf_name: str,
    via_file: bool,
) -> None:
    """Verify set_receptor() and set_receptor_from_string() invalidate stale GPU affinity maps."""
    _, _, _, _, cache_dir = prepared_6t41_files
    rec_a = (
        "ATOM      1  O1  RES A   1       0.000   0.000   0.000  1.00  0.00    -0.650 OA\n"
        "ATOM      2  C1  RES A   1       3.000   0.000   0.000  1.00  0.00     0.350 C \n"
    )
    rec_b = (
        "ATOM      1  O1  RES A   1       0.000   0.000   1.400  1.00  0.00     0.750 OA\n"
        "ATOM      2  N1  RES A   1       1.200   0.000   1.600  1.00  0.00    -0.550 NA\n"
    )
    lig_str = (
        "ROOT\n"
        "ATOM      1  O1  LIG A   1       0.000   0.000   2.600  1.00  0.00    -0.600 OA\n"
        "ENDROOT\n"
        "TORSDOF 0\n"
    )
    box = (12.0, 12.0, 12.0)
    center = (1.0, 0.0, 1.5)

    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm.set_receptor_from_string(rec_a)
    vm.compute_vina_maps(center=center, box_size=box)
    vm.set_ligand_from_string(lig_str, name="probe")
    score_a = vm.score(use_non_cache=False)

    if via_file:
        rec_b_path = tmp_path / f"rec_b_{sf_name}.pdbqt"
        rec_b_path.write_text(rec_b, encoding="utf-8")
        vm.set_receptor(rec_b_path)
    else:
        vm.set_receptor_from_string(rec_b)
    assert vm._maps_dirty is True

    score_b_grid = vm.score(use_non_cache=False)
    score_b_exact = vm.score(use_non_cache=True)
    assert vm._maps_dirty is False
    assert abs(float(score_b_grid[0] - score_a[0])) > 0.5

    vm_fresh = VinaMetal(sf_name=sf_name, seed=42, cache_dir=cache_dir)
    vm_fresh.set_receptor_from_string(rec_b)
    vm_fresh.compute_vina_maps(center=center, box_size=box)
    vm_fresh.set_ligand_from_string(lig_str, name="probe")
    np.testing.assert_allclose(score_b_grid, vm_fresh.score(use_non_cache=False), atol=1e-6)
    np.testing.assert_allclose(score_b_exact, vm_fresh.score(use_non_cache=True), atol=1e-6)


def test_rescore_poses_single_batch_aliases_restore_and_sdf_tags(
    prepared_6t41_files: tuple[Path, Path, str, tuple[float, float, float], Path],
    stratified_smina_drugs: list[PreparedLigand],
    tmp_path: Path,
) -> None:
    """Verify rescore_poses() in single & batch modes, alias dedup, sf_name restore, and SDF tags."""
    rec_pdbqt, _, lig_str, center, cache_dir = prepared_6t41_files
    all_sfs = ("vina", "vinardo", "ad4_scoring", "dkoes_scoring", "dkoes_fast")
    box = [20.0, 20.0, 20.0]

    # 1. Error when called with no docked poses
    vm_empty = VinaMetal(sf_name="vina", seed=42, cache_dir=cache_dir)
    with pytest.raises(ValueError, match="No docking poses available to rescore"):
        vm_empty.rescore_poses()

    # Fresh reference engines per SF (built once for both single-ligand and batch assertions)
    fresh_engines: dict[str, VinaMetal] = {}
    for sf in all_sfs:
        vf = VinaMetal(sf_name=sf, seed=42, cache_dir=cache_dir)
        vf.set_receptor(rec_pdbqt)
        vf.compute_vina_maps(center=center, box_size=box)
        fresh_engines[sf] = vf

    # 2. Single-ligand rescore_poses(), alias dedup, sf_name restore, and single-ligand SDF export
    vm = VinaMetal(sf_name="dkoes_scoring", seed=42, cache_dir=cache_dir)
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=box)
    vm.set_ligand_from_string(lig_str, name="6t41")
    single_poses = vm.dock(exhaustiveness=2, n_poses=3, num_chains=32, mc_steps=6)
    assert len(single_poses) >= 1

    # Alias deduplication (["default", "vina", "dkoes_fast"] -> {"vina", "dkoes_fast"}) + sf_name restore
    vm.rescore_poses(sf_names=["default", "vina", "dkoes_fast"])
    assert vm.sf_name == "dkoes_scoring"
    for p in single_poses:
        assert list(p.scores.keys()) == ["vina", "dkoes_fast"]

    # Invalid SF and empty sequence raise ValueError without altering vm.sf_name
    with pytest.raises(ValueError, match="Unsupported scoring function"):
        vm.rescore_poses(sf_names=["vina", "not_a_real_sf"])
    assert vm.sf_name == "dkoes_scoring"
    with pytest.raises(ValueError, match="at least one scoring function"):
        vm.rescore_poses(sf_names=[])
    assert vm.sf_name == "dkoes_scoring"

    # Full 5-SF consensus rescore in single-ligand mode matches fresh VinaMetal.score() < 1e-5
    returned_single = vm.rescore_poses()
    assert returned_single is single_poses and vm.sf_name == "dkoes_scoring"
    assert vm._ligand is not None
    for p in single_poses:
        assert set(p.scores.keys()) == set(all_sfs)
        for sf in all_sfs:
            vf = fresh_engines[sf]
            vf._ligand = vm._ligand
            vf._current_pose = p.pose_vec.copy()
            ref_aff = float(vf.score(use_non_cache=True)[0])
            assert abs(p.scores[sf] - ref_aff) < 1e-5, (
                f"[single {sf}] rescore={p.scores[sf]:.6f} vs fresh={ref_aff:.6f}"
            )

    single_sdf = tmp_path / "single_rescored.sdf"
    assert vm.save_dock_results(sdf_savepath=single_sdf) == len(single_poses)
    single_mols = [m for m in Chem.SDMolSupplier(str(single_sdf), removeHs=False) if m is not None]
    assert len(single_mols) == len(single_poses)
    for mol, p in zip(single_mols, single_poses, strict=True):
        assert mol.HasProp("VINA RESULT")
        for sf in all_sfs:
            assert mol.GetProp(f"score_{sf}") == f"{p.scores[sf]:.3f}"

    # 3. Batch rescore_poses() (chunked with batch_size=2 + empty-pose entry safety) & SDF tags
    vm_batch = VinaMetal(sf_name="vina", seed=42, cache_dir=cache_dir)
    vm_batch.set_receptor(rec_pdbqt)
    vm_batch.compute_vina_maps(center=center, box_size=box)
    batch_ligs = stratified_smina_drugs[:3]
    batch_res = vm_batch.dock_batch(
        batch_ligs, exhaustiveness=2, n_poses=2, chains_per_ligand=24, mc_steps=6
    )
    empty_entry = BatchDockResult(
        name="empty_lig", ligand=batch_res[0].ligand, poses=[], pdbqt="", smiles=None
    )
    mixed_res = [*batch_res, empty_entry]

    returned_batch = vm_batch.rescore_poses(mixed_res, batch_size=2)
    assert returned_batch is mixed_res and vm_batch.sf_name == "vina"
    assert empty_entry.poses == []

    for res in batch_res:
        assert len(res.poses) >= 1
        for p in res.poses:
            assert set(p.scores.keys()) == set(all_sfs)
            for sf in all_sfs:
                vf = fresh_engines[sf]
                vf._ligand = res.ligand
                vf._current_pose = p.pose_vec.copy()
                ref_aff = float(vf.score(use_non_cache=True)[0])
                assert abs(p.scores[sf] - ref_aff) < 1e-5, (
                    f"[batch {res.name} {sf}] rescore={p.scores[sf]:.6f} vs fresh={ref_aff:.6f}"
                )

    batch_sdf = tmp_path / "batch_rescored.sdf"
    n_expected = sum(len(r.poses) for r in batch_res)
    assert vm_batch.save_dock_results(mixed_res, sdf_savepath=batch_sdf) == n_expected
    batch_mols = [m for m in Chem.SDMolSupplier(str(batch_sdf), removeHs=False) if m is not None]
    assert len(batch_mols) == n_expected
    flat_poses = [p for r in batch_res for p in r.poses]
    for mol, p in zip(batch_mols, flat_poses, strict=True):
        assert mol.HasProp("VINA RESULT")
        for sf in all_sfs:
            assert mol.GetProp(f"score_{sf}") == f"{p.scores[sf]:.3f}"
