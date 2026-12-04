"""Optional upstream AutoDock SMINA binary parity oracle tests (``@pytest.mark.smina_oracle``).

All tests in this module feed identical pre-prepared ``.pdbqt`` files to both ``VinaMetal``
and upstream ``smina`` (isolating scoring math from RDKit/Meeko vs. OpenBabel preparation)
and cleanly skip when the ``smina`` binary is not on ``PATH``.

``vinardo`` is intentionally excluded from strict ``< 1e-3 kcal/mol`` SMINA oracle parity
because ``VinaMetal`` preserves AutoDock Vina 1.2.7's ``vinardo`` parameterization
(``rot_weight = 0.05846``, uniform ``C = 2.0 A``) rather than SMINA's ``rot_weight = 0.02``
/ ``vinardo_data`` variant.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vina_metal import VinaMetal
from vina_metal.atom_types import SMINA_TAXONOMY
from vina_metal.pdbqt import parse_ligand_pdbqt, parse_receptor_pdbqt
from vina_metal.scoring import (
    ChargeSpec,
    build_precalc_table,
    compute_single_point_cpu,
    eval_ad4_solvation_base,
    eval_elec_pair_cpu,
    eval_non_dir_h_bond_lj,
    eval_solv_q_pair_cpu,
    eval_vdw,
)

_AFFINITY_RE = re.compile(r"Affinity:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_INTRA_RE = re.compile(r"Intramolecular energy:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")

SMINA_ORACLE_PRESETS: tuple[str, ...] = (
    "default",
    "vina",
    "ad4_scoring",
    "dkoes_scoring",
    "dkoes_fast",
)


def _require_smina() -> str:
    smina_bin = shutil.which("smina")
    if smina_bin is None:
        pytest.skip("smina binary not found")
    return smina_bin


def _run_smina(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0:
        raise RuntimeError(f"smina failed (exit {proc.returncode}): {' '.join(cmd)}\n{combined}")
    return combined


def _parse_smina_energies(output: str) -> tuple[float, float | None]:
    m_aff = _AFFINITY_RE.search(output)
    if m_aff is None:
        raise AssertionError(f"Could not parse 'Affinity:' from smina output:\n{output}")
    aff = float(m_aff.group(1))
    m_intra = _INTRA_RE.search(output)
    intra = float(m_intra.group(1)) if m_intra is not None else None
    return aff, intra


def _smina_score_only(
    smina_bin: str,
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    scoring: str | None = None,
    custom_scoring: Path | None = None,
) -> tuple[float, float | None]:
    cmd = [
        smina_bin,
        "-r",
        str(rec_pdbqt),
        "-l",
        str(lig_pdbqt),
        "--score_only",
        "--approximation",
        "exact",
        "--verbosity",
        "2",
    ]
    if scoring is not None:
        cmd.extend(["--scoring", scoring])
    if custom_scoring is not None:
        cmd.extend(["--custom_scoring", str(custom_scoring)])
    return _parse_smina_energies(_run_smina(cmd))


@pytest.fixture(scope="module")
def oracle_panel(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, tuple[Path, Path, tuple[float, float, float]]]:
    """Prepare identical .pdbqt receptor/ligand pairs covering diverse chemistries."""
    _require_smina()
    td = tmp_path_factory.mktemp("smina_oracle_panel")

    # 1. Real 6T41 receptor + flexible polar/charged co-crystal ligand (session-cached)
    rec_6t41, lig_6t41, _, c_6t41, _ = request.getfixturevalue("prepared_6t41_files")

    # 2. Rigid polar/charged H-bonding complex
    rec_polar = td / "polar_rec.pdbqt"
    rec_polar.write_text(
        "ATOM      1  N1  RES A   1       0.000   0.000   0.000  1.00  0.00    -0.420 N \n"
        "ATOM      2  HD1 RES A   1       0.000   0.000   1.010  1.00  0.00     0.320 HD\n"
        "ATOM      3  C1  RES A   1       1.450   0.000   0.000  1.00  0.00     0.210 C \n"
        "ATOM      4  O1  RES A   1       2.150   1.020   0.000  1.00  0.00    -0.510 OA\n",
        encoding="utf-8",
    )
    lig_polar = td / "polar_lig.pdbqt"
    lig_polar.write_text(
        "ROOT\n"
        "ATOM      1  O1  LIG A   1       0.200   0.100   2.850  1.00  0.00    -0.580 OA\n"
        "ATOM      2  C1  LIG A   1       1.400   0.100   3.100  1.00  0.00     0.380 C \n"
        "ATOM      3  N1  LIG A   1       2.250   1.100   3.000  1.00  0.00    -0.350 N \n"
        "ATOM      4  HD1 LIG A   1       2.250   1.100   2.000  1.00  0.00     0.300 HD\n"
        "ENDROOT\n"
        "TORSDOF 0\n",
        encoding="utf-8",
    )

    # 3. Halogenated aromatic complex (F, Cl, Br, I)
    rec_halo = td / "halo_rec.pdbqt"
    rec_halo.write_text(
        "ATOM      1  A1  RES A   1       0.000   0.000   0.000  1.00  0.00    -0.050 A \n"
        "ATOM      2  A2  RES A   1       1.390   0.000   0.000  1.00  0.00     0.050 A \n"
        "ATOM      3  S1  RES A   1       2.800   0.500   0.000  1.00  0.00    -0.150 S \n"
        "ATOM      4  P1  RES A   1      -1.500   0.500   0.000  1.00  0.00     0.400 P \n",
        encoding="utf-8",
    )
    lig_halo = td / "halo_lig.pdbqt"
    lig_halo.write_text(
        "ROOT\n"
        "ATOM      1  F1  LIG A   1       0.000   0.000   3.300  1.00  0.00    -0.220 F \n"
        "ATOM      2  CL1 LIG A   1       1.500   0.000   3.600  1.00  0.00    -0.140 Cl\n"
        "ATOM      3  BR1 LIG A   1       3.000   0.500   3.900  1.00  0.00    -0.100 Br\n"
        "ATOM      4  I1  LIG A   1      -1.500   0.500   4.100  1.00  0.00    -0.080 I \n"
        "ENDROOT\n"
        "TORSDOF 0\n",
        encoding="utf-8",
    )

    # 4. Metal-bearing receptor (Zn, Mg, Ca) + charged acceptor ligand
    rec_metal = td / "metal_rec.pdbqt"
    rec_metal.write_text(
        "ATOM      1  ZN  ZN  A   1       0.000   0.000   0.000  1.00  0.00     1.200 Zn\n"
        "ATOM      2  MG  MG  A   2       4.000   0.000   0.000  1.00  0.00     1.400 Mg\n"
        "ATOM      3  CA  CA  A   3       0.000   4.000   0.000  1.00  0.00     1.300 Ca\n",
        encoding="utf-8",
    )
    lig_metal = td / "metal_lig.pdbqt"
    lig_metal.write_text(
        "ROOT\n"
        "ATOM      1  O1  LIG A   1       0.000   0.000   2.250  1.00  0.00    -0.650 OA\n"
        "ATOM      2  N1  LIG A   1       3.800   0.100   2.400  1.00  0.00    -0.450 NA\n"
        "ATOM      3  O2  LIG A   1       0.100   3.900   2.600  1.00  0.00    -0.550 OA\n"
        "ENDROOT\n"
        "TORSDOF 0\n",
        encoding="utf-8",
    )

    return {
        "6t41_flexible": (rec_6t41, lig_6t41, c_6t41),
        "rigid_polar": (rec_polar, lig_polar, (1.0, 0.5, 1.5)),
        "halogenated": (rec_halo, lig_halo, (0.5, 0.25, 2.0)),
        "metal_site": (rec_metal, lig_metal, (1.5, 1.5, 1.2)),
    }


def _score_exact_cpu(
    rec_pdbqt: Path,
    lig_pdbqt: Path,
    sf_name: str,
) -> tuple[float, float, float]:
    """Evaluate exact analytic ``(affinity, inter, intra)`` via ``compute_single_point_cpu(..., exact=True)``."""
    table = build_precalc_table(sf_name=sf_name)
    rec = parse_receptor_pdbqt(rec_pdbqt)
    lig = parse_ligand_pdbqt(lig_pdbqt)
    rc, rt, rq = rec.heavy_atoms_for(table.taxonomy)
    lt = lig.smina_types if table.taxonomy == "smina" else lig.xs_types
    return compute_single_point_cpu(
        receptor_coords=rc,
        receptor_xs=rt,
        ligand_coords=lig.orig_coords,
        ligand_xs=lt,
        intra_pairs=lig.intra_pairs_for(table.taxonomy),
        table=table,
        num_movable_torsions=lig.num_movable_torsions,
        receptor_charges=rq,
        ligand_charges=lig.charges,
        exact=True,
    )


@pytest.mark.smina_oracle
@pytest.mark.parametrize("sf_name", SMINA_ORACLE_PRESETS)
@pytest.mark.parametrize("case_name", ["6t41_flexible", "rigid_polar", "halogenated", "metal_site"])
def test_smina_oracle_single_point_all_presets(
    oracle_panel: dict[str, tuple[Path, Path, tuple[float, float, float]]],
    tmp_path: Path,
    sf_name: str,
    case_name: str,
) -> None:
    """Assert single-point parity vs upstream smina on identical PDBQTs.

    Upstream ``smina --score_only`` hardcodes ``precalculate_exact`` (analytic evaluation
    up to ``r < 8.0 A``), whereas ``VinaMetal.score(use_non_cache=True)`` uses Vina's
    ``factor=32.0`` piecewise-linear ``PrecalcTable`` (accumulating ~1e-3 to 8e-3 kcal/mol
    discretization across >1,500 pairs on full-protein ``6t41_flexible``). Verify BOTH:
    (a) exact analytic ``scoring.py`` matches ``smina`` ``< 1e-3 kcal/mol`` on all cases, and
    (b) GPU ``VinaMetal`` matches ``smina`` ``< 1e-3`` on synthetic cases and ``< 1.5e-2``
    on full-protein ``6t41_flexible``.
    """
    smina_bin = _require_smina()
    rec_pdbqt, lig_pdbqt, center = oracle_panel[case_name]

    exact_aff, _, exact_intra = _score_exact_cpu(rec_pdbqt, lig_pdbqt, sf_name)

    vm = VinaMetal(sf_name=sf_name, seed=42, cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_file(lig_pdbqt)
    vm_aff, _, vm_intra = vm.score(use_non_cache=True)

    smina_aff, smina_intra = _smina_score_only(smina_bin, rec_pdbqt, lig_pdbqt, scoring=sf_name)

    assert abs(exact_aff - smina_aff) < 1e-3, (
        f"[{sf_name} / {case_name}] exact CPU affinity={exact_aff:.6f} vs smina={smina_aff:.6f}"
    )
    gpu_tol = 1.5e-2 if case_name == "6t41_flexible" else 1e-3
    assert abs(vm_aff - smina_aff) < gpu_tol, (
        f"[{sf_name} / {case_name}] GPU affinity={vm_aff:.6f} vs smina={smina_aff:.6f} (tol={gpu_tol})"
    )
    if smina_intra is not None:
        assert abs(exact_intra - smina_intra) < 1e-3, (
            f"[{sf_name} / {case_name}] exact CPU intra={exact_intra:.6f} vs smina={smina_intra:.6f}"
        )
        assert abs(vm_intra - smina_intra) < gpu_tol, (
            f"[{sf_name} / {case_name}] GPU intra={vm_intra:.6f} vs smina={smina_intra:.6f} (tol={gpu_tol})"
        )


@pytest.mark.smina_oracle
@pytest.mark.parametrize(
    ("term_name", "custom_line"),
    [
        ("vdw_4_8", "1.0 vdw(i=4,_j=8,_s=0,_^=100,_c=8)\n"),
        ("vdw_6_12", "1.0 vdw(i=6,_j=12,_s=0,_^=100,_c=8)\n"),
        ("non_dir_h_bond_lj", "1.0 non_dir_h_bond_lj(o=-0.7,_^=100,_c=8)\n"),
        ("ad4_solvation", "1.0 ad4_solvation(d-sigma=3.5,_s/q=0.01097,_c=8)\n"),
        ("electrostatic", "1.0 electrostatic(i=1,_^=100,_c=8)\n"),
    ],
    ids=["vdw_4_8", "vdw_6_12", "non_dir_h_bond_lj", "ad4_solvation", "electrostatic"],
)
def test_smina_oracle_single_term_isolation(
    oracle_panel: dict[str, tuple[Path, Path, tuple[float, float, float]]],
    tmp_path: Path,
    term_name: str,
    custom_line: str,
) -> None:
    """Validate each isolated SMINA term equation (< 1e-3 kcal/mol) via --custom_scoring."""
    smina_bin = _require_smina()
    rec_pdbqt, lig_pdbqt, _ = oracle_panel["6t41_flexible"]

    score_file = tmp_path / f"{term_name}.score"
    score_file.write_text(custom_line, encoding="utf-8")
    smina_val, _ = _smina_score_only(smina_bin, rec_pdbqt, lig_pdbqt, custom_scoring=score_file)

    rec = parse_receptor_pdbqt(rec_pdbqt)
    lig = parse_ligand_pdbqt(lig_pdbqt)
    rc, rt, rq = rec.heavy_atoms_for("smina")
    lc = lig.orig_coords
    lt = lig.smina_types
    lq = lig.charges
    vols = SMINA_TAXONOMY.ad_volume
    assert vols is not None

    cs_solv = ChargeSpec(
        has_solv_q=True,
        solv_weight_q=0.01097,
        solv_inv_4sigma2=1.0 / (4.0 * 3.5 * 3.5),
    )
    cs_elec = ChargeSpec(
        has_elec=True,
        elec_weight=1.0,
        elec_cap=100.0,
    )

    cpu_sum = 0.0
    for ai in np.where(lt >= 0)[0]:
        ti = int(lt[ai])
        diffs = rc.astype(np.float64) - lc[ai][None, :]
        r2s = np.sum(diffs * diffs, axis=1)
        mask = r2s < 64.0
        for rj in np.where(mask)[0]:
            tr = int(rt[rj])
            r_arr = np.array([np.sqrt(float(r2s[rj]))], dtype=np.float64)
            if term_name == "vdw_4_8":
                cpu_sum += float(eval_vdw(ti, tr, r_arr, i=4, j=8)[0])
            elif term_name == "vdw_6_12":
                cpu_sum += float(eval_vdw(ti, tr, r_arr, i=6, j=12)[0])
            elif term_name == "non_dir_h_bond_lj":
                cpu_sum += float(eval_non_dir_h_bond_lj(ti, tr, r_arr, offset=-0.7)[0])
            elif term_name == "ad4_solvation":
                cpu_sum += float(eval_ad4_solvation_base(ti, tr, r_arr, sigma=3.5)[0])
                cpu_sum += eval_solv_q_pair_cpu(
                    float(lq[ai]), float(vols[ti]), float(rq[rj]), float(vols[tr]), float(r2s[rj]), cs_solv
                )
            elif term_name == "electrostatic":
                cpu_sum += eval_elec_pair_cpu(float(lq[ai]), float(rq[rj]), float(r2s[rj]), cs_elec)

    assert abs(cpu_sum - smina_val) < 1e-3, (
        f"[{term_name}] isolated CPU={cpu_sum:.6f} vs smina={smina_val:.6f}"
    )


@pytest.mark.smina_oracle
@pytest.mark.parametrize("sf_name", ["vina", "ad4_scoring", "dkoes_scoring", "dkoes_fast"])
def test_smina_oracle_local_minimize_parity(
    oracle_panel: dict[str, tuple[Path, Path, tuple[float, float, float]]],
    tmp_path: Path,
    sf_name: str,
) -> None:
    """Compare VinaMetal.optimize() against smina --local_only and --minimize (< 0.15 kcal/mol)."""
    smina_bin = _require_smina()
    rec_pdbqt, lig_pdbqt, center = oracle_panel["6t41_flexible"]

    vm = VinaMetal(sf_name=sf_name, seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_file(lig_pdbqt)
    vm_after = vm.optimize(use_non_cache=True)

    # Upstream smina --local_only auto-sizes the search box from the ligand when omitted;
    # passing --autobox_ligand makes the box definition explicit for reproducibility.
    local_out = _run_smina(
        [
            smina_bin,
            "-r",
            str(rec_pdbqt),
            "-l",
            str(lig_pdbqt),
            "--scoring",
            sf_name,
            "--autobox_ligand",
            str(lig_pdbqt),
            "--local_only",
            "--approximation",
            "exact",
        ]
    )
    smina_local_aff, _ = _parse_smina_energies(local_out)

    min_out = _run_smina(
        [
            smina_bin,
            "-r",
            str(rec_pdbqt),
            "-l",
            str(lig_pdbqt),
            "--scoring",
            sf_name,
            "--minimize",
            "--approximation",
            "exact",
        ]
    )
    smina_min_aff, _ = _parse_smina_energies(min_out)

    assert abs(float(vm_after[0]) - smina_local_aff) < 0.15, (
        f"[{sf_name}] optimize={vm_after[0]:.4f} vs smina --local_only={smina_local_aff:.4f}"
    )
    assert abs(float(vm_after[0]) - smina_min_aff) < 0.15, (
        f"[{sf_name}] optimize={vm_after[0]:.4f} vs smina --minimize={smina_min_aff:.4f}"
    )


@pytest.mark.smina_oracle
def test_smina_oracle_ad4_grid_vs_exact_electrostatics(
    oracle_panel: dict[str, tuple[Path, Path, tuple[float, float, float]]],
    tmp_path: Path,
) -> None:
    """Verify ad4_scoring MC (capped e_grid) + non_cache refinement matches exact smina scoring."""
    smina_bin = _require_smina()
    rec_pdbqt, lig_pdbqt, center = oracle_panel["6t41_flexible"]

    vm = VinaMetal(sf_name="ad4_scoring", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])
    vm.set_ligand_from_file(lig_pdbqt)

    poses = vm.dock(exhaustiveness=4, n_poses=3, num_chains=64, mc_steps=16)
    assert len(poses) >= 1 and np.isfinite(poses[0].affinity)

    # Rescore top GPU-docked pose in upstream smina --score_only (hardcoded precalculate_exact)
    pose1_pdbqt = tmp_path / "ad4_pose1.pdbqt"
    vm.write_poses(pose1_pdbqt, n_poses=1, overwrite=True)
    exact_aff, _, exact_intra = _score_exact_cpu(rec_pdbqt, pose1_pdbqt, "ad4_scoring")
    smina_aff, smina_intra = _smina_score_only(
        smina_bin, rec_pdbqt, pose1_pdbqt, scoring="ad4_scoring"
    )
    assert abs(exact_aff - smina_aff) < 1e-3, (
        f"ad4_scoring docked pose-1 exact CPU={exact_aff:.6f} vs smina={smina_aff:.6f}"
    )
    assert abs(poses[0].affinity - smina_aff) < 1.5e-2, (
        f"ad4_scoring docked pose-1 GPU={poses[0].affinity:.6f} vs smina={smina_aff:.6f}"
    )
    if smina_intra is not None:
        assert abs(exact_intra - smina_intra) < 1e-3, (
            f"ad4_scoring docked pose-1 exact intra={exact_intra:.6f} vs smina={smina_intra:.6f}"
        )
        assert abs(poses[0].e_intra - smina_intra) < 1.5e-2, (
            f"ad4_scoring docked pose-1 GPU intra={poses[0].e_intra:.6f} vs smina={smina_intra:.6f}"
        )
