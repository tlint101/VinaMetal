"""Phase 3 verification tests: MolMiner-lifted prep, atom typing, PDBQT & CPU Vina oracle parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from vina_metal.atom_types import XS_TYPE_C_H, XS_TYPE_C_P, XS_TYPE_N_A, XS_TYPE_N_D, XS_TYPE_Cl_H
from vina_metal.pdbqt import format_pose_pdbqt, parse_ligand_pdbqt, parse_receptor_pdbqt
from vina_metal.prep import (
    calculate_rmsd,
    get_grid_centroid,
    pdbqt_poses_to_rdkit,
    prep_compounds,
    prep_receptor,
    prep_sdf_ligand,
    stream_dock_results_sdf,
)
from vina_metal.scoring import build_precalc_table, compute_single_point_cpu

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"
DRUGS_CSV = DATASET_DIR / "small-molecule-drugs.csv"


def test_python_version_minimum() -> None:
    assert sys.version_info >= (3, 13, 11), f"Expected Python >= 3.13.11, got {sys.version}"


def test_grid_centroid_6t41() -> None:
    cx, cy, cz = get_grid_centroid(LIGAND_SDF)
    assert np.isfinite([cx, cy, cz]).all()
    # 6t41_ligand sits roughly around (-5, -11, 9)
    assert -10.0 < cx < 2.0
    assert -16.0 < cy < -6.0
    assert 4.0 < cz < 15.0


def test_prep_receptor_and_parse_6t41(tmp_path: Path) -> None:
    rec_pdbqt = tmp_path / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    assert rec_pdbqt.is_file() and rec_pdbqt.stat().st_size > 100_000

    rec = parse_receptor_pdbqt(rec_pdbqt)
    assert rec.coords.shape[1] == 3
    assert len(rec.coords) == 2855  # CDK8 6T41 prepared via Meeko mk_prepare_receptor
    unique_types = set(rec.xs_types.tolist())
    assert XS_TYPE_C_H in unique_types
    assert XS_TYPE_C_P in unique_types
    assert XS_TYPE_N_D in unique_types

    with pytest.raises(FileNotFoundError):
        prep_receptor(tmp_path / "does_not_exist.pdb", tmp_path / "out.pdbqt")


def test_prep_sdf_ligand_with_template_smi(tmp_path: Path) -> None:
    """Verify template_smi reassigns bond orders while preserving 3D crystal coordinates."""
    lig_prep = prep_sdf_ligand(
        LIGAND_SDF,
        template_smi="Clc1ccc(CNc2ncnc3ccccc23)cc1",
    )
    lig = parse_ligand_pdbqt(lig_prep.pdbqt, is_string=True, name=lig_prep.name)
    assert int(lig.heavy_mask.sum()) == 19

    pose_pdbqt = format_pose_pdbqt(lig, lig.orig_coords, model_num=1, affinity=-8.0)
    records = pdbqt_poses_to_rdkit(pose_pdbqt, compound_name="6t41_tmpl", smiles=lig_prep.smiles)
    assert len(records) == 1
    out_sdf = tmp_path / "tmpl_out.sdf"
    assert stream_dock_results_sdf(records, out_sdf) == 1

    rmsd = calculate_rmsd(LIGAND_SDF, out_sdf, query_num=0)
    assert rmsd < 0.05, f"Template bond-order assignment shifted 3D coords: RMSD={rmsd}"


def test_prep_sdf_ligand_in_memory_and_parse(tmp_path: Path) -> None:
    # Prepare strictly in memory — zero .pdbqt files created
    lig_prep = prep_sdf_ligand(LIGAND_SDF)
    assert "ROOT" in lig_prep.pdbqt and "ENDROOT" in lig_prep.pdbqt
    assert list(tmp_path.glob("*.pdbqt")) == []

    lig = parse_ligand_pdbqt(lig_prep.pdbqt, is_string=True, name=lig_prep.name)
    assert lig.num_atoms >= 19
    assert int(lig.heavy_mask.sum()) == 19  # 6t41_ligand has 19 heavy atoms (Cl + 15 C + 3 N)
    assert lig.num_torsions >= 1

    unique_types = set(lig.xs_types[lig.heavy_mask].tolist())
    assert XS_TYPE_Cl_H in unique_types
    assert XS_TYPE_C_H in unique_types
    assert XS_TYPE_C_P in unique_types
    assert XS_TYPE_N_A in unique_types or XS_TYPE_N_D in unique_types

    # Round-trip formatted PDBQT -> Meeko RDKit -> single SDF -> RMSD ~ 0.0
    pose_pdbqt = format_pose_pdbqt(lig, lig.orig_coords, model_num=1, affinity=-8.5)
    records = pdbqt_poses_to_rdkit(pose_pdbqt, compound_name="6t41_ref", smiles=lig_prep.smiles)
    assert len(records) == 1
    assert records[0].name == "6t41_ref_1"
    assert records[0].smiles == lig_prep.smiles
    out_sdf = tmp_path / "single_out.sdf"
    written = stream_dock_results_sdf(records, out_sdf)
    assert written == 1
    assert out_sdf.is_file()
    assert list(tmp_path.glob("*.pdbqt")) == []

    # Verify clean SDF schema: name_X title, SMILES, Vina scores, no extraneous meeko tag
    from rdkit import Chem

    suppl = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(suppl) == 1
    mol0 = suppl[0]
    assert mol0.GetProp("_Name") == "6t41_ref_1"
    assert mol0.GetProp("SMILES") == lig_prep.smiles
    assert mol0.GetProp("VINA RESULT") == "-8.500"
    assert mol0.GetProp("POSE_RANK") == "1"
    assert mol0.HasProp("RMSD_LB") and mol0.HasProp("RMSD_UB")
    assert not mol0.HasProp("meeko")

    # Verify fallback canonical SMILES derivation when smiles=None
    auto_records = pdbqt_poses_to_rdkit(pose_pdbqt, compound_name="6t41_auto")
    assert len(auto_records) == 1
    assert auto_records[0].name == "6t41_auto_1"
    assert auto_records[0].smiles is not None and len(auto_records[0].smiles) > 0
    assert "[H]" not in auto_records[0].smiles

    rmsd = calculate_rmsd(LIGAND_SDF, out_sdf, query_num=0)
    assert rmsd < 0.05, f"Expected near-zero self-RMSD, got {rmsd}"


def test_prep_compounds_from_drugs_csv_in_memory(tmp_path: Path) -> None:
    import pandas as pd

    prepped = prep_compounds(
        pd.read_csv(DRUGS_CSV).head(10),
        smi_col="SMILES",
        name_col="ChEMBL ID",
        seed=42,
        show_progress=False,
    )
    assert len(prepped) >= 8, f"Expected most of first 10 drugs to prep, got {len(prepped)}"
    assert list(tmp_path.glob("*.pdbqt")) == []
    for item in prepped:
        lig = parse_ligand_pdbqt(item.pdbqt, is_string=True, name=item.name)
        assert lig.num_atoms > 0
        assert lig.num_nodes == lig.num_torsions + 1


@pytest.mark.oracle
def test_single_point_score_parity_vs_conda_vina(tmp_path: Path) -> None:
    vina = pytest.importorskip("vina")

    rec_pdbqt = tmp_path / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    lig_prep = prep_sdf_ligand(LIGAND_SDF)

    rec = parse_receptor_pdbqt(rec_pdbqt)
    lig = parse_ligand_pdbqt(lig_prep.pdbqt, is_string=True, name="6t41")
    cx, cy, cz = get_grid_centroid(LIGAND_SDF)

    for sf_name in ("vina", "vinardo"):
        table = build_precalc_table(sf_name=sf_name)
        aff_ours, inter_ours, intra_ours = compute_single_point_cpu(
            rec.coords,
            rec.xs_types,
            lig.orig_coords,
            lig.xs_types,
            lig.intra_pairs,
            table,
            lig.num_movable_torsions,
        )

        v = vina.Vina(sf_name=sf_name, cpu=1, seed=42, verbosity=0)
        v.set_receptor(str(rec_pdbqt))
        v.set_ligand_from_string(lig_prep.pdbqt)
        v.compute_vina_maps(center=[cx, cy, cz], box_size=[20, 20, 20])
        energies = v.score()
        # Vina 1.2 score():
        # [0]=total, [1]=inter(lig-rec+flex), [2]=inter_flex, [3]=flex_rec,
        # [4]=flex_intra, [5]=lig_intra, [6]=torsion_term, [7]=best_intra
        vina_total = float(energies[0])
        vina_inter = float(energies[1])
        vina_intra = float(energies[5])

        assert abs(inter_ours - vina_inter) < 0.02, (
            f"[{sf_name}] inter mismatch: ours={inter_ours:.5f} vs vina={vina_inter:.5f}"
        )
        assert abs(intra_ours - vina_intra) < 0.01, (
            f"[{sf_name}] intra mismatch: ours={intra_ours:.5f} vs vina={vina_intra:.5f}"
        )
        assert abs(aff_ours - vina_total) < 0.02, (
            f"[{sf_name}] total affinity mismatch: ours={aff_ours:.5f} vs vina={vina_total:.5f}"
        )
