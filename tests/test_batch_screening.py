"""Phase 7 verification: stratified batch GPU screening on small-molecule-drugs.csv & CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner
from rdkit import Chem

from vina_metal import VinaMetal
from vina_metal.cli import main as cli_main
from vina_metal.prep import get_grid_centroid, prep_compounds, prep_receptor

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"
DRUGS_CSV = DATASET_DIR / "small-molecule-drugs.csv"


@pytest.fixture(scope="module")
def prepared_6t41_rec(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, tuple[float, float, float]]:
    td = tmp_path_factory.mktemp("batch_rec_6t41")
    rec_pdbqt = td / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    center = get_grid_centroid(LIGAND_SDF)
    return rec_pdbqt, center


def _stratified_drug_sample() -> pd.DataFrame:
    df = pd.read_csv(DRUGS_CSV)
    rot = pd.to_numeric(df["Rotatable bonds"], errors="coerce")
    # Pick rigid (0), drug-like (1-8), flexible (9-15), and high-torsion (>16 -> L-BFGS fallback)
    rigid = df[rot == 0].head(3)
    druglike = df[(rot >= 2) & (rot <= 6)].head(5)
    flexible = df[(rot >= 9) & (rot <= 14)].head(3)
    high_tor = df[(rot >= 17) & (rot <= 26)].head(3)
    return pd.concat([rigid, druglike, flexible, high_tor], ignore_index=True)


def test_stratified_batch_screening_single_sdf_zero_pdbqt_clutter(
    prepared_6t41_rec: tuple[Path, tuple[float, float, float]],
    tmp_path: Path,
) -> None:
    rec_pdbqt, center = prepared_6t41_rec
    sample_df = _stratified_drug_sample()

    prepped = prep_compounds(
        sample_df,
        smi_col="SMILES",
        name_col="ChEMBL ID",
        seed=42,
        show_progress=False,
    )
    assert len(prepped) >= 10

    # Verify we actually include a high-torsion ligand (>16 torsions) exercising L-BFGS
    out_sdf = tmp_path / "stratified_screen.sdf"
    vm = VinaMetal(sf_name="vina", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.set_receptor(rec_pdbqt)
    vm.compute_vina_maps(center=center, box_size=[20.0, 20.0, 20.0])

    results = vm.dock_batch(
        prepped,
        exhaustiveness=4,
        n_poses=2,
        chains_per_ligand=48,
        mc_steps=20,
        sdf_out=out_sdf,
    )

    assert len(results) == len(prepped)
    assert any(r.ligand.num_torsions > 16 for r in results), "Expected at least one >16 torsion ligand"
    for r in results:
        assert len(r.poses) >= 1, f"No poses returned for {r.name}"
        assert r.best_affinity is not None and pd.notna(r.best_affinity)
        # Drug-like ligands (<=16 torsions) should find favorable negative binding energy in CDK8;
        # giant >60-atom / >20-torsion drugs (e.g. Atracurium, 929 Da) can legitimately clash in a 20 A pocket.
        if r.ligand.num_torsions <= 16:
            assert r.best_affinity < -2.0, f"Unexpected weak affinity for {r.name}: {r.best_affinity}"

    # Strict zero loose per-molecule .pdbqt clutter assertion
    assert list(tmp_path.glob("*.pdbqt")) == []

    # Verify single combined .sdf contains all poses with name_X, SMILES, and Vina scores
    assert out_sdf.is_file()
    smiles_by_name = {p.name: p.smiles for p in prepped}
    suppl = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(suppl) >= len(results)
    for mol in suppl:
        assert mol.HasProp("_Name")
        title = mol.GetProp("_Name")
        rank = mol.GetProp("POSE_RANK")
        assert title.endswith(f"_{rank}"), f"Expected name_X format, got {title!r} for rank {rank}"
        assert "_pose" not in title
        base_name = title[: -(len(rank) + 1)]
        assert base_name in smiles_by_name
        assert mol.HasProp("SMILES")
        assert mol.GetProp("SMILES") == smiles_by_name[base_name]
        assert mol.HasProp("VINA RESULT")
        assert mol.HasProp("RMSD_LB") and mol.HasProp("RMSD_UB")
        assert not mol.HasProp("meeko")
        assert mol.GetNumConformers() == 1


def test_cli_info_score_and_batch_sdf(tmp_path: Path) -> None:
    runner = CliRunner()

    res_info = runner.invoke(cli_main, ["info"])
    assert res_info.exit_code == 0, res_info.output
    assert "Apple" in res_info.output

    res_score = runner.invoke(
        cli_main,
        [
            "--receptor",
            str(RECEPTOR_PDB),
            "--ligand",
            str(LIGAND_SDF),
            "--autobox_ligand",
            str(LIGAND_SDF),
            "--score_only",
        ],
    )
    assert res_score.exit_code == 0, res_score.output
    assert "Affinity:" in res_score.output

    out_sdf = tmp_path / "cli_batch.sdf"
    res_batch = runner.invoke(
        cli_main,
        [
            "--receptor",
            str(RECEPTOR_PDB),
            "--smiles_csv",
            str(DRUGS_CSV),
            "--limit",
            "5",
            "--autobox_ligand",
            str(LIGAND_SDF),
            "--exhaustiveness",
            "4",
            "--num_modes",
            "2",
            "--out",
            str(out_sdf),
        ],
    )
    assert res_batch.exit_code == 0, res_batch.output
    assert out_sdf.is_file()
    assert list(tmp_path.glob("*.pdbqt")) == []
    cli_mols = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(cli_mols) >= 5
    for m in cli_mols:
        rank = m.GetProp("POSE_RANK")
        assert m.GetProp("_Name").endswith(f"_{rank}")
        assert m.HasProp("SMILES") and len(m.GetProp("SMILES")) > 0
        assert m.HasProp("VINA RESULT") and m.HasProp("RMSD_LB") and m.HasProp("RMSD_UB")
        assert not m.HasProp("meeko")


def test_cli_yaml_config_validation_and_overrides(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1. Unknown config key raises a clear CLI parameter error
    bad_key_cfg = tmp_path / "bad_key.yaml"
    bad_key_cfg.write_text("exaustiveness: 16\n", encoding="utf-8")
    res_bad_key = runner.invoke(cli_main, ["--config", str(bad_key_cfg)])
    assert res_bad_key.exit_code != 0
    assert "Unknown config option" in res_bad_key.output

    # 2. Non-mapping YAML raises a clear error
    bad_type_cfg = tmp_path / "bad_type.yaml"
    bad_type_cfg.write_text("- not\n- a\n- mapping\n", encoding="utf-8")
    res_bad_type = runner.invoke(cli_main, ["--config", str(bad_type_cfg)])
    assert res_bad_type.exit_code != 0
    assert "YAML mapping" in res_bad_type.output

    # 3. Custom batch YAML config + CLI --ligand/--score_only and --limit overrides
    out_sdf = tmp_path / "cfg_batch.sdf"
    cfg_path = tmp_path / "screen.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"receptor: {RECEPTOR_PDB}",
                f"smiles_csv: {DRUGS_CSV}",
                "smi_col: SMILES",
                "name_col: ChEMBL ID",
                "limit: 5",
                f"autobox_ligand: {LIGAND_SDF}",
                "size_x: 20.0",
                "size_y: 20.0",
                "size_z: 20.0",
                "exhaustiveness: 4",
                "num_modes: 1",
                "scoring: vina",
                "optimizer: bfgs",
                "seed: 42",
                "score_only: false",
                "local_only: false",
                f"out: {out_sdf}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res_score_override = runner.invoke(
        cli_main,
        [
            "--config",
            str(cfg_path),
            "--ligand",
            str(LIGAND_SDF),
            "--score_only",
        ],
    )
    assert res_score_override.exit_code == 0, res_score_override.output
    assert "Affinity:" in res_score_override.output

    res_cfg = runner.invoke(cli_main, ["--config", str(cfg_path), "--limit", "2"])
    assert res_cfg.exit_code == 0, res_cfg.output
    assert "Docked 2 ligands" in res_cfg.output
    assert out_sdf.is_file()
    assert list(tmp_path.glob("*.pdbqt")) == []
    mols = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(mols) == 2


def test_python_embeddings_workflow(tmp_path: Path) -> None:
    """Mimics what is used in MolMiner"""
    """Verify the high-level 5-step VinaMetal workflow (prep -> dock -> save_dock_results)."""
    rec_pdbqt = tmp_path / "6t41_NoLig_Prep.pdbqt"
    out_sdf = tmp_path / "five_step_out.sdf"

    vm = VinaMetal(sf_name="vina", seed=42, optimizer="bfgs", cache_dir=tmp_path / "cache")
    vm.prep_receptor(receptor=RECEPTOR_PDB, savepath=rec_pdbqt)
    assert rec_pdbqt.is_file()

    prepped = vm.prep_compound(
        input_df=pd.read_csv(DRUGS_CSV).head(5),
        smi_col="SMILES",
        name_col="ChEMBL ID",
        show_progress=False,
        n_jobs=1,
    )
    assert len(prepped) == 5
    assert vm.compound_id == [p.name for p in prepped]
    assert vm.compound_smiles == [p.smiles for p in prepped]

    reference = vm.prep_crystal_lig(sdf_file=LIGAND_SDF)
    centroid = vm.get_grid_centroid(sdf_file=LIGAND_SDF)
    assert vm.centroid_coords == centroid

    poses = vm.dock(
        receptor=rec_pdbqt,
        crystal_lig=reference,
        to_dock=prepped,
        centroid=centroid,
        exhaustiveness=4,
        pose_number=2,
        grid_size=20,
        show_progress=False,
    )
    assert len(poses) == 5
    n_written = vm.save_dock_results(poses, sdf_savepath=out_sdf)
    assert n_written >= 5
    assert out_sdf.is_file()

    # Only the single prepared receptor .pdbqt should exist; zero per-ligand .pdbqt files
    pdbqts = list(tmp_path.glob("*.pdbqt"))
    assert pdbqts == [rec_pdbqt]

    mols = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
    assert len(mols) == n_written
    for m in mols:
        rank = m.GetProp("POSE_RANK")
        assert m.GetProp("_Name").endswith(f"_{rank}")
        assert m.HasProp("SMILES") and len(m.GetProp("SMILES")) > 0
        assert m.HasProp("VINA RESULT") and m.HasProp("RMSD_LB") and m.HasProp("RMSD_UB")
        assert not m.HasProp("meeko")
