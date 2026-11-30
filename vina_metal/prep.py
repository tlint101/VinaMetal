"""Molecule preparation and post-docking export utilities.

Adapted from MolMiner (https://github.com/tlint101/MolMiner, mminer/docking/autodock.py
and mminer/docking/interactions.py), Copyright Tony Eight Lin, Apache License 2.0.

Key modifications for vina-metal:
- All ligand preparation produces PDBQT strings in memory (never writing thousands
  of loose per-molecule .pdbqt files to disk).
- Docked PDBQT poses convert directly in memory via Meeko to RDKit ROMol objects
  and stream into a single combined .sdf file.
- Receptor preparation uses Meeko (``meeko.cli.mk_prepare_receptor``) directly
  on Python 3.11+ with no ``AutoDockTools_py3`` or OpenBabel dependency.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PreparedLigand:
    """In-memory prepared ligand ready for GPU docking."""

    name: str
    pdbqt: str
    smiles: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class DockedSDFRecord:
    """Single docked pose ready to be written into a combined .sdf file."""

    mol: Any  # rdkit.Chem.Mol
    name: str
    affinity: float
    pose_rank: int
    smiles: str | None = None
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    metadata: dict[str, Any] | None = None


def _require_rdkit() -> tuple[Any, Any, Any]:
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for molecule preparation. Run 'uv sync' or install 'rdkit'."
        ) from exc
    return Chem, AllChem, rdMolTransforms


def _require_meeko() -> tuple[Any, Any, Any, Any]:
    try:
        import meeko
    except ImportError as exc:
        raise ImportError(
            "Meeko is required for PDBQT conversion. Run 'uv sync' or install 'meeko'."
        ) from exc
    return (
        meeko.MoleculePreparation,
        meeko.PDBQTWriterLegacy,
        meeko.PDBQTMolecule,
        meeko.RDKitMolCreate,
    )


def prep_receptor(
    receptor: str | Path,
    savepath: str | Path,
    allow_bad_res: bool = True,
) -> Path:
    """Prepare a rigid receptor PDB/PQR file into PDBQT format via Meeko.

    Parameters
    ----------
    receptor:
        Input protein structure path (``.pdb`` or ``.pqr``).
    savepath:
        Destination ``.pdbqt`` file path.
    allow_bad_res:
        If ``True`` (default), pass ``-a`` to ``mk_prepare_receptor`` so waters
        or unrecognized non-standard residues are skipped rather than aborting
        preparation.
    """
    receptor_path = Path(receptor)
    if not receptor_path.is_file():
        raise FileNotFoundError(f"Receptor file not found: {receptor_path}")

    out_path = Path(savepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _prep_receptor_meeko(receptor_path, out_path, allow_bad_res=allow_bad_res)
    return out_path


def _prep_receptor_meeko(
    receptor_path: Path,
    out_path: Path,
    allow_bad_res: bool = True,
) -> None:
    """Convert receptor PDB/PQR -> rigid PDBQT using Meeko (`meeko.cli.mk_prepare_receptor`)."""
    _require_meeko()
    read_flag = "--read_pqr" if receptor_path.suffix.lower() == ".pqr" else "--read_pdb"
    cmd = [
        sys.executable,
        "-m",
        "meeko.cli.mk_prepare_receptor",
        read_flag,
        str(receptor_path),
        "-p",
        str(out_path),
    ]
    if allow_bad_res:
        cmd.append("-a")

    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        details = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"Meeko receptor preparation failed for '{receptor_path}' "
            f"(exit code {res.returncode}):\n{details}"
        )


def prep_smiles(
    smiles: str,
    name: str = "ligand",
    seed: int = 42,
    metadata: dict[str, Any] | None = None,
    rigid_macrocycles: bool = True,
) -> PreparedLigand | None:
    """Convert a single SMILES string into an in-memory PDBQT ligand via RDKit + Meeko.

    By default ``rigid_macrocycles=True`` keeps macrocycles and 7+-membered rings
    chemically closed (avoiding AutoDock4 ``CG0``/``G0`` broken-ring glue atoms).
    Returns ``None`` (with a warning) if the molecule cannot be parsed, 3D-embedded,
    or converted by Meeko (e.g., unsupported metals or multi-component salts).
    """
    Chem, AllChem, _ = _require_rdkit()
    MoleculePreparation, PDBQTWriterLegacy, _, _ = _require_meeko()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        warnings.warn(f"RDKit failed to parse SMILES for {name!r}: {smiles!r}", stacklevel=2)
        return None

    # For salt/multi-fragment SMILES, keep largest organic fragment (standard VS practice)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())

    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.maxIterations = 200
    params.useRandomCoords = False
    embed_status = AllChem.EmbedMolecule(mol, params)
    if embed_status != 0:
        # Fallback with random coordinates for macrocycles/complex rings
        params.useRandomCoords = True
        embed_status = AllChem.EmbedMolecule(mol, params)
        if embed_status != 0:
            warnings.warn(f"3D embedding failed for {name!r} ({smiles!r}); skipping.", stacklevel=2)
            return None

    try:
        preparator = MoleculePreparation(rigid_macrocycles=rigid_macrocycles)
        mol_setups = preparator.prepare(mol)
        for setup in mol_setups:
            pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(setup)
            if is_ok:
                return PreparedLigand(name=str(name), pdbqt=pdbqt_str, smiles=smiles, metadata=metadata)
            warnings.warn(f"Meeko conversion failed for {name!r}: {err_msg}", stacklevel=2)
    except Exception as exc:  # noqa: BLE001
        warnings.warn(f"Meeko raised {type(exc).__name__} for {name!r}: {exc}", stacklevel=2)

    return None


def _prep_smiles_worker(args: tuple[str, str, int, bool]) -> PreparedLigand | None:
    smi, name, seed, rigid_macrocycles = args
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prep_smiles(smi, name=name, seed=seed, rigid_macrocycles=rigid_macrocycles)


def prep_compounds(
    input_df: str | Path | Any,
    smi_col: str = "SMILES",
    name_col: str = "Name",
    seed: int = 42,
    show_progress: bool = True,
    n_jobs: int = 1,
    rigid_macrocycles: bool = True,
) -> list[PreparedLigand]:
    """Prepare compounds from a CSV path or pandas DataFrame strictly in memory.

    Adapted from ``MolMiner.docking.Vina.prep_compound``. Does NOT write any
    per-molecule ``.pdbqt`` files to disk. Set ``n_jobs > 1`` (or ``-1`` for all
    CPU cores) to parallelize RDKit 3D embedding + Meeko conversion across cores.
    """
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    if isinstance(input_df, (str, Path)):
        df = pd.read_csv(input_df)
    elif isinstance(input_df, pd.DataFrame):
        df = input_df
    else:
        raise ValueError("input_df must be a CSV path or pandas.DataFrame.")

    if smi_col not in df.columns:
        raise ValueError(f"Column {smi_col!r} not found in DataFrame.")
    if name_col not in df.columns:
        raise ValueError(f"Column {name_col!r} not found in DataFrame.")

    work: list[tuple[str, str, int, bool]] = []
    for idx, (smi, name) in enumerate(zip(df[smi_col].tolist(), df[name_col].tolist(), strict=True)):
        if not isinstance(smi, str) or not smi.strip():
            continue
        clean_name = str(name) if name is not None and str(name) != "nan" else f"mol_{idx}"
        work.append((smi.strip(), clean_name, int(seed), bool(rigid_macrocycles)))

    workers = (os.cpu_count() or 1) if n_jobs < 0 else max(1, int(n_jobs))

    if workers > 1 and len(work) >= 16:
        prepared: list[PreparedLigand] = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            it: Iterable[PreparedLigand | None] = pool.map(_prep_smiles_worker, work, chunksize=8)
            if show_progress:
                try:
                    from tqdm import tqdm

                    it = tqdm(it, total=len(work), desc=f"Preparing Compounds ({workers}T)")
                except ImportError:
                    pass
            for lig in it:
                if lig is not None:
                    prepared.append(lig)
        return prepared

    iterator: Iterable[tuple[str, str, int, bool]] = work
    if show_progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(work, total=len(work), desc="Preparing Compounds")
        except ImportError:
            pass

    prepared = []
    for smi, clean_name, s, rmc in iterator:
        lig = prep_smiles(smi, name=clean_name, seed=s, rigid_macrocycles=rmc)
        if lig is not None:
            prepared.append(lig)
    return prepared


def prep_sdf_ligand(
    sdf_file: str | Path,
    name: str | None = None,
    template_smi: str | None = None,
    savepath: str | Path | None = None,
    save_sdf: bool = False,
    rigid_macrocycles: bool = True,
) -> PreparedLigand:
    """Prepare a 3D ligand from an ``.sdf`` file (e.g. a co-crystal ligand) into PDBQT.

    Adapted from ``MolMiner.docking.Vina.prep_crystal_lig``. If ``template_smi`` is
    provided, bond orders are reassigned from the SMILES template while preserving
    the crystallographic 3D coordinates. If ``savepath`` is omitted, returns the
    PDBQT string purely in memory without writing to disk.
    """
    Chem, AllChem, _ = _require_rdkit()
    MoleculePreparation, PDBQTWriterLegacy, _, _ = _require_meeko()

    sdf_path = Path(sdf_file)
    if not sdf_path.is_file():
        raise FileNotFoundError(f"Ligand SDF file not found: {sdf_path}")

    suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=(template_smi is None))
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"Could not read a valid molecule from {sdf_path}")

    if template_smi is not None:
        try:
            cry_no_h = Chem.RemoveHs(mol, sanitize=False)
        except Exception:  # noqa: BLE001
            cry_no_h = mol
        template = Chem.MolFromSmiles(template_smi)
        if template is None:
            raise ValueError(f"Invalid template SMILES: {template_smi!r}")
        fixed_mol = AllChem.AssignBondOrdersFromTemplate(template, cry_no_h)
        Chem.SanitizeMol(fixed_mol)
        mol = Chem.AddHs(fixed_mol, addCoords=True)
    else:
        # Ensure explicit hydrogens with 3D coordinates exist for Meeko
        has_h = any(a.GetAtomicNum() == 1 for a in mol.GetAtoms())
        if not has_h:
            mol = Chem.AddHs(mol, addCoords=True)

    preparator = MoleculePreparation(rigid_macrocycles=rigid_macrocycles)
    mol_setups = preparator.prepare(mol)
    pdbqt_str: str | None = None
    for setup in mol_setups:
        out_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(setup)
        if is_ok:
            pdbqt_str = out_str
            break
        raise RuntimeError(f"Meeko failed to convert {sdf_path}: {err_msg}")

    if pdbqt_str is None:
        raise RuntimeError(f"Meeko produced no setups for {sdf_path}")

    if savepath is not None:
        save_p = Path(savepath)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        save_p.write_text(pdbqt_str, encoding="utf-8")
        if save_sdf:
            Chem.MolToMolFile(mol, str(save_p.with_suffix(".sdf")))

    raw_title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
    lig_name = name or raw_title or sdf_path.stem
    return PreparedLigand(name=lig_name, pdbqt=pdbqt_str, smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)))


def get_grid_centroid(sdf_file: str | Path) -> tuple[float, float, float]:
    """Compute the 3D (x, y, z) centroid of the first molecule in an ``.sdf`` file.

    Adapted from ``MolMiner.docking.Vina.get_grid_centroid``.
    """
    Chem, _, rdMolTransforms = _require_rdkit()
    sdf_path = Path(sdf_file)
    if not sdf_path.is_file():
        raise FileNotFoundError(f"SDF file not found: {sdf_path}")
    suppl = Chem.SDMolSupplier(str(sdf_path), sanitize=False, removeHs=False)
    mol = next((m for m in suppl if m is not None), None)
    if mol is None:
        raise ValueError(f"No valid molecule found in {sdf_path}")
    c = rdMolTransforms.ComputeCentroid(mol.GetConformer())
    return (float(c.x), float(c.y), float(c.z))


def split_pdbqt_models(pdbqt_text: str) -> list[tuple[str, float, float, float]]:
    """Split a multi-model PDBQT string into ``(model_pdbqt, affinity, rmsd_lb, rmsd_ub)``."""
    models: list[tuple[str, float, float, float]] = []
    cur_lines: list[str] = []
    in_model = False
    affinity = 0.0
    rmsd_lb = 0.0
    rmsd_ub = 0.0

    for line in pdbqt_text.splitlines(keepends=True):
        if line.startswith("MODEL"):
            if cur_lines:
                models.append(("".join(cur_lines), affinity, rmsd_lb, rmsd_ub))
            cur_lines = []
            in_model = True
            affinity = rmsd_lb = rmsd_ub = 0.0
        elif line.startswith("REMARK VINA RESULT:"):
            nums = re.findall(r"-?\d+(?:\.\d+)?", line)
            if len(nums) >= 1:
                affinity = float(nums[0])
            if len(nums) >= 2:
                rmsd_lb = float(nums[1])
            if len(nums) >= 3:
                rmsd_ub = float(nums[2])
            cur_lines.append(line)
        elif line.startswith("ENDMDL"):
            if cur_lines:
                models.append(("".join(cur_lines), affinity, rmsd_lb, rmsd_ub))
                cur_lines = []
            in_model = False
        else:
            cur_lines.append(line)

    if cur_lines and not in_model and not models:
        models.append(("".join(cur_lines), affinity, rmsd_lb, rmsd_ub))
    elif cur_lines and in_model:
        models.append(("".join(cur_lines), affinity, rmsd_lb, rmsd_ub))

    return models


def _mol_to_clean_smiles(mol: Any) -> str:
    """Derive a clean hydrogen-suppressed canonical SMILES from an RDKit Mol."""
    Chem, _, _ = _require_rdkit()
    try:
        return str(Chem.MolToSmiles(Chem.RemoveHs(mol)))
    except Exception:  # noqa: BLE001
        return str(Chem.MolToSmiles(mol))


def pdbqt_poses_to_rdkit(
    pdbqt_text: str,
    compound_name: str,
    smiles: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[DockedSDFRecord]:
    """Convert an in-memory multi-model docked PDBQT string to RDKit molecules via Meeko.

    Never reads or writes temporary ``.pdbqt`` files on disk. Each pose is named
    ``{compound_name}_{rank}`` and always carries a ``SMILES`` string (using the
    provided ``smiles`` when available, or deriving canonical SMILES via RDKit).
    """
    _, _, PDBQTMolecule, RDKitMolCreate = _require_meeko()

    resolved_smiles: str | None = smiles.strip() if isinstance(smiles, str) and smiles.strip() else None
    records: list[DockedSDFRecord] = []
    models = split_pdbqt_models(pdbqt_text)
    for rank, (model_str, affinity, rmsd_lb, rmsd_ub) in enumerate(models, start=1):
        try:
            pmol = PDBQTMolecule(model_str, skip_typing=True)
            rdmols = RDKitMolCreate.from_pdbqt_mol(pmol)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"Meeko RDKitMolCreate failed for {compound_name} pose {rank}: {exc}",
                stacklevel=2,
            )
            continue

        if not rdmols or rdmols[0] is None:
            continue
        mol = rdmols[0]
        if resolved_smiles is None:
            resolved_smiles = _mol_to_clean_smiles(mol)
        records.append(
            DockedSDFRecord(
                mol=mol,
                name=f"{compound_name}_{rank}",
                affinity=affinity,
                pose_rank=rank,
                smiles=resolved_smiles,
                rmsd_lb=rmsd_lb,
                rmsd_ub=rmsd_ub,
                metadata=metadata,
            )
        )
    return records


def stream_dock_results_sdf(
    records: Iterable[DockedSDFRecord],
    sdf_savepath: str | Path,
) -> int:
    """Stream docked poses directly into a single combined ``.sdf`` file.

    Each SDF record contains:
    - Molecule header title (``_Name``): ``{name}_{pose_rank}``
    - ``SMILES``: compound SMILES string
    - ``VINA RESULT``: predicted binding affinity (kcal/mol)
    - ``POSE_RANK``: 1-based pose index
    - ``RMSD_LB`` / ``RMSD_UB``: Vina RMSD lower/upper bounds vs. best mode (Å)

    Returns the number of poses written.
    """
    Chem, _, _ = _require_rdkit()
    out_path = Path(sdf_savepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with Chem.SDWriter(str(out_path)) as writer:
        for rec in records:
            mol = rec.mol
            if not isinstance(mol, Chem.Mol):
                continue
            # Strip Meeko's internal serialization tag so SDF properties remain clean
            if mol.HasProp("meeko"):
                mol.ClearProp("meeko")
            mol.SetProp("_Name", rec.name)
            pose_smiles = rec.smiles if (rec.smiles is not None and rec.smiles.strip()) else _mol_to_clean_smiles(mol)
            mol.SetProp("SMILES", pose_smiles)
            mol.SetProp("VINA RESULT", f"{rec.affinity:.3f}")
            mol.SetProp("POSE_RANK", str(rec.pose_rank))
            mol.SetProp("RMSD_LB", f"{rec.rmsd_lb:.3f}")
            mol.SetProp("RMSD_UB", f"{rec.rmsd_ub:.3f}")
            if rec.metadata:
                for k, v in rec.metadata.items():
                    if v is not None:
                        mol.SetProp(str(k), str(v))
            writer.write(mol)
            count += 1
    return count


def iter_pdbqt_results_to_records(
    docked_items: Iterable[tuple[str, str]],
) -> Iterator[DockedSDFRecord]:
    """Lazily convert ``(compound_name, docked_pdbqt_string)`` pairs to ``DockedSDFRecord``s."""
    for name, pdbqt_text in docked_items:
        yield from pdbqt_poses_to_rdkit(pdbqt_text, name)


def calculate_rmsd(
    ref_mol: str | Path | Any,
    query_mol: str | Path | Any,
    query_num: int = 0,
    add_hydrogen: bool = False,
) -> float:
    """Compute symmetry-aware heavy-atom RMSD without superposition (in place).

    Adapted from ``MolMiner.docking.interactions.calculate_rmsd``. Uses RDKit's
    ``rdMolAlign.CalcRMS`` (which does NOT align/superpose poses—crucial for redocking
    validation, since ``AllChem.GetBestRMS`` superposes coordinates!).
    """
    Chem, _, _ = _require_rdkit()
    from rdkit.Chem import rdMolAlign

    def _load(m: str | Path | Any, idx: int) -> Any:
        if isinstance(m, (str, Path)):
            suppl = Chem.SDMolSupplier(str(m), removeHs=not add_hydrogen)
            obj = suppl[idx]
            if obj is None:
                raise ValueError(f"Could not read molecule index {idx} from {m}")
            return obj
        return m

    mol1 = _load(ref_mol, 0)
    mol2 = _load(query_mol, query_num)

    if add_hydrogen:
        mol1 = Chem.AddHs(mol1, addCoords=True)
        mol2 = Chem.AddHs(mol2, addCoords=True)
    else:
        mol1 = Chem.RemoveHs(mol1)
        mol2 = Chem.RemoveHs(mol2)

    try:
        return float(rdMolAlign.CalcRMS(mol1, mol2))
    except Exception:  # noqa: BLE001
        # Fallback: direct heavy-atom coordinate distance if bond-order/matching differs
        c1 = np.asarray(mol1.GetConformer().GetPositions(), dtype=np.float64)
        c2 = np.asarray(mol2.GetConformer().GetPositions(), dtype=np.float64)
        if c1.shape != c2.shape:
            raise
        return float(np.sqrt(np.mean(np.sum((c1 - c2) ** 2, axis=1))))


def cleanup_temp_pdbqt_files(paths: Iterable[str | Path]) -> int:
    """Delete temporary `.pdbqt` files immediately after they are no longer needed."""
    removed = 0
    for p in paths:
        path = Path(p)
        if path.suffix.lower() == ".pdbqt" and path.is_file():
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed
