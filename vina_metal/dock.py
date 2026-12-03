"""High-level Apple Silicon Metal AutoDock Vina docking engine (``VinaMetal``)."""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np

from vina_metal import _metal_core, default_shader_dir  # type: ignore[attr-defined]
from vina_metal.atom_types import XS_TYPE_SIZE
from vina_metal.clustering import DockedPose, cluster_and_rank_poses
from vina_metal.pdbqt import (
    LigandModel,
    ReceptorModel,
    format_pose_pdbqt,
    parse_ligand_pdbqt,
    parse_receptor_pdbqt,
)
from vina_metal.prep import (
    PreparedLigand,
    pdbqt_poses_to_rdkit,
    stream_dock_results_sdf,
)
from vina_metal.prep import (
    get_grid_centroid as _get_grid_centroid,
)
from vina_metal.prep import (
    prep_compounds as _prep_compounds,
)
from vina_metal.prep import (
    prep_receptor as _prep_receptor,
)
from vina_metal.prep import (
    prep_sdf_ligand as _prep_sdf_ligand,
)
from vina_metal.scoring import PrecalcTable, build_precalc_table, conf_independent

OPTIMIZER_MAP: dict[str, int] = {
    "bfgs": 0,
    "rilc-bfgs": 1,
    "rilc_bfgs": 1,
    "lbfgs": 2,
    "l-bfgs": 2,
}


@dataclass
class BatchDockResult:
    """Docking output for one ligand in ``dock_batch``."""

    name: str
    ligand: LigandModel
    poses: list[DockedPose]
    pdbqt: str
    smiles: str | None = None
    metadata: dict[str, Any] | None = None

    @property
    def best_affinity(self) -> float | None:
        return self.poses[0].affinity if self.poses else None


def _compute_grid_geometry(
    center: tuple[float, float, float],
    box_size: tuple[float, float, float],
    spacing: float = 0.375,
) -> tuple[tuple[float, float, float], tuple[int, int, int], tuple[float, float, float]]:
    """Exact AutoDock Vina grid box rounding (even interval count -> odd point count)."""
    origins: list[float] = []
    dims: list[int] = []
    max_coords: list[float] = []
    for c, s in zip(center, box_size, strict=True):
        n = int(math.ceil(float(s) / spacing))
        if n % 2 == 1:
            n += 1
        n = max(2, n)
        real_size = n * spacing
        o = float(c) - 0.5 * real_size
        origins.append(o)
        dims.append(n + 1)
        max_coords.append(o + real_size)
    return (
        (origins[0], origins[1], origins[2]),
        (dims[0], dims[1], dims[2]),
        (max_coords[0], max_coords[1], max_coords[2]),
    )


def _build_receptor_cell_list(
    coords: np.ndarray,
    xs_types: np.ndarray,
    box_min: tuple[float, float, float],
    box_max: tuple[float, float, float],
    cutoff: float = 8.0,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[float, float, float],
    tuple[int, int, int],
    float,
    np.ndarray,
    np.ndarray,
]:
    """Filter receptor atoms to ``box ± cutoff`` and pack a CSR 3D spatial cell list."""
    bmin = np.array(box_min, dtype=np.float32) - np.float32(cutoff + 0.1)
    bmax = np.array(box_max, dtype=np.float32) + np.float32(cutoff + 0.1)

    in_range = np.all((coords >= bmin) & (coords <= bmax), axis=1)
    sub_coords = np.ascontiguousarray(coords[in_range], dtype=np.float32)
    sub_xs = np.ascontiguousarray(xs_types[in_range], dtype=np.int32)

    cell_size = float(cutoff)
    if len(sub_coords) == 0:
        cell_origin = (float(bmin[0]), float(bmin[1]), float(bmin[2]))
        cell_dims = (1, 1, 1)
        cell_offsets = np.array([0, 0], dtype=np.int32)
        cell_indices = np.zeros(0, dtype=np.int32)
        return sub_coords, sub_xs, cell_origin, cell_dims, cell_size, cell_offsets, cell_indices

    c_origin = np.floor(bmin).astype(np.float32)
    c_dims_arr = np.maximum(1, np.ceil((bmax - c_origin) / cell_size).astype(np.int32) + 1)
    cdx, cdy, cdz = int(c_dims_arr[0]), int(c_dims_arr[1]), int(c_dims_arr[2])
    total_cells = cdx * cdy * cdz

    ijk = np.floor((sub_coords - c_origin) / cell_size).astype(np.int32)
    ijk[:, 0] = np.clip(ijk[:, 0], 0, cdx - 1)
    ijk[:, 1] = np.clip(ijk[:, 1], 0, cdy - 1)
    ijk[:, 2] = np.clip(ijk[:, 2], 0, cdz - 1)
    cell_ids = (ijk[:, 0] * cdy + ijk[:, 1]) * cdz + ijk[:, 2]

    order = np.argsort(cell_ids, kind="stable").astype(np.int32)
    counts = np.bincount(cell_ids, minlength=total_cells).astype(np.int32)
    offsets = np.zeros(total_cells + 1, dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])

    return (
        sub_coords,
        sub_xs,
        (float(c_origin[0]), float(c_origin[1]), float(c_origin[2])),
        (cdx, cdy, cdz),
        cell_size,
        offsets,
        np.ascontiguousarray(order, dtype=np.int32),
    )


def _pack_ligands_for_gpu(
    ligands: list[LigandModel],
    xs_to_grid_idx: dict[int, int],
) -> dict[str, Any]:
    """Flatten a list of ``LigandModel`` objects into contiguous GPU arrays."""
    num_ligs = len(ligands)
    desc_int = np.zeros((num_ligs, 7), dtype=np.int32)
    gyrations = np.zeros(num_ligs, dtype=np.float32)

    all_rel_coords: list[np.ndarray] = []
    all_atom_meta: list[np.ndarray] = []
    all_node_geom: list[np.ndarray] = []
    all_node_meta: list[np.ndarray] = []
    all_intra: list[np.ndarray] = []

    atom_off = 0
    node_off = 0
    intra_off = 0
    max_atoms = 1
    max_nodes = 1
    max_torsions = 0

    for idx, lig in enumerate(ligands):
        n_a = lig.num_atoms
        n_n = lig.num_nodes
        n_i = len(lig.intra_pairs)
        n_t = lig.num_torsions

        # Gyration radius for Vina orientation mutation scaling
        heavy_c = lig.orig_coords[lig.heavy_mask]
        if len(heavy_c) > 1:
            diffs = heavy_c - np.mean(heavy_c, axis=0)
            gyr = float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))
        else:
            gyr = 1.0
        gyrations[idx] = max(1.0, gyr)

        desc_int[idx] = [atom_off, n_a, node_off, n_n, intra_off, n_i, n_t]
        max_atoms = max(max_atoms, n_a)
        max_nodes = max(max_nodes, n_n)
        max_torsions = max(max_torsions, n_t)

        all_rel_coords.append(np.ascontiguousarray(lig.rel_coords, dtype=np.float32))

        grid_idx = np.array(
            [xs_to_grid_idx.get(int(t), -1) if t >= 0 else -1 for t in lig.xs_types],
            dtype=np.int32,
        )
        am = np.stack([lig.atom_node_idx, grid_idx, lig.xs_types], axis=1).astype(np.int32)
        all_atom_meta.append(am)

        ng = np.zeros((n_n, 6), dtype=np.float32)
        nm = np.zeros((n_n, 4), dtype=np.int32)
        for ni, nd in enumerate(lig.nodes):
            ng[ni, 0:3] = nd.axis_origin_local
            ng[ni, 3:6] = nd.axis_dir_local
            nm[ni] = [nd.parent_idx, nd.torsion_idx, nd.atom_begin, nd.atom_end]
        all_node_geom.append(ng)
        all_node_meta.append(nm)

        if n_i > 0:
            all_intra.append(np.ascontiguousarray(lig.intra_pairs, dtype=np.int32))

        atom_off += n_a
        node_off += n_n
        intra_off += n_i

    rel_coords = (
        np.ascontiguousarray(np.concatenate(all_rel_coords, axis=0), dtype=np.float32)
        if all_rel_coords
        else np.zeros((0, 3), dtype=np.float32)
    )
    atom_meta = (
        np.ascontiguousarray(np.concatenate(all_atom_meta, axis=0), dtype=np.int32)
        if all_atom_meta
        else np.zeros((0, 3), dtype=np.int32)
    )
    node_geom = (
        np.ascontiguousarray(np.concatenate(all_node_geom, axis=0), dtype=np.float32)
        if all_node_geom
        else np.zeros((0, 6), dtype=np.float32)
    )
    node_meta = (
        np.ascontiguousarray(np.concatenate(all_node_meta, axis=0), dtype=np.int32)
        if all_node_meta
        else np.zeros((0, 4), dtype=np.int32)
    )
    intra_pairs = (
        np.ascontiguousarray(np.concatenate(all_intra, axis=0), dtype=np.int32)
        if all_intra
        else np.zeros((0, 3), dtype=np.int32)
    )

    return {
        "desc_int": desc_int,
        "gyrations": gyrations,
        "rel_coords": rel_coords,
        "atom_meta": atom_meta,
        "node_geom": node_geom,
        "node_meta": node_meta,
        "intra_pairs": intra_pairs,
        "max_atoms": max_atoms,
        "max_nodes": max_nodes,
        "max_torsions": max_torsions,
        "pose_stride": 7 + max_torsions,
    }


def initial_pose_vector(ligand: LigandModel, pose_stride: int) -> np.ndarray:
    """Construct the identity pose vector reproducing the input PDBQT coordinates."""
    vec = np.zeros(pose_stride, dtype=np.float32)
    vec[0:3] = ligand.root_origin_init
    vec[3:7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # identity quat (w, x, y, z)
    return vec


class VinaMetal:
    """Apple Silicon Metal-accelerated AutoDock Vina docking engine.

    API mirrors official ``vina.Vina`` while adding ``dock_batch()`` for high-throughput
    virtual screening across Apple Silicon Unified Memory.
    """

    def __init__(
        self,
        sf_name: str = "vina",
        seed: int = 42,
        optimizer: str = "bfgs",
        verbosity: int = 0,
        shader_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        """
        Initialize VinaMetal.

        :param sf_name: str
            Scoring function: ``"vina"`` (default) or ``"vinardo"``.
        :param seed: int
            Deterministic random seed for Monte Carlo docking trajectories (default: 42).
        :param optimizer: str
            Local energy minimizer: ``"bfgs"`` (default, highest accuracy; auto-switches to L-BFGS
            above 16 rotatable bonds), ``"rilc-bfgs"`` (~2x faster primary screening), or ``"lbfgs"``.
        :param verbosity: int
            Logging verbosity level (default: 0, silent; retained for ``vina.Vina`` compatibility).
        :param shader_dir: str or Path, optional
            Path to the directory containing ``.metal`` shader files. Uses bundled shaders if None.
        :param cache_dir: str or Path, optional
            Directory for persistent compiled Metal shader caches (``~/.cache/vina-metal/`` if None).
        """
        sf = sf_name.lower()
        if sf not in {"vina", "vinardo"}:
            raise ValueError(f"Unsupported scoring function {sf_name!r}; expected 'vina' or 'vinardo'.")
        opt_key = optimizer.lower()
        if opt_key not in OPTIMIZER_MAP:
            raise ValueError(f"Unsupported optimizer {optimizer!r}; choose from 'bfgs', 'rilc-bfgs', 'lbfgs'.")

        self.sf_name = sf
        self.seed = int(seed)
        self.optimizer = opt_key
        self.optimizer_mode = OPTIMIZER_MAP[opt_key]
        self.verbosity = int(verbosity)

        sdir = str(shader_dir) if shader_dir is not None else str(default_shader_dir())
        cdir = str(cache_dir) if cache_dir is not None else ""
        self._ctx = _metal_core.MetalContext(sdir, cdir)
        self._table: PrecalcTable = build_precalc_table(sf_name=self.sf_name)

        self._receptor: ReceptorModel | None = None
        self._grid_origin: tuple[float, float, float] | None = None
        self._grid_dims: tuple[int, int, int] | None = None
        self._grid_max: tuple[float, float, float] | None = None
        self._grid_spacing: float = 0.375
        self._active_xs_types: np.ndarray | None = None
        self._xs_to_grid_idx: dict[int, int] = {}
        self._last_grid_time_s: float = 0.0

        self._ligand: LigandModel | None = None
        self._current_pose: np.ndarray | None = None
        self._poses: list[DockedPose] = []

        # High-level MolMiner-style workflow state
        self.compound_id: list[str] | None = None
        self.compound_smiles: list[str | None] | None = None
        self.compounds_for_docking: list[PreparedLigand] | None = None
        self.centroid_coords: tuple[float, float, float] | None = None
        self.docking_poses: list[BatchDockResult] | None = None
        self._prepared_receptor: Path | None = None

    def prep_receptor(
        self,
        receptor: str | Path,
        savepath: str | Path,
        allow_bad_res: bool = True,
    ) -> Path:
        """Prepare a rigid receptor PDB/PQR file into PDBQT format via Meeko (delegates to ``vina_metal.prep``)."""
        out_path = _prep_receptor(
            receptor=receptor,
            savepath=savepath,
            allow_bad_res=allow_bad_res,
        )
        self._prepared_receptor = out_path
        return out_path

    def prep_compound(
        self,
        input_df: str | Path | Any,
        smi_col: str = "SMILES",
        name_col: str = "ChEMBL ID",
        seed: int | None = None,
        show_progress: bool = True,
        n_jobs: int = -1,
        rigid_macrocycles: bool = True,
    ) -> list[PreparedLigand]:
        """Prepare SMILES compounds from a CSV or DataFrame strictly in memory (zero ``.pdbqt`` files).

        Delegates to ``vina_metal.prep.prep_compounds`` and stores the prepared compounds,
        IDs, and SMILES strings on this ``VinaMetal`` instance.
        """
        ligs = _prep_compounds(
            input_df=input_df,
            smi_col=smi_col,
            name_col=name_col,
            seed=self.seed if seed is None else int(seed),
            show_progress=show_progress,
            n_jobs=n_jobs,
            rigid_macrocycles=rigid_macrocycles,
        )
        self.compounds_for_docking = ligs
        self.compound_id = [lig.name for lig in ligs]
        self.compound_smiles = [lig.smiles for lig in ligs]
        return ligs

    def prep_crystal_lig(
        self,
        sdf_file: str | Path,
        name: str | None = None,
        template_smi: str | None = None,
        savepath: str | Path | None = None,
        save_sdf: bool = False,
        rigid_macrocycles: bool = True,
    ) -> PreparedLigand:
        """Prepare a 3D co-crystal ligand from an ``.sdf`` file (delegates to ``vina_metal.prep``)."""
        return _prep_sdf_ligand(
            sdf_file=sdf_file,
            name=name,
            template_smi=template_smi,
            savepath=savepath,
            save_sdf=save_sdf,
            rigid_macrocycles=rigid_macrocycles,
        )

    def get_grid_centroid(self, sdf_file: str | Path) -> tuple[float, float, float]:
        """Compute the 3D ``(x, y, z)`` centroid of a co-crystal ``.sdf`` ligand."""
        self.centroid_coords = _get_grid_centroid(sdf_file=sdf_file)
        return self.centroid_coords

    def _run_crystal_check(self, crystal_lig: PreparedLigand | str | Path) -> None:
        """Score and locally minimize a reference co-crystal ligand as a pocket sanity check."""
        if isinstance(crystal_lig, PreparedLigand):
            self.set_ligand_from_string(crystal_lig.pdbqt, name=crystal_lig.name)
        elif isinstance(crystal_lig, Path) or (
            isinstance(crystal_lig, str) and "\n" not in crystal_lig and "ROOT" not in crystal_lig
        ):
            p = Path(crystal_lig)
            if p.suffix.lower() == ".sdf":
                prepped = _prep_sdf_ligand(p)
                self.set_ligand_from_string(prepped.pdbqt, name=prepped.name)
            else:
                self.set_ligand_from_file(p)
        else:
            self.set_ligand_from_string(crystal_lig, name="crystal_lig")

        e_before = self.score()
        e_after = self.optimize()
        print(f"Co-crystal score before minimization: {e_before[0]:.3f} (kcal/mol)")
        print(f"Co-crystal score after minimization : {e_after[0]:.3f} (kcal/mol)")

    def save_dock_results(
        self,
        dock_result: list[BatchDockResult] | None = None,
        sdf_savepath: str | Path = "output.sdf",
    ) -> int:
        """Stream docked poses into a single combined ``.sdf`` file with zero ``.pdbqt`` clutter.

        Returns the number of poses written.
        """
        results = dock_result if dock_result is not None else self.docking_poses
        if results is not None:
            def _iter_records():
                for res in results:
                    if res.pdbqt:
                        yield from pdbqt_poses_to_rdkit(
                            res.pdbqt,
                            res.name,
                            smiles=res.smiles,
                            metadata=res.metadata,
                        )

            return stream_dock_results_sdf(_iter_records(), sdf_savepath)

        if self._ligand is not None and self._poses:
            recs = pdbqt_poses_to_rdkit(self.poses(n_poses=len(self._poses)), self._ligand.name)
            return stream_dock_results_sdf(recs, sdf_savepath)

        raise ValueError("No docking poses available to save. Run dock() or dock_batch() first.")

    @property
    def device_info(self) -> Any:
        return self._ctx.device_info()

    @property
    def grid_origin(self) -> tuple[float, float, float] | None:
        return self._grid_origin

    @property
    def grid_dims(self) -> tuple[int, int, int] | None:
        return self._grid_dims

    @property
    def grid_max(self) -> tuple[float, float, float] | None:
        return self._grid_max

    def set_receptor(self, rigid_pdbqt_filename: str | Path) -> None:
        """Load rigid receptor from a PDBQT file."""
        self._receptor = parse_receptor_pdbqt(rigid_pdbqt_filename, is_string=False)

    def set_receptor_from_string(self, pdbqt_string: str) -> None:
        """Load rigid receptor from an in-memory PDBQT string."""
        self._receptor = parse_receptor_pdbqt(pdbqt_string, is_string=True)

    def set_ligand_from_file(self, pdbqt_filename: str | Path, name: str | None = None) -> None:
        """Load flexible ligand from a PDBQT file."""
        self._ligand = parse_ligand_pdbqt(pdbqt_filename, is_string=False, name=name)
        self._current_pose = initial_pose_vector(self._ligand, 7 + self._ligand.num_torsions)
        self._poses = []

    def set_ligand_from_string(self, pdbqt_string: str, name: str | None = None) -> None:
        """Load flexible ligand from an in-memory PDBQT string."""
        self._ligand = parse_ligand_pdbqt(pdbqt_string, is_string=True, name=name)
        self._current_pose = initial_pose_vector(self._ligand, 7 + self._ligand.num_torsions)
        self._poses = []

    def compute_vina_maps(
        self,
        center: list[float] | tuple[float, float, float],
        box_size: list[float] | tuple[float, float, float],
        spacing: float = 0.375,
        slope: float = 1e6,
        atom_types: list[int] | None = None,
        return_grids: bool = False,
    ) -> np.ndarray | None:
        """Compute 3D receptor affinity grids natively on Apple Silicon Metal GPU.

        By default computes all 19 standard X-Score heavy atom types once (~1-3 ms on M4)
        so the resident GPU grid maps can be reused across any ligand library.
        """
        if self._receptor is None:
            raise RuntimeError("Receptor must be set via set_receptor() before compute_vina_maps().")

        t0 = time.perf_counter()
        c_tup = (float(center[0]), float(center[1]), float(center[2]))
        b_tup = (float(box_size[0]), float(box_size[1]), float(box_size[2]))
        origin, dims, max_coord = _compute_grid_geometry(c_tup, b_tup, spacing=float(spacing))

        active_list = list(range(XS_TYPE_SIZE)) if atom_types is None else sorted(set(atom_types))
        active_arr = np.array(active_list, dtype=np.int32)
        self._active_xs_types = active_arr
        self._xs_to_grid_idx = {int(xs): i for i, xs in enumerate(active_list)}

        (
            sub_coords,
            sub_xs,
            cell_origin,
            cell_dims,
            cell_size,
            cell_offsets,
            cell_indices,
        ) = _build_receptor_cell_list(
            self._receptor.coords,
            self._receptor.xs_types,
            origin,
            max_coord,
            cutoff=self._table.cutoff,
        )

        total_pts = dims[0] * dims[1] * dims[2]
        out_floats = len(active_list) * total_pts
        out_buf = np.empty(out_floats, dtype=np.float32) if return_grids else np.empty(0, dtype=np.float32)

        self._ctx.build_affinity_grids(
            origin=origin,
            dims=dims,
            spacing=float(spacing),
            slope=float(slope),
            cutoff_sq=float(self._table.cutoff_sq),
            cell_origin=cell_origin,
            cell_dims=cell_dims,
            cell_size=cell_size,
            num_types=self._table.num_types,
            num_bins=self._table.num_bins,
            factor=float(self._table.factor),
            active_xs_types=active_arr,
            rec_coords=sub_coords,
            rec_xs_types=sub_xs,
            cell_offsets=cell_offsets,
            cell_atom_indices=cell_indices,
            precalc_smooth=self._table.gpu_smooth_flat(),
            out_grids=out_buf,
        )

        self._grid_origin = origin
        self._grid_dims = dims
        self._grid_max = max_coord
        self._grid_spacing = float(spacing)
        self._last_grid_time_s = time.perf_counter() - t0

        if return_grids:
            return out_buf.reshape(len(active_list), dims[0], dims[1], dims[2])
        return None

    def score_pose_batch_gpu(
        self,
        ligands: list[LigandModel],
        pose_ligand_ids: np.ndarray,
        poses: np.ndarray,
        v_curl: float = 1e30,
        use_non_cache: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Low-level GPU scoring of arbitrary poses: returns ``(energies[N,2], grads[N,D], coords[N,A,3])``."""
        if not self._ctx.has_affinity_grids():
            raise RuntimeError("Affinity maps must be built via compute_vina_maps() first.")

        packed = _pack_ligands_for_gpu(ligands, self._xs_to_grid_idx)
        num_poses = len(poses)
        grad_stride = 6 + packed["max_torsions"]

        poses_c = np.ascontiguousarray(poses, dtype=np.float32)
        lids_c = np.ascontiguousarray(pose_ligand_ids, dtype=np.int32)
        out_energies = np.zeros((num_poses, 2), dtype=np.float32)
        out_grads = np.zeros((num_poses, grad_stride), dtype=np.float32)
        out_coords = np.zeros((num_poses, packed["max_atoms"], 3), dtype=np.float32)

        self._ctx.score_poses(
            desc_int=packed["desc_int"],
            gyrations=packed["gyrations"],
            pose_ligand_ids=lids_c,
            rel_coords=packed["rel_coords"],
            atom_meta=packed["atom_meta"],
            node_geom=packed["node_geom"],
            node_meta=packed["node_meta"],
            intra_pairs=packed["intra_pairs"],
            poses=poses_c,
            max_atoms=packed["max_atoms"],
            max_nodes=packed["max_nodes"],
            v_curl=float(v_curl),
            use_non_cache=bool(use_non_cache),
            out_energies=out_energies,
            out_grads=out_grads,
            out_coords=out_coords,
        )
        return out_energies, out_grads, out_coords

    def score(self, use_non_cache: bool = True) -> np.ndarray:
        """Evaluate current ligand pose on Metal GPU: returns ``[affinity, inter, intra]``."""
        if self._ligand is None or self._current_pose is None:
            raise RuntimeError("Ligand must be set before calling score().")

        poses = self._current_pose[None, :]
        lids = np.array([0], dtype=np.int32)
        energies, _, _ = self.score_pose_batch_gpu(
            [self._ligand], lids, poses, v_curl=1e30, use_non_cache=use_non_cache
        )
        e_inter = float(energies[0, 0])
        e_intra = float(energies[0, 1])
        aff = conf_independent(e_inter, self._ligand.num_movable_torsions, self._table.rot_weight)
        return np.array([aff, e_inter, e_intra], dtype=np.float64)

    def optimize(self, max_steps: int = 0, use_non_cache: bool = True) -> np.ndarray:
        """Run local BFGS minimization on Metal GPU from current pose: returns ``[affinity, inter, intra]``."""
        if self._ligand is None or self._current_pose is None:
            raise RuntimeError("Ligand must be set before calling optimize().")
        if self._grid_origin is None or self._grid_max is None:
            raise RuntimeError("Affinity maps must be built before calling optimize().")

        lig = self._ligand
        packed = _pack_ligands_for_gpu([lig], self._xs_to_grid_idx)
        max_iters = int(max_steps) if max_steps > 0 else max(40, int((25 + lig.num_atoms) / 3) * 4)

        poses = np.ascontiguousarray(self._current_pose[None, :], dtype=np.float32)
        energies = np.zeros((1, 2), dtype=np.float32)
        lids = np.array([0], dtype=np.int32)

        # flags: bit 1 = local_only, bit 2 = use_non_cache (exact Vina optimize())
        opt_flags = 2 | (4 if use_non_cache else 0)
        self._ctx.run_docking_chunks(
            desc_int=packed["desc_int"],
            gyrations=packed["gyrations"],
            chain_ligand_ids=lids,
            rel_coords=packed["rel_coords"],
            atom_meta=packed["atom_meta"],
            node_geom=packed["node_geom"],
            node_meta=packed["node_meta"],
            intra_pairs=packed["intra_pairs"],
            box_min=self._grid_origin,
            box_max=self._grid_max,
            steps_per_chunk=0,
            num_chunks=1,
            max_bfgs_iters=max_iters,
            seed=self.seed,
            optimizer_mode=self.optimizer_mode,
            temperature=1.2,
            mutation_amplitude=2.0,
            max_atoms=packed["max_atoms"],
            max_nodes=packed["max_nodes"],
            max_torsions=packed["max_torsions"],
            flags=opt_flags,
            inout_poses=poses,
            out_energies=energies,
        )

        self._current_pose = poses[0].copy()
        exact_e, _, exact_c = self.score_pose_batch_gpu(
            [lig], lids, poses, v_curl=1e30, use_non_cache=use_non_cache
        )
        e_inter = float(exact_e[0, 0])
        e_intra = float(exact_e[0, 1])
        aff = conf_independent(e_inter, lig.num_movable_torsions, self._table.rot_weight)
        self._poses = [
            DockedPose(
                coords=exact_c[0, : lig.num_atoms].copy(),
                pose_vec=self._current_pose.copy(),
                e_inter=e_inter,
                e_intra=e_intra,
                affinity=aff,
            )
        ]
        return np.array([aff, e_inter, e_intra], dtype=np.float64)

    def _default_search_schedule(
        self,
        exhaustiveness: int,
        max_atoms: int,
        max_torsions: int,
        is_batch: bool,
        num_chains_override: int | None = None,
        mc_steps_override: int | None = None,
        max_evals: int = 0,
        num_ligands: int = 1,
        max_intra: int = 0,
    ) -> tuple[int, int, int, int]:
        """Compute Apple M4 GPU chain count, watchdog-safe MC chunk size, chunks, and BFGS iter cap."""
        ex = max(1, int(exhaustiveness))
        if num_chains_override is not None:
            chains = int(num_chains_override)
        elif is_batch:
            chains = max(48, ex * 8)
        else:
            chains = max(256, ex * 48)

        if mc_steps_override is not None:
            total_steps = int(mc_steps_override)
        else:
            base_steps = 28 + int(3 * min(max_torsions, 16))
            total_steps = max(28, min(80, base_steps))

        if max_evals > 0:
            max_bfgs = int(max_evals)
        else:
            # Exact AutoDock Vina formula: unsigned((25 + num_movable_atoms) / 3)
            max_bfgs = max(12, min(32, int((25 + max_atoms) / 3)))

        # Keep each Metal command buffer well under macOS's ~5-10s GPU watchdog timeout
        total_chains = max(1, int(num_ligands)) * chains
        per_thread_cost = (max_atoms + 4 * max_torsions + max_intra // 4) * max_bfgs
        work_per_step = total_chains * max(1, per_thread_cost)
        work_budget = 60_000_000 if max_torsions > 16 else 140_000_000
        max_chunk_steps = 4 if (max_torsions > 16 or max_atoms > 80) else 16
        safe_chunk_steps = max(1, min(max_chunk_steps, int(work_budget // max(1, work_per_step))))

        steps_per_chunk = min(safe_chunk_steps, total_steps) if total_steps > 0 else 1
        num_chunks = max(1, math.ceil(total_steps / steps_per_chunk))

        return chains, steps_per_chunk, num_chunks, max_bfgs

    @overload
    def dock(
        self,
        *,
        receptor: str | Path | None = ...,
        crystal_lig: PreparedLigand | str | Path | None = ...,
        to_dock: Sequence[LigandModel | PreparedLigand | tuple[str, str] | str | Path],
        centroid: Any | None = ...,
        grid_size: float | Sequence[float] = ...,
        pose_number: int | None = ...,
        exhaustiveness: int = ...,
        n_poses: int = ...,
        energy_range: float = ...,
        min_rmsd: float = ...,
        max_evals: int = ...,
        num_chains: int | None = ...,
        mc_steps: int | None = ...,
        batch_size: int = ...,
        sdf_savepath: str | Path | None = ...,
        show_progress: bool = ...,
    ) -> list[BatchDockResult]: ...

    @overload
    def dock(
        self,
        *,
        receptor: str | Path,
        crystal_lig: PreparedLigand | str | Path | None = ...,
        to_dock: Sequence[LigandModel | PreparedLigand | tuple[str, str] | str | Path] | None = ...,
        centroid: Any | None = ...,
        grid_size: float | Sequence[float] = ...,
        pose_number: int | None = ...,
        exhaustiveness: int = ...,
        n_poses: int = ...,
        energy_range: float = ...,
        min_rmsd: float = ...,
        max_evals: int = ...,
        num_chains: int | None = ...,
        mc_steps: int | None = ...,
        batch_size: int = ...,
        sdf_savepath: str | Path | None = ...,
        show_progress: bool = ...,
    ) -> list[BatchDockResult]: ...

    @overload
    def dock(
        self,
        exhaustiveness: int = ...,
        n_poses: int = ...,
        energy_range: float = ...,
        min_rmsd: float = ...,
        max_evals: int = ...,
        num_chains: int | None = ...,
        mc_steps: int | None = ...,
    ) -> list[DockedPose]: ...

    def dock(
        self,
        exhaustiveness: int = 8,
        n_poses: int = 20,
        energy_range: float = 3.0,
        min_rmsd: float = 1.0,
        max_evals: int = 0,
        num_chains: int | None = None,
        mc_steps: int | None = None,
        *,
        receptor: str | Path | None = None,
        crystal_lig: PreparedLigand | str | Path | None = None,
        to_dock: Sequence[LigandModel | PreparedLigand | tuple[str, str] | str | Path] | None = None,
        centroid: Any | None = None,
        grid_size: float | Sequence[float] = 20.0,
        pose_number: int | None = None,
        batch_size: int = 128,
        sdf_savepath: str | Path | None = None,
        show_progress: bool = True,
    ) -> list[DockedPose] | list[BatchDockResult]:
        """Dock either a single pre-loaded ligand (``vina.Vina`` style) or a compound batch (MolMiner style).

        When ``to_dock`` or ``receptor`` is provided, sets up the receptor and GPU affinity
        maps automatically, runs an optional ``crystal_lig`` score/optimize sanity check,
        docks all ligands in parallel on Apple Metal GPU, stores ``self.docking_poses``, and
        optionally streams all poses into a single ``sdf_savepath``.
        """
        if to_dock is not None or receptor is not None:
            rec_input = receptor if receptor is not None else self._prepared_receptor
            if rec_input is not None:
                rec_p = Path(rec_input)
                if rec_p.suffix.lower() != ".pdbqt":
                    with tempfile.TemporaryDirectory() as td:
                        tmp_rec = Path(td) / f"{rec_p.stem}.pdbqt"
                        _prep_receptor(rec_p, tmp_rec)
                        self.set_receptor(tmp_rec)
                else:
                    self.set_receptor(rec_p)
            elif self._receptor is None:
                raise RuntimeError(
                    "Receptor must be provided via receptor=..., prep_receptor(), or set_receptor()."
                )

            center_src = centroid if centroid is not None else self.centroid_coords
            if center_src is not None:
                if hasattr(center_src, "x") and hasattr(center_src, "y") and hasattr(center_src, "z"):
                    c_tuple = (float(center_src.x), float(center_src.y), float(center_src.z))
                else:
                    c_tuple = (float(center_src[0]), float(center_src[1]), float(center_src[2]))
                if isinstance(grid_size, (int, float)):
                    box = [float(grid_size), float(grid_size), float(grid_size)]
                else:
                    box = [float(grid_size[0]), float(grid_size[1]), float(grid_size[2])]
                self.compute_vina_maps(center=c_tuple, box_size=box)
            elif not self._ctx.has_affinity_grids():
                raise RuntimeError(
                    "Grid center must be provided via centroid=..., get_grid_centroid(), or compute_vina_maps()."
                )

            if crystal_lig is not None:
                self._run_crystal_check(crystal_lig)

            lig_list: list[LigandModel | PreparedLigand | tuple[str, str] | str | Path] = (
                list(to_dock) if to_dock is not None else list(self.compounds_for_docking or [])
            )
            if not lig_list:
                raise ValueError("No ligands provided. Pass to_dock=... or call prep_compound() first.")

            modes = int(pose_number) if pose_number is not None else (3 if n_poses == 20 else int(n_poses))
            batch_results = self.dock_batch(
                ligands=lig_list,
                exhaustiveness=exhaustiveness,
                n_poses=modes,
                energy_range=energy_range,
                min_rmsd=min_rmsd,
                max_evals=max_evals,
                chains_per_ligand=num_chains,
                mc_steps=mc_steps,
                batch_size=batch_size,
                sdf_out=sdf_savepath,
                show_progress=show_progress,
            )
            self.docking_poses = batch_results
            return batch_results

        if self._ligand is None:
            raise RuntimeError("Ligand must be set before calling dock().")

        results = self.dock_batch(
            ligands=[self._ligand],
            exhaustiveness=exhaustiveness,
            n_poses=n_poses,
            energy_range=energy_range,
            min_rmsd=min_rmsd,
            max_evals=max_evals,
            chains_per_ligand=num_chains,
            mc_steps=mc_steps,
            batch_size=1,
            _single_mode=True,
        )
        self._poses = results[0].poses if results else []
        if self._poses:
            self._current_pose = self._poses[0].pose_vec.copy()
        return self._poses

    def energies(self, n_poses: int = 9, energy_range: float = 3.0) -> np.ndarray:
        """Return ``(K, 4)`` array ``[affinity, rmsd_lb, rmsd_ub, inter_plus_intra]``."""
        selected = self._filtered_poses(n_poses=n_poses, energy_range=energy_range)
        if not selected:
            return np.zeros((0, 4), dtype=np.float64)
        return np.array(
            [[p.affinity, p.rmsd_lb, p.rmsd_ub, p.e_inter + p.e_intra] for p in selected],
            dtype=np.float64,
        )

    def poses(self, n_poses: int = 9, energy_range: float = 3.0) -> str:
        """Return multi-model docked PDBQT poses as a string in memory."""
        if self._ligand is None:
            raise RuntimeError("No ligand loaded.")
        selected = self._filtered_poses(n_poses=n_poses, energy_range=energy_range)
        return "".join(
            format_pose_pdbqt(
                self._ligand,
                p.coords,
                model_num=i,
                affinity=p.affinity,
                rmsd_lb=p.rmsd_lb,
                rmsd_ub=p.rmsd_ub,
            )
            for i, p in enumerate(selected, start=1)
        )

    def write_poses(
        self,
        pdbqt_filename: str | Path,
        n_poses: int = 9,
        energy_range: float = 3.0,
        overwrite: bool = False,
    ) -> Path:
        """Write docked poses to a PDBQT file."""
        out_p = Path(pdbqt_filename)
        if out_p.exists() and not overwrite:
            raise FileExistsError(f"Output file already exists (pass overwrite=True): {out_p}")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(self.poses(n_poses=n_poses, energy_range=energy_range), encoding="utf-8")
        return out_p

    def _filtered_poses(self, n_poses: int, energy_range: float) -> list[DockedPose]:
        if not self._poses:
            return []
        best_aff = self._poses[0].affinity
        out = [p for p in self._poses if (p.affinity - best_aff) <= energy_range]
        return out[:n_poses]

    def dock_batch(
        self,
        ligands: Sequence[LigandModel | PreparedLigand | tuple[str, str] | str | Path],
        exhaustiveness: int = 8,
        n_poses: int = 3,
        energy_range: float = 3.0,
        min_rmsd: float = 1.0,
        max_evals: int = 0,
        chains_per_ligand: int | None = None,
        mc_steps: int | None = None,
        batch_size: int = 128,
        sdf_out: str | Path | None = None,
        show_progress: bool = False,
        _single_mode: bool = False,
    ) -> list[BatchDockResult]:
        """Dock many ligands in parallel on Apple Silicon GPU sharing one resident receptor grid.

        Ligands are bucketed by size/torsion count to minimize Apple M4 32-wide SIMD divergence,
        and never write intermediate per-molecule ``.pdbqt`` files to disk. If ``sdf_out`` is
        given, all docked poses are converted in memory via Meeko and streamed into one ``.sdf``.
        """
        if self._grid_origin is None or self._grid_max is None or not self._ctx.has_affinity_grids():
            raise RuntimeError("Affinity maps must be computed via compute_vina_maps() before dock_batch().")

        if not ligands:
            return []

        # Parse inputs into LigandModel list while preserving original indices, SMILES & metadata
        parsed: list[tuple[int, LigandModel, str | None, dict[str, Any] | None]] = []
        for orig_idx, item in enumerate(ligands):
            if isinstance(item, LigandModel):
                parsed.append((orig_idx, item, None, None))
            elif isinstance(item, PreparedLigand):
                lm = parse_ligand_pdbqt(item.pdbqt, is_string=True, name=item.name)
                parsed.append((orig_idx, lm, item.smiles, item.metadata))
            elif isinstance(item, tuple) and len(item) == 2:
                name_s, pdbqt_s = item
                lm = parse_ligand_pdbqt(pdbqt_s, is_string=True, name=str(name_s))
                parsed.append((orig_idx, lm, None, None))
            elif isinstance(item, (str, Path)):
                s = str(item)
                if "\n" in s or "ROOT" in s:
                    lm = parse_ligand_pdbqt(s, is_string=True, name=f"lig_{orig_idx}")
                else:
                    lm = parse_ligand_pdbqt(Path(s), is_string=False)
                parsed.append((orig_idx, lm, None, None))
            else:
                raise TypeError(f"Unsupported ligand entry type: {type(item)}")

        # Separate normal (BFGS, N_tor <= 16), flexible (L-BFGS, 17-32), and ultra-heavy
        # macrocycles/peptides (>32 torsions or >90 atoms) and sort by complexity within
        # each group to minimize Apple GPU 32-wide SIMD divergence and command-buffer duration
        normal_entries = sorted(
            [e for e in parsed if e[1].num_torsions <= 16 and e[1].num_atoms <= 90],
            key=lambda e: e[1].num_atoms + 4 * e[1].num_torsions,
        )
        high_tor_entries = sorted(
            [e for e in parsed if (e[1].num_torsions > 16 or e[1].num_atoms > 90) and e[1].num_torsions <= 32 and e[1].num_atoms <= 110],
            key=lambda e: e[1].num_atoms + 4 * e[1].num_torsions,
        )
        giant_entries = sorted(
            [e for e in parsed if e[1].num_torsions > 32 or e[1].num_atoms > 110],
            key=lambda e: e[1].num_atoms + 4 * e[1].num_torsions,
        )

        results_by_orig: dict[int, BatchDockResult] = {}
        eff_batch = max(1, int(batch_size))

        # Cap total GPU chains per bucket so high exhaustiveness (e.g. 16-32) and large
        # macrocycles never exceed macOS's GPU command-buffer watchdog limit
        ex_val = max(1, int(exhaustiveness))
        if chains_per_ligand is not None:
            est_chains = max(1, int(chains_per_ligand))
        elif not _single_mode:
            est_chains = max(48, ex_val * 8)
        else:
            est_chains = max(256, ex_val * 48)
        normal_batch = max(1, min(eff_batch, max(1, 8192 // est_chains)))
        high_tor_batch = max(1, min(eff_batch, max(1, 2048 // est_chains)))
        giant_batch = max(1, min(eff_batch, max(1, 512 // est_chains)))

        buckets: list[list[tuple[int, LigandModel, str | None, dict[str, Any] | None]]] = []
        for group, bsz in (
            (normal_entries, normal_batch),
            (high_tor_entries, high_tor_batch),
            (giant_entries, giant_batch),
        ):
            for start in range(0, len(group), bsz):
                buckets.append(group[start : start + bsz])

        pbar: Any = None
        if show_progress and len(parsed) > 1:
            try:
                from tqdm import tqdm

                pbar = tqdm(total=len(parsed), desc="Docking with Metal", unit="lig")
            except ImportError:
                pbar = None

        try:
            for bucket_idx, chunk_entries in enumerate(buckets):
                chunk_ligs = [e[1] for e in chunk_entries]
                packed = _pack_ligands_for_gpu(chunk_ligs, self._xs_to_grid_idx)
                max_intra = max((len(lig.intra_pairs) for lig in chunk_ligs), default=0)

                n_chains_per_lig, steps_per_chunk, num_chunks, max_bfgs = self._default_search_schedule(
                    exhaustiveness=exhaustiveness,
                    max_atoms=packed["max_atoms"],
                    max_torsions=packed["max_torsions"],
                    is_batch=not _single_mode,
                    num_chains_override=chains_per_ligand,
                    mc_steps_override=mc_steps,
                    max_evals=max_evals,
                    num_ligands=len(chunk_ligs),
                    max_intra=max_intra,
                )

                num_ligs = len(chunk_ligs)
                total_chains = num_ligs * n_chains_per_lig
                chain_lids = np.repeat(np.arange(num_ligs, dtype=np.int32), n_chains_per_lig)

                poses_buf = np.zeros((total_chains, packed["pose_stride"]), dtype=np.float32)
                energies_buf = np.zeros((total_chains, 2), dtype=np.float32)

                bucket_seed = (self.seed + bucket_idx * 1000003) & 0xFFFFFFFF

                self._ctx.run_docking_chunks(
                    desc_int=packed["desc_int"],
                    gyrations=packed["gyrations"],
                    chain_ligand_ids=chain_lids,
                    rel_coords=packed["rel_coords"],
                    atom_meta=packed["atom_meta"],
                    node_geom=packed["node_geom"],
                    node_meta=packed["node_meta"],
                    intra_pairs=packed["intra_pairs"],
                    box_min=self._grid_origin,
                    box_max=self._grid_max,
                    steps_per_chunk=steps_per_chunk,
                    num_chunks=num_chunks,
                    max_bfgs_iters=max_bfgs,
                    seed=bucket_seed,
                    optimizer_mode=self.optimizer_mode,
                    temperature=1.2,
                    mutation_amplitude=2.0,
                    max_atoms=packed["max_atoms"],
                    max_nodes=packed["max_nodes"],
                    max_torsions=packed["max_torsions"],
                    flags=1,  # bit 0: init_random_pose
                    inout_poses=poses_buf,
                    out_energies=energies_buf,
                )

                # Select diverse top-K candidate chains per ligand for exact non_cache GPU refinement
                # (pre-deduplicating near-identical poses prevents 30 copies of mode 1 from crowding out mode 2!)
                top_k_per_lig = min(n_chains_per_lig, max(n_poses * 2, 12))
                cand_indices: list[int] = []
                cand_lids: list[int] = []
                lig_cand_slices: list[tuple[int, int]] = []

                for li in range(num_ligs):
                    c_start = li * n_chains_per_lig
                    c_end = c_start + n_chains_per_lig
                    totals = energies_buf[c_start:c_end, 0] + energies_buf[c_start:c_end, 1]
                    totals = np.where(np.isfinite(totals), totals, np.inf)
                    order = np.argsort(totals)

                    slice_begin = len(cand_indices)
                    picked_local: list[int] = []
                    picked_poses: list[np.ndarray] = []
                    pose_len_li = 7 + chunk_ligs[li].num_torsions

                    for b in order:
                        bi = int(b)
                        if not np.isfinite(totals[bi]):
                            break
                        pvec = poses_buf[c_start + bi, :pose_len_li]
                        # Skip near-identical copies (same translation within 0.6 A & same orientation)
                        is_dup = False
                        for prev_p in picked_poses:
                            dp = pvec[:3] - prev_p[:3]
                            if float(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]) < 0.36:
                                qdot = abs(float(np.dot(pvec[3:7], prev_p[3:7])))
                                if qdot > 0.96:
                                    is_dup = True
                                    break
                        if is_dup:
                            continue
                        picked_local.append(bi)
                        picked_poses.append(pvec)
                        if len(picked_local) >= top_k_per_lig:
                            break

                    # Fallback if all chains collapsed to fewer than 1 pose
                    if not picked_local and len(order) > 0:
                        picked_local.append(int(order[0]))

                    for bi in picked_local:
                        cand_indices.append(c_start + bi)
                        cand_lids.append(li)
                    lig_cand_slices.append((slice_begin, len(cand_indices)))

                cand_poses = np.ascontiguousarray(poses_buf[cand_indices], dtype=np.float32)
                cand_lids_arr = np.array(cand_lids, dtype=np.int32)

                # Exact AutoDock Vina post-search non_cache BFGS refinement on GPU over top candidates
                refine_energies = np.zeros((len(cand_poses), 2), dtype=np.float32)
                self._ctx.run_docking_chunks(
                    desc_int=packed["desc_int"],
                    gyrations=packed["gyrations"],
                    chain_ligand_ids=cand_lids_arr,
                    rel_coords=packed["rel_coords"],
                    atom_meta=packed["atom_meta"],
                    node_geom=packed["node_geom"],
                    node_meta=packed["node_meta"],
                    intra_pairs=packed["intra_pairs"],
                    box_min=self._grid_origin,
                    box_max=self._grid_max,
                    steps_per_chunk=0,
                    num_chunks=1,
                    max_bfgs_iters=max(15, max_bfgs),
                    seed=bucket_seed,
                    optimizer_mode=0,  # Exact BFGS (auto L-BFGS above 16 torsions) for final refinement
                    temperature=1.2,
                    mutation_amplitude=2.0,
                    max_atoms=packed["max_atoms"],
                    max_nodes=packed["max_nodes"],
                    max_torsions=packed["max_torsions"],
                    flags=2 | 4,  # local_only + exact non_cache pairwise refinement
                    inout_poses=cand_poses,
                    out_energies=refine_energies,
                )

                # Single fast GPU pass: uncurled exact non_cache energy + exact 3D world coords
                exact_e, _, exact_coords = self.score_pose_batch_gpu(
                    chunk_ligs, cand_lids_arr, cand_poses, v_curl=1e30, use_non_cache=True
                )

                for li, (orig_idx, lig, smi, meta) in enumerate(chunk_entries):
                    sb, se = lig_cand_slices[li]
                    cands: list[DockedPose] = []
                    for ci in range(sb, se):
                        ei = float(exact_e[ci, 0])
                        ea = float(exact_e[ci, 1])
                        cands.append(
                            DockedPose(
                                coords=exact_coords[ci, : lig.num_atoms].copy(),
                                pose_vec=cand_poses[ci, : 7 + lig.num_torsions].copy(),
                                e_inter=ei,
                                e_intra=ea,
                                affinity=conf_independent(
                                    ei, lig.num_movable_torsions, self._table.rot_weight
                                ),
                            )
                        )

                    ranked = cluster_and_rank_poses(
                        cands,
                        heavy_mask=lig.heavy_mask,
                        xs_types=lig.xs_types,
                        num_movable_torsions=lig.num_movable_torsions,
                        rot_weight=self._table.rot_weight,
                        num_modes=n_poses,
                        energy_range=energy_range,
                        min_rmsd=min_rmsd,
                    )

                    pdbqt_str = "".join(
                        format_pose_pdbqt(
                            lig,
                            p.coords,
                            model_num=rank,
                            affinity=p.affinity,
                            rmsd_lb=p.rmsd_lb,
                            rmsd_ub=p.rmsd_ub,
                        )
                        for rank, p in enumerate(ranked, start=1)
                    )

                    results_by_orig[orig_idx] = BatchDockResult(
                        name=lig.name,
                        ligand=lig,
                        poses=ranked,
                        pdbqt=pdbqt_str,
                        smiles=smi,
                        metadata=meta,
                    )

                if pbar is not None:
                    pbar.update(num_ligs)
        finally:
            if pbar is not None:
                pbar.close()

        ordered_results = [results_by_orig[i] for i in range(len(ligands))]

        if sdf_out is not None:
            def _iter_records():
                for res in ordered_results:
                    if res.pdbqt:
                        yield from pdbqt_poses_to_rdkit(
                            res.pdbqt,
                            res.name,
                            smiles=res.smiles,
                            metadata=res.metadata,
                        )

            stream_dock_results_sdf(_iter_records(), sdf_out)

        return ordered_results
