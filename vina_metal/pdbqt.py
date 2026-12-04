"""PDBQT parser, torsion-tree flattener, intramolecular pair builder, and pose writer.

Matches AutoDock Vina's PDBQT parsing, rotatable-bond kinematics, 1-2/1-3/1-4
intramolecular pair exclusion, and multi-model output formatting (Trott & Olson,
J. Comput. Chem. 2010), plus SMINA partial-charge parsing (1-indexed columns 69..76)
and unified heavy-atom typing (Koes et al., JCIM 2013; Huey et al., JCC 2007).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vina_metal.atom_types import (
    SMINA_TYPE_SIZE,
    XS_TYPE_SIZE,
    assign_smina_types,
    assign_xs_types,
    detect_covalent_bonds,
    parse_ad_type,
    triangular_pair_index,
)


@dataclass
class PDBQTAtomRecord:
    """Raw parsed ATOM/HETATM line from a PDBQT file."""

    line: str
    serial: int
    name: str
    coord: tuple[float, float, float]
    ad_label: str
    ad_type: int
    is_non_ad_metal: bool
    charge: float = 0.0


@dataclass
class ReceptorModel:
    """Rigid receptor parsed from PDBQT, ready for Metal grid generation."""

    coords: np.ndarray  # (N_xs_heavy, 3) float32
    xs_types: np.ndarray  # (N_xs_heavy,) int32
    all_coords: np.ndarray  # (N_all, 3) float64
    all_xs_types: np.ndarray  # (N_all,) int32
    charges: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )  # (N_xs_heavy,) float32
    all_charges: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float64)
    )  # (N_all,) float64
    all_smina_types: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )  # (N_all,) int32

    def heavy_atoms_for(self, taxonomy: str = "xs19") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return receptor heavy-atom coordinates, types, and charges for the active taxonomy.

        Slicing from ``all_coords``/``all_charges`` using the active taxonomy's ``types >= 0``
        mask prevents misalignment for elements whose inclusion differs between ``xs19`` and
        ``smina`` (such as ``At`` or ``B``).

        :param taxonomy: str
            Atom typing taxonomy: ``"xs19"`` (default) or ``"smina"``.
        :return: tuple[np.ndarray, np.ndarray, np.ndarray]
            Contiguous ``(coords_f32, types_i32, charges_f32)`` arrays for active heavy atoms.
        """
        tax = taxonomy.strip().lower()
        if tax == "xs19":
            types_all = self.all_xs_types
        elif tax == "smina":
            types_all = self.all_smina_types
        else:
            raise ValueError(
                f"Unsupported atom taxonomy {taxonomy!r}; expected 'xs19' or 'smina'."
            )
        if len(types_all) == 0 and len(self.all_coords) > 0:
            raise ValueError(
                f"ReceptorModel does not contain atom types for taxonomy {taxonomy!r}."
            )
        mask = types_all >= 0
        coords_f32 = np.ascontiguousarray(self.all_coords[mask], dtype=np.float32)
        types_i32 = np.ascontiguousarray(types_all[mask], dtype=np.int32)
        if len(self.all_charges) == len(self.all_coords):
            charges_f32 = np.ascontiguousarray(self.all_charges[mask], dtype=np.float32)
        elif tax == "xs19" and len(self.charges) == len(types_i32):
            charges_f32 = np.ascontiguousarray(self.charges, dtype=np.float32)
        else:
            charges_f32 = np.zeros(len(types_i32), dtype=np.float32)
        return coords_f32, types_i32, charges_f32


@dataclass
class FlatTorsionNode:
    """One rigid segment in topological BFS/DFS order (parent_idx < node_idx)."""

    parent_idx: int  # -1 for root (node 0)
    torsion_idx: int  # -1 for root, else 0..num_torsions-1
    axis_origin_local: tuple[float, float, float]  # in parent's local frame
    axis_dir_local: tuple[float, float, float]  # unit vector in parent's local frame
    world_origin_init: tuple[float, float, float]  # initial PDBQT world origin
    atom_begin: int  # slice start into reordered ligand atoms
    atom_end: int  # slice end (exclusive)
    parent_serial: int
    child_serial: int


@dataclass
class LigandModel:
    """Flexible ligand with flattened GPU-ready torsion tree and intramolecular pairs."""

    name: str
    source_lines: list[str]
    atom_line_indices: list[int]  # maps reordered atom idx -> line index in source_lines
    orig_coords: np.ndarray  # (N_atoms, 3) float64, reordered by node
    rel_coords: np.ndarray  # (N_atoms, 3) float32, in each atom's node local frame
    atom_node_idx: np.ndarray  # (N_atoms,) int32
    xs_types: np.ndarray  # (N_atoms,) int32 (-1 for H/ignored)
    heavy_mask: np.ndarray  # (N_atoms,) bool
    nodes: list[FlatTorsionNode]
    intra_pairs: np.ndarray  # (N_intra, 3) int32: [atom_i, atom_j, pair_type_idx] (xs19)
    num_torsions: int  # total BRANCH count (degrees of freedom)
    num_movable_torsions: float  # exact Vina/SMINA weighted active rotatable bonds (1.0 heavy, 0.5 terminal H-only)
    root_origin_init: np.ndarray  # (3,) float32 — initial root center
    charges: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )  # (N_atoms,) float32
    smina_types: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32)
    )  # (N_atoms,) int32 (-1 for H/ignored)
    intra_atom_pairs: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int32)
    )  # (N_intra_union, 2) int32: [atom_i, atom_j]
    num_heavy_torsions: int = 0
    num_heavy_atoms: int = 0

    @property
    def num_atoms(self) -> int:
        """
        Total number of parsed atoms in the ligand (including polar hydrogens).

        :return: int
            Atom count.
        """
        return int(len(self.xs_types))

    @property
    def num_nodes(self) -> int:
        """
        Number of rigid torsion-tree segments (root plus all branches).

        :return: int
            Node count.
        """
        return len(self.nodes)

    @property
    def active_xs_types(self) -> list[int]:
        """
        Sorted unique Vina X-Score (``xs19``) atom types present in the ligand.

        :return: list[int]
            Non-negative XS atom type indices.
        """
        return sorted({int(t) for t in self.xs_types if t >= 0})

    @property
    def active_smina_types(self) -> list[int]:
        """
        Sorted unique unified SMINA heavy-atom types present in the ligand.

        :return: list[int]
            Non-negative SMINA atom type indices.
        """
        return sorted({int(t) for t in self.smina_types if t >= 0})

    def intra_pairs_for(self, taxonomy: str = "xs19") -> np.ndarray:
        """
        Return intramolecular interacting heavy-atom pairs indexed for ``taxonomy``.

        :param taxonomy: str
            Atom typing taxonomy: ``"xs19"`` (default) or ``"smina"``.
        :return: np.ndarray
            ``(N_intra, 3)`` ``int32`` array of ``[atom_i, atom_j, pair_type_idx]`` rows.
        """
        tax = taxonomy.strip().lower()
        if tax == "xs19":
            return self.intra_pairs
        if tax != "smina":
            raise ValueError(
                f"Unsupported atom taxonomy {taxonomy!r}; expected 'xs19' or 'smina'."
            )
        if len(self.smina_types) == 0 and self.num_atoms > 0:
            raise ValueError("LigandModel does not contain populated smina_types.")
        if len(self.intra_atom_pairs) == 0:
            return np.zeros((0, 3), dtype=np.int32)

        pairs: list[tuple[int, int, int]] = []
        for ai_raw, aj_raw in self.intra_atom_pairs:
            ai = int(ai_raw)
            aj = int(aj_raw)
            ti = int(self.smina_types[ai])
            tj = int(self.smina_types[aj])
            if ti >= 0 and tj >= 0:
                pair_idx = triangular_pair_index(ti, tj, SMINA_TYPE_SIZE)
                pairs.append((ai, aj, pair_idx))
        return np.array(pairs, dtype=np.int32) if pairs else np.zeros((0, 3), dtype=np.int32)


def _parse_charge_from_atom_line(line: str) -> float:
    """
    Parse partial atomic charge from PDBQT 1-indexed columns 69..76 (``line[68:76]``).

    Matches upstream SMINA/AutoDock ``parse_pdbqt.cpp`` (8-character field; Koes et al.,
    JCIM 2013), with a whitespace-token fallback for non-fixed-width lines and ``0.0``
    default for uncharged or truncated lines (never mistaking occupancy/B-factor for charge).

    :param line: str
        Raw ``ATOM`` or ``HETATM`` line from a PDBQT file.
    :return: float
        Parsed partial atomic charge in elementary charge units (``0.0`` if absent).
    """
    if len(line) >= 76:
        raw = line[68:76].strip()
        if raw:
            try:
                return float(raw)
            except ValueError:
                pass
        elif len(line) >= 78 and line[77:].strip():
            # Fixed-width PDBQT line with explicitly blank charge columns 69..76
            return 0.0

    tail = line[54:].split() if len(line) > 54 else []
    if len(tail) >= 4:
        try:
            return float(tail[-2])
        except ValueError:
            return 0.0
    return 0.0


def _parse_atom_line(line: str) -> PDBQTAtomRecord:
    """
    Parse a single PDBQT ``ATOM`` or ``HETATM`` line into a ``PDBQTAtomRecord``.

    :param line: str
        Raw fixed-width PDBQT atom line.
    :return: PDBQTAtomRecord
        Parsed serial, name, 3D coordinates, partial charge, and AutoDock4 atom type.
    """
    serial = int(line[6:11].strip())
    name = line[12:16].strip()
    x = float(line[30:38].strip())
    y = float(line[38:46].strip())
    z = float(line[46:54].strip())
    charge = _parse_charge_from_atom_line(line)

    # Standard PDBQT places AD4 type starting at col 77 (2 chars normally, 3 chars for CG0..CG3)
    ad_str = line[77:].strip() if len(line) >= 78 else ""
    if not ad_str:
        tokens = line.split()
        ad_str = tokens[-1] if tokens else ""

    ad_type, is_non_ad_metal = parse_ad_type(ad_str)
    return PDBQTAtomRecord(
        line=line,
        serial=serial,
        name=name,
        coord=(x, y, z),
        ad_label=ad_str,
        ad_type=ad_type,
        is_non_ad_metal=is_non_ad_metal,
        charge=charge,
    )


def parse_receptor_pdbqt(source: str | Path, is_string: bool = False) -> ReceptorModel:
    """
    Parse a rigid receptor PDBQT file or string and assign Vina XS and SMINA atom types.

    Extracts coordinates, partial charges (columns 69..76), covalent bond connectivity,
    and both 19-type XS (Trott & Olson, J. Comput. Chem. 2010) and 26-type unified SMINA
    (Koes et al., JCIM 2013; Huey et al., JCC 2007) heavy-atom assignments.

    :param source: str or Path
        Path to a receptor ``.pdbqt`` file, or raw PDBQT text when ``is_string=True``.
    :param is_string: bool
        If True, treat ``source`` as an in-memory PDBQT string rather than a file path
        (default: False).
    :return: ReceptorModel
        Parsed rigid receptor model ready for Metal affinity grid generation.
    """
    text = str(source) if is_string else Path(source).read_text(encoding="utf-8", errors="replace")
    records: list[PDBQTAtomRecord] = []
    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            records.append(_parse_atom_line(line))

    if not records:
        raise ValueError("No ATOM/HETATM records found in receptor PDBQT.")

    coords = np.array([r.coord for r in records], dtype=np.float64)
    ad_types = np.array([r.ad_type for r in records], dtype=np.int32)
    non_ad_metals = np.array([r.is_non_ad_metal for r in records], dtype=bool)
    all_charges = np.array([r.charge for r in records], dtype=np.float64)
    ad_labels = [r.ad_label for r in records]

    adj = detect_covalent_bonds(coords, ad_types, non_ad_metals)
    xs_types = assign_xs_types(ad_types, non_ad_metals, adj)
    smina_types = assign_smina_types(ad_types, non_ad_metals, adj, ad_labels=ad_labels)

    heavy = xs_types >= 0
    return ReceptorModel(
        coords=coords[heavy].astype(np.float32, copy=True),
        xs_types=xs_types[heavy].astype(np.int32, copy=True),
        all_coords=coords,
        all_xs_types=xs_types,
        charges=all_charges[heavy].astype(np.float32, copy=True),
        all_charges=all_charges,
        all_smina_types=smina_types,
    )


def _graph_distances_up_to(adj: list[list[int]], max_depth: int = 3) -> list[set[int]]:
    """
    Compute for each atom the set of atoms within ``max_depth`` covalent bonds.

    Used to exclude 1-2, 1-3, and 1-4 covalently connected pairs from intramolecular
    non-bonded interactions (Trott & Olson, J. Comput. Chem. 2010).

    :param adj: list[list[int]]
        Undirected covalent bond adjacency list of length ``N``.
    :param max_depth: int
        Maximum bond-graph hop distance to include (default: 3, covering 1-2/1-3/1-4 pairs).
    :return: list[set[int]]
        List of length ``N`` where entry ``i`` contains all atom indices within
        ``max_depth`` bonds of atom ``i`` (including ``i`` itself).
    """
    n = len(adj)
    excluded: list[set[int]] = []
    for start in range(n):
        visited = {start}
        q: deque[tuple[int, int]] = deque([(start, 0)])
        while q:
            u, d = q.popleft()
            if d == max_depth:
                continue
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append((v, d + 1))
        excluded.append(visited)
    return excluded


def parse_ligand_pdbqt(
    source: str | Path,
    is_string: bool = False,
    name: str | None = None,
) -> LigandModel:
    """
    Parse a flexible ligand PDBQT file or string into a flattened GPU-ready ``LigandModel``.

    Builds the topological torsion tree from ``ROOT``/``BRANCH``/``ENDBRANCH`` records,
    parses partial charges (columns 69..76), assigns both Vina XS (Trott & Olson,
    J. Comput. Chem. 2010) and SMINA (Koes et al., JCIM 2013) heavy-atom types, counts
    movable torsions, and precomputes non-excluded intramolecular interacting pairs.

    :param source: str or Path
        Path to a ligand ``.pdbqt`` file, or raw PDBQT text when ``is_string=True``.
    :param is_string: bool
        If True, treat ``source`` as an in-memory PDBQT string rather than a file path
        (default: False).
    :param name: str or None
        Optional explicit ligand name overriding ``REMARK  Name =`` or the filename stem
        (default: None).
    :return: LigandModel
        Parsed flexible ligand with flattened torsion nodes, charges, and intra pairs.
    """
    if is_string:
        text = str(source)
        lig_name = name or "ligand"
    else:
        p = Path(source)
        text = p.read_text(encoding="utf-8", errors="replace")
        lig_name = name or p.stem

    lines = text.splitlines()

    # Temporary tree nodes built while scanning ROOT / BRANCH / ENDBRANCH
    class _RawNode:
        def __init__(self, parent_id: int, p_serial: int, c_serial: int) -> None:
            self.parent_id = parent_id
            self.parent_serial = p_serial
            self.child_serial = c_serial
            self.atom_indices: list[int] = []

    raw_nodes: list[_RawNode] = [_RawNode(parent_id=-1, p_serial=-1, c_serial=-1)]
    node_stack: list[int] = [0]

    raw_records: list[PDBQTAtomRecord] = []
    raw_line_indices: list[int] = []
    serial_to_raw_idx: dict[int, int] = {}
    branch_serial_pairs: list[tuple[int, int]] = []

    for line_idx, line in enumerate(lines):
        if line.startswith("REMARK  Name =") and name is None:
            cand = line.split("=", 1)[1].strip()
            if cand:
                lig_name = cand
        elif line.startswith(("ATOM  ", "HETATM")):
            rec = _parse_atom_line(line)
            raw_idx = len(raw_records)
            raw_records.append(rec)
            raw_line_indices.append(line_idx)
            serial_to_raw_idx[rec.serial] = raw_idx
            raw_nodes[node_stack[-1]].atom_indices.append(raw_idx)
        elif line.startswith("BRANCH"):
            parts = line.split()
            p_ser = int(parts[1])
            c_ser = int(parts[2])
            branch_serial_pairs.append((p_ser, c_ser))
            new_node_id = len(raw_nodes)
            raw_nodes.append(_RawNode(parent_id=node_stack[-1], p_serial=p_ser, c_serial=c_ser))
            node_stack.append(new_node_id)
        elif line.startswith("ENDBRANCH"):
            if len(node_stack) > 1:
                node_stack.pop()
        elif line.startswith("ENDMDL"):
            break  # Only parse first model if a multi-model PDBQT is passed

    if not raw_records:
        raise ValueError(f"No ATOM/HETATM records found in ligand PDBQT ({lig_name}).")

    # Reorder atoms contiguously by node (raw_nodes are already in topological preorder: parent < child)
    reordered_raw_indices: list[int] = []
    node_atom_ranges: list[tuple[int, int]] = []
    for rn in raw_nodes:
        begin = len(reordered_raw_indices)
        reordered_raw_indices.extend(rn.atom_indices)
        end = len(reordered_raw_indices)
        node_atom_ranges.append((begin, end))

    raw_to_new = {raw_i: new_i for new_i, raw_i in enumerate(reordered_raw_indices)}
    serial_to_new = {ser: raw_to_new[ri] for ser, ri in serial_to_raw_idx.items()}

    n_atoms = len(reordered_raw_indices)
    coords = np.array([raw_records[ri].coord for ri in reordered_raw_indices], dtype=np.float64)
    ad_types = np.array([raw_records[ri].ad_type for ri in reordered_raw_indices], dtype=np.int32)
    non_ad_metals = np.array(
        [raw_records[ri].is_non_ad_metal for ri in reordered_raw_indices], dtype=bool
    )
    charges = np.array([raw_records[ri].charge for ri in reordered_raw_indices], dtype=np.float32)
    ad_labels = [raw_records[ri].ad_label for ri in reordered_raw_indices]
    atom_line_indices = [raw_line_indices[ri] for ri in reordered_raw_indices]

    # Explicit branch bonds ensure covalent connectivity across every BRANCH i j
    extra_bonds: list[tuple[int, int]] = []
    for p_ser, c_ser in branch_serial_pairs:
        if p_ser in serial_to_new and c_ser in serial_to_new:
            extra_bonds.append((serial_to_new[p_ser], serial_to_new[c_ser]))

    adj = detect_covalent_bonds(coords, ad_types, non_ad_metals, extra_bonds=extra_bonds)
    xs_types = assign_xs_types(ad_types, non_ad_metals, adj)
    smina_types = assign_smina_types(ad_types, non_ad_metals, adj, ad_labels=ad_labels)
    heavy_mask = xs_types >= 0

    # Root origin: geometric center of root heavy atoms (or all heavy atoms if root is empty)
    r_begin, r_end = node_atom_ranges[0]
    root_heavy = [i for i in range(r_begin, r_end) if heavy_mask[i]]
    if root_heavy:
        root_origin = np.mean(coords[root_heavy], axis=0)
    else:
        all_heavy = np.where(heavy_mask)[0]
        root_origin = np.mean(coords[all_heavy], axis=0) if len(all_heavy) > 0 else np.mean(coords, axis=0)

    # Build FlatTorsionNode list with parent-local origins and unit axes
    # Note: In the initial PDBQT configuration (all torsions = 0, root quat = identity),
    # every node's local frame is aligned with world axes, so parent-local offset is simply
    # (world_origin[n] - world_origin[parent]) and axis_dir_local = axis_dir_world!
    node_world_origins = np.zeros((len(raw_nodes), 3), dtype=np.float64)
    node_world_origins[0] = root_origin

    flat_nodes: list[FlatTorsionNode] = []
    atom_node_idx = np.zeros(n_atoms, dtype=np.int32)
    torsion_counter = 0

    for n_id, rn in enumerate(raw_nodes):
        a_begin, a_end = node_atom_ranges[n_id]
        atom_node_idx[a_begin:a_end] = n_id

        if n_id == 0:
            flat_nodes.append(
                FlatTorsionNode(
                    parent_idx=-1,
                    torsion_idx=-1,
                    axis_origin_local=(0.0, 0.0, 0.0),
                    axis_dir_local=(0.0, 0.0, 1.0),
                    world_origin_init=(float(root_origin[0]), float(root_origin[1]), float(root_origin[2])),
                    atom_begin=a_begin,
                    atom_end=a_end,
                    parent_serial=-1,
                    child_serial=-1,
                )
            )
        else:
            p_idx = serial_to_new[rn.parent_serial]
            c_idx = serial_to_new[rn.child_serial]
            p_pos = coords[p_idx]
            c_pos = coords[c_idx]
            vec = c_pos - p_pos
            norm = float(np.linalg.norm(vec))
            axis = vec / norm if norm > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

            node_world_origins[n_id] = c_pos
            rel_origin = c_pos - node_world_origins[rn.parent_id]

            flat_nodes.append(
                FlatTorsionNode(
                    parent_idx=rn.parent_id,
                    torsion_idx=torsion_counter,
                    axis_origin_local=(float(rel_origin[0]), float(rel_origin[1]), float(rel_origin[2])),
                    axis_dir_local=(float(axis[0]), float(axis[1]), float(axis[2])),
                    world_origin_init=(float(c_pos[0]), float(c_pos[1]), float(c_pos[2])),
                    atom_begin=a_begin,
                    atom_end=a_end,
                    parent_serial=rn.parent_serial,
                    child_serial=rn.child_serial,
                )
            )
            torsion_counter += 1

    # Relative atom coordinates in each atom's owning node local frame
    rel_coords = np.zeros((n_atoms, 3), dtype=np.float32)
    for n_id, fn in enumerate(flat_nodes):
        if fn.atom_end > fn.atom_begin:
            rel_coords[fn.atom_begin : fn.atom_end] = (
                coords[fn.atom_begin : fn.atom_end] - node_world_origins[n_id]
            ).astype(np.float32)

    # Exact AutoDock Vina conf_independent rotatable-bond count (ignores PDBQT TORSDOF):
    # Each BRANCH splits the molecule into two subtrees (child side vs. parent side).
    # If BOTH sides contain >= 2 heavy atoms, rotating that bond moves heavy atoms (+1.0);
    # otherwise (terminal -OH/-SH/-NH2 or 1-heavy-atom ROOT), only H atoms spin (+0.5).
    num_torsions = torsion_counter
    node_children: list[list[int]] = [[] for _ in range(len(flat_nodes))]
    for n_idx in range(1, len(flat_nodes)):
        node_children[flat_nodes[n_idx].parent_idx].append(n_idx)

    subtree_heavy = [0] * len(flat_nodes)
    for n_idx in range(len(flat_nodes) - 1, -1, -1):
        fn = flat_nodes[n_idx]
        cnt = sum(1 for a in range(fn.atom_begin, fn.atom_end) if heavy_mask[a])
        for child_idx in node_children[n_idx]:
            cnt += subtree_heavy[child_idx]
        subtree_heavy[n_idx] = cnt

    total_heavy_atoms = subtree_heavy[0]
    num_movable_torsions = 0.0
    num_heavy_torsions = 0
    for n_idx in range(1, len(flat_nodes)):
        heavy_child = subtree_heavy[n_idx]
        heavy_parent = total_heavy_atoms - heavy_child
        if heavy_child >= 2 and heavy_parent >= 2:
            num_movable_torsions += 1.0
            num_heavy_torsions += 1
        else:
            num_movable_torsions += 0.5

    # Build intramolecular interacting heavy-atom pairs:
    # Include (i, j) with i < j iff:
    #   1) both i and j are heavy atoms (xs_type >= 0)
    #   2) they are in different rigid torsion nodes (atom_node_idx[i] != atom_node_idx[j])
    #   3) they are NOT within 1-2, 1-3, or 1-4 covalent bond distance
    #   4) their distance can actually vary under torsion rotations (i.e., neither is
    #      co-linear with the unique bond axis separating them — in Vina, atoms directly
    #      on the branch bond axis are already within 1-2/1-3/1-4 if adjacent, and for
    #      exact Vina parity we check whether any torsion node on the tree path between
    #      node(i) and node(j) produces non-zero displacement of one atom relative to the other)
    excluded_14 = _graph_distances_up_to(adj, max_depth=3)

    # Precompute ancestor sets for each node
    ancestors: list[list[int]] = []
    for n_id in range(len(flat_nodes)):
        chain: list[int] = []
        cur = n_id
        while cur != -1:
            chain.append(cur)
            cur = flat_nodes[cur].parent_idx
        ancestors.append(chain)

    def _atoms_can_move_relative(ai: int, aj: int) -> bool:
        ni = int(atom_node_idx[ai])
        nj = int(atom_node_idx[aj])
        if ni == nj:
            return False
        # Find nodes strictly on the path between ni and nj (excluding their LCA)
        set_i = set(ancestors[ni])
        set_j = set(ancestors[nj])
        path_nodes = (set_i ^ set_j)
        # If there are >= 2 torsion nodes on the path, relative distance definitely varies
        # For a single node k on the path, check that neither atom lies strictly on axis k
        for k in path_nodes:
            if k == 0:
                continue
            fn = flat_nodes[k]
            orig = node_world_origins[k]
            axis = np.array(fn.axis_dir_local, dtype=np.float64)
            # Check if the atom in k's subtree is off axis k, and the other atom is also off axis k
            target_in_k = ai if k in set_i else aj
            other_atom = aj if k in set_i else ai
            d1 = np.linalg.norm(np.cross(coords[target_in_k] - orig, axis))
            d2 = np.linalg.norm(np.cross(coords[other_atom] - orig, axis))
            if d1 > 1e-4 and d2 > 1e-4:
                return True
        return False

    intra_atom_list: list[tuple[int, int]] = []
    intra_list: list[tuple[int, int, int]] = []
    active_indices = [i for i in range(n_atoms) if xs_types[i] >= 0 or smina_types[i] >= 0]
    for idx_a in range(len(active_indices)):
        ai = active_indices[idx_a]
        ti = int(xs_types[ai])
        ex_i = excluded_14[ai]
        for idx_b in range(idx_a + 1, len(active_indices)):
            aj = active_indices[idx_b]
            if aj in ex_i:
                continue
            if not _atoms_can_move_relative(ai, aj):
                continue
            intra_atom_list.append((ai, aj))
            tj = int(xs_types[aj])
            if ti >= 0 and tj >= 0:
                pair_idx = triangular_pair_index(ti, tj, XS_TYPE_SIZE)
                intra_list.append((ai, aj, pair_idx))

    intra_atom_pairs = (
        np.array(intra_atom_list, dtype=np.int32)
        if intra_atom_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    intra_pairs = (
        np.array(intra_list, dtype=np.int32)
        if intra_list
        else np.zeros((0, 3), dtype=np.int32)
    )

    return LigandModel(
        name=lig_name,
        source_lines=lines,
        atom_line_indices=atom_line_indices,
        orig_coords=coords,
        rel_coords=rel_coords,
        atom_node_idx=atom_node_idx,
        xs_types=xs_types,
        heavy_mask=heavy_mask,
        nodes=flat_nodes,
        intra_pairs=intra_pairs,
        num_torsions=num_torsions,
        num_movable_torsions=num_movable_torsions,
        root_origin_init=root_origin.astype(np.float32),
        charges=charges,
        smina_types=smina_types,
        intra_atom_pairs=intra_atom_pairs,
        num_heavy_torsions=num_heavy_torsions,
        num_heavy_atoms=int(total_heavy_atoms),
    )


def format_pose_pdbqt(
    ligand: LigandModel,
    world_coords: np.ndarray,
    model_num: int,
    affinity: float,
    rmsd_lb: float = 0.0,
    rmsd_ub: float = 0.0,
) -> str:
    """
    Render one docked pose as a standard AutoDock Vina ``MODEL ... ENDMDL`` PDBQT block.

    :param ligand: LigandModel
        Parsed ligand template providing original PDBQT records and atom line mapping.
    :param world_coords: np.ndarray
        Docked 3D atom coordinates of shape ``(N_atoms, 3)`` in Angstroms.
    :param model_num: int
        1-based ``MODEL`` record index.
    :param affinity: float
        Predicted binding affinity in kcal/mol written to ``REMARK VINA RESULT``.
    :param rmsd_lb: float
        Symmetry-aware lower-bound RMSD relative to mode 1 in Angstroms (default: 0.0).
    :param rmsd_ub: float
        Atom-by-atom upper-bound RMSD relative to mode 1 in Angstroms (default: 0.0).
    :return: str
        Formatted multi-line PDBQT ``MODEL ... ENDMDL`` block ending with a newline.
    """
    out_lines = list(ligand.source_lines)
    # Strip any incoming MODEL / ENDMDL / old VINA RESULT remarks
    coord_by_line: dict[int, tuple[float, float, float]] = {}
    for atom_idx, line_idx in enumerate(ligand.atom_line_indices):
        c = world_coords[atom_idx]
        coord_by_line[line_idx] = (float(c[0]), float(c[1]), float(c[2]))

    body: list[str] = [
        f"MODEL {model_num}",
        f"REMARK VINA RESULT: {affinity:9.3f} {rmsd_lb:10.3f} {rmsd_ub:10.3f}",
    ]
    for idx, line in enumerate(out_lines):
        if line.startswith(("MODEL", "ENDMDL", "REMARK VINA RESULT:")):
            continue
        if idx in coord_by_line:
            x, y, z = coord_by_line[idx]
            prefix = line[:30]
            suffix = line[54:] if len(line) > 54 else ""
            body.append(f"{prefix}{x:8.3f}{y:8.3f}{z:8.3f}{suffix}")
        else:
            body.append(line)
    body.append("ENDMDL")
    return "\n".join(body) + "\n"
