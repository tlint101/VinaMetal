"""Pose deduplication, Vina intra-energy re-referencing, and RMSD lower/upper bounds.

Matches AutoDock Vina's ``output_container``, ``rmsd_upper_bound``, and
``rmsd_lower_bound`` semantics (Apache License 2.0).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from vina_metal.scoring import conf_independent


@dataclass
class DockedPose:
    """Single ranked docking pose for a ligand."""

    coords: np.ndarray  # (N_atoms, 3) float32/float64
    pose_vec: np.ndarray  # (7 + N_torsions,) float32 [pos(3), quat(4), tor(...)]
    e_inter: float
    e_intra: float
    affinity: float
    rmsd_lb: float = 0.0
    rmsd_ub: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)


def rmsd_upper_bound(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """
    Compute atom-by-atom RMSD matching AutoDock Vina's ``rmsd_upper_bound``.

    :param coords_a: np.ndarray
        First coordinate set of shape ``(N, 3)`` in Angstroms.
    :param coords_b: np.ndarray
        Second coordinate set of shape ``(N, 3)`` in Angstroms.
    :return: float
        Root-mean-square deviation in Angstroms.
    """
    diff = coords_a - coords_b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _rmsd_lb_asymmetric(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    types: np.ndarray,
) -> float:
    """
    Compute one-way type-matched nearest-neighbor RMSD from ``coords_a`` to ``coords_b``.

    For each atom in ``coords_a``, finds the minimum squared distance to any atom of the
    same type in ``coords_b``.

    :param coords_a: np.ndarray
        Query heavy-atom coordinates of shape ``(N, 3)`` in Angstroms.
    :param coords_b: np.ndarray
        Reference heavy-atom coordinates of shape ``(N, 3)`` in Angstroms.
    :param types: np.ndarray
        Integer atom type labels of shape ``(N,)`` used for symmetry matching.
    :return: float
        Asymmetric lower-bound RMSD in Angstroms (0.0 for empty coordinate arrays).
    """
    n = len(coords_a)
    if n == 0:
        return 0.0
    diff = coords_a[:, None, :] - coords_b[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    same_type = types[:, None] == types[None, :]
    dist2_masked = np.where(same_type, dist2, np.inf)
    min_d2 = np.min(dist2_masked, axis=1)
    return float(np.sqrt(np.mean(min_d2)))


def rmsd_lower_bound(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    types: np.ndarray,
) -> float:
    """
    Compute symmetric element/type-matched lower-bound RMSD matching AutoDock Vina.

    :param coords_a: np.ndarray
        First heavy-atom coordinate set of shape ``(N, 3)`` in Angstroms.
    :param coords_b: np.ndarray
        Second heavy-atom coordinate set of shape ``(N, 3)`` in Angstroms.
    :param types: np.ndarray
        Integer atom type labels of shape ``(N,)`` used for symmetry matching.
    :return: float
        Symmetric lower-bound RMSD in Angstroms.
    """
    return max(
        _rmsd_lb_asymmetric(coords_a, coords_b, types),
        _rmsd_lb_asymmetric(coords_b, coords_a, types),
    )


def cluster_and_rank_poses(
    candidates: list[DockedPose],
    heavy_mask: np.ndarray,
    xs_types: np.ndarray,
    num_movable_torsions: float,
    rot_weight: float = 0.05846,
    num_modes: int = 9,
    energy_range: float = 3.0,
    min_rmsd: float = 1.0,
    conf_indep_fn: Callable[[float], float] | None = None,
) -> list[DockedPose]:
    """
    Deduplicate, re-reference intra energy, rank, and compute RMSD bounds for docked poses.

    Matches AutoDock Vina 1.2 & SMINA post-search pose selection (Trott & Olson, JCC 2010;
    Koes et al., JCIM 2013):
    1. Sort candidates by total raw energy ``e_inter + e_intra``.
    2. Greedily keep poses separated by at least ``min_rmsd`` (heavy-atom RMSD lower bound).
    3. Re-reference intramolecular energy relative to the top pose's ``e_intra``:
       ``raw_score = e_inter + e_intra - best_intra``, then evaluate ``conf_indep_fn(raw_score)``
       (or legacy ``conf_independent(raw_score, num_movable_torsions, rot_weight)`` when ``None``).
    4. Filter to ``affinity <= best_affinity + energy_range`` and top ``num_modes``.
    5. Compute ``rmsd_lb`` and ``rmsd_ub`` relative to mode 1.

    :param candidates: list[DockedPose]
        Raw candidate poses produced by Monte Carlo / local minimization chains.
    :param heavy_mask: np.ndarray
        Boolean mask of shape ``(N_atoms,)`` selecting heavy atoms for RMSD calculations.
    :param xs_types: np.ndarray
        Atom type indices of shape ``(N_atoms,)`` in the active scoring taxonomy.
    :param num_movable_torsions: float
        Effective movable torsion count used by the fallback Vina entropy divisor.
    :param rot_weight: float
        Fallback Vina rotatable-bond weight when ``conf_indep_fn`` is ``None`` (default: 0.05846).
    :param num_modes: int
        Maximum number of distinct binding modes to retain (default: 9).
    :param energy_range: float
        Maximum affinity gap above the best mode in kcal/mol (default: 3.0).
    :param min_rmsd: float
        Minimum heavy-atom RMSD lower bound separating retained modes in Angstroms (default: 1.0).
    :param conf_indep_fn: Callable[[float], float] or None
        Optional conformation-independent affinity evaluator mapping re-referenced raw energy
        to final binding affinity (kcal/mol). Uses ``conf_independent()`` if ``None``.
    :return: list[DockedPose]
        Deduplicated, ranked binding modes with populated ``affinity``, ``rmsd_lb``, and ``rmsd_ub``.
    """
    if not candidates:
        return []

    heavy_types = xs_types[heavy_mask]

    # Filter out any non-finite candidates
    valid = [
        c
        for c in candidates
        if np.isfinite(c.e_inter) and np.isfinite(c.e_intra) and np.isfinite(c.coords).all()
    ]
    if not valid:
        return []

    # Sort by total raw energy (inter + intra) ascending
    valid.sort(key=lambda p: p.e_inter + p.e_intra)

    best_intra = valid[0].e_intra
    selected: list[DockedPose] = []
    selected_heavy: list[np.ndarray] = []

    for cand in valid:
        h_coords = cand.coords[heavy_mask].astype(np.float64, copy=False)

        # Check RMSD against already selected lower-energy poses
        too_close = False
        for prev_h in selected_heavy:
            if rmsd_lower_bound(h_coords, prev_h, heavy_types) < min_rmsd:
                too_close = True
                break
        if too_close:
            continue

        raw_score = cand.e_inter + cand.e_intra - best_intra
        aff = (
            float(conf_indep_fn(raw_score))
            if conf_indep_fn is not None
            else conf_independent(raw_score, num_movable_torsions, rot_weight)
        )
        if selected and (aff - selected[0].affinity) > energy_range:
            break

        if not selected:
            lb, ub = 0.0, 0.0
        else:
            lb = rmsd_lower_bound(h_coords, selected_heavy[0], heavy_types)
            ub = rmsd_upper_bound(h_coords, selected_heavy[0])

        selected.append(
            DockedPose(
                coords=cand.coords,
                pose_vec=cand.pose_vec,
                e_inter=cand.e_inter,
                e_intra=cand.e_intra,
                affinity=aff,
                rmsd_lb=lb,
                rmsd_ub=ub,
            )
        )
        selected_heavy.append(h_coords)

        if len(selected) >= num_modes:
            break

    return selected
