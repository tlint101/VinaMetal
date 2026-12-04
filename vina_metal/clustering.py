"""Pose deduplication, Vina intra-energy re-referencing, and RMSD lower/upper bounds.

Matches AutoDock Vina's ``output_container``, ``rmsd_upper_bound``, and
``rmsd_lower_bound`` semantics (Apache License 2.0).
"""

from __future__ import annotations
import numpy as np
from collections.abc import Callable
from dataclasses import dataclass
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


def rmsd_upper_bound(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Atom-by-atom RMSD (matching AutoDock Vina's ``rmsd_upper_bound``)."""
    diff = coords_a - coords_b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _rmsd_lb_asymmetric(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    types: np.ndarray,
) -> float:
    """For each atom in ``a``, distance to nearest atom of same type in ``b``."""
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
    """Symmetric element/type-matched lower-bound RMSD (matching AutoDock Vina)."""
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
    """Deduplicate, re-reference intra energy, rank, and compute RMSD bounds.

    Matches AutoDock Vina 1.2 & SMINA post-search pose selection:
    1. Sort candidates by total raw energy ``e_inter + e_intra``.
    2. Greedily keep poses separated by at least ``min_rmsd`` (heavy-atom RMSD lower bound).
    3. Re-reference intramolecular energy relative to the top pose's ``e_intra``:
       ``raw_score = e_inter + e_intra - best_intra``, then evaluate ``conf_indep_fn(raw_score)``
       (or legacy ``conf_independent(raw_score, num_movable_torsions, rot_weight)`` when ``None``).
    4. Filter to ``affinity <= best_affinity + energy_range`` and top ``num_modes``.
    5. Compute ``rmsd_lb`` and ``rmsd_ub`` relative to mode 1.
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
