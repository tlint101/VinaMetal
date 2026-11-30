"""Exact AutoDock Vina and Vinardo scoring functions and pairwise lookup tables.

Derived from AutoDock Vina (src/lib/potentials.h, src/lib/scoring_function.h,
src/lib/precalculate.h, Apache License 2.0).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vina_metal.atom_types import (
    XS_TYPE_SIZE,
    XS_VDW_RADII,
    XS_VINARDO_VDW_RADII,
    triangular_pair_index,
    xs_h_bond_possible,
    xs_is_hydrophobic,
)

# Exact default AutoDock Vina weights (src/lib/vina.cpp)
VINA_WEIGHTS = {
    "gauss1": -0.035579,
    "gauss2": -0.005156,
    "repulsion": 0.840245,
    "hydrophobic": -0.035069,
    "hydrogen": -0.587439,
    "rot": 0.05846,
}

# Exact default Vinardo weights (src/lib/vina.cpp)
VINARDO_WEIGHTS = {
    "gauss1": -0.045,
    "repulsion": 0.800,
    "hydrophobic": -0.035,
    "hydrogen": -0.600,
    "rot": 0.05846,
}


@dataclass(frozen=True)
class PrecalcTable:
    """Precalculated pairwise (energy, dor) lookup table matching AutoDock Vina."""

    sf_name: str
    num_types: int
    num_bins: int
    factor: float
    cutoff: float
    cutoff_sq: float
    rot_weight: float
    # Shape: (num_pairs, num_bins, 2) float32 -> [..., 0] = energy, [..., 1] = dor = (dE/dr)/r
    smooth_table: np.ndarray
    # Shape: (num_pairs, num_bins) float32 -> fast midpoint table matching Vina cache::populate
    fast_table: np.ndarray

    def gpu_smooth_flat(self) -> np.ndarray:
        """Return contiguous float32 array of shape (num_pairs * num_bins * 2,) for Metal."""
        return np.ascontiguousarray(self.smooth_table.reshape(-1), dtype=np.float32)

    def gpu_fast_flat(self) -> np.ndarray:
        """Return contiguous float32 array of shape (num_pairs * num_bins,) for Metal."""
        return np.ascontiguousarray(self.fast_table.reshape(-1), dtype=np.float32)


def _slope_step(x_bad: float, x_good: float, x: np.ndarray) -> np.ndarray:
    """Vectorized match to AutoDock Vina's ``slope_step(x_bad, x_good, x)``."""
    if x_bad < x_good:
        return np.clip((x - x_bad) / (x_good - x_bad), 0.0, 1.0)
    return np.clip((x_bad - x) / (x_bad - x_good), 0.0, 1.0)


def eval_pair_energy_exact(
    t1: int,
    t2: int,
    r: np.ndarray,
    sf_name: str = "vina",
    cutoff: float = 8.0,
) -> np.ndarray:
    """Evaluate exact Vina or Vinardo pairwise energy at distances ``r`` (float64)."""
    sf = sf_name.lower()
    if sf == "vina":
        r_opt = float(XS_VDW_RADII[t1] + XS_VDW_RADII[t2])
        d = r - r_opt
        e = VINA_WEIGHTS["gauss1"] * np.exp(-((d / 0.5) ** 2))
        e = e + VINA_WEIGHTS["gauss2"] * np.exp(-(((d - 3.0) / 2.0) ** 2))
        e = e + VINA_WEIGHTS["repulsion"] * np.where(d < 0.0, d * d, 0.0)
        if xs_is_hydrophobic(t1) and xs_is_hydrophobic(t2):
            e = e + VINA_WEIGHTS["hydrophobic"] * _slope_step(1.5, 0.5, d)
        if xs_h_bond_possible(t1, t2):
            e = e + VINA_WEIGHTS["hydrogen"] * _slope_step(0.0, -0.7, d)
    elif sf == "vinardo":
        r_opt = float(XS_VINARDO_VDW_RADII[t1] + XS_VINARDO_VDW_RADII[t2])
        d = r - r_opt
        e = VINARDO_WEIGHTS["gauss1"] * np.exp(-((d / 0.8) ** 2))
        e = e + VINARDO_WEIGHTS["repulsion"] * np.where(d < 0.0, d * d, 0.0)
        if xs_is_hydrophobic(t1) and xs_is_hydrophobic(t2):
            e = e + VINARDO_WEIGHTS["hydrophobic"] * _slope_step(2.5, 0.0, d)
        if xs_h_bond_possible(t1, t2):
            e = e + VINARDO_WEIGHTS["hydrogen"] * _slope_step(0.0, -0.6, d)
    else:
        raise ValueError(f"Unsupported scoring function {sf_name!r}; expected 'vina' or 'vinardo'.")

    return np.where(r >= cutoff, 0.0, e)


def build_precalc_table(
    sf_name: str = "vina",
    factor: float = 32.0,
    cutoff: float = 8.0,
    cap: float = 1e6,
) -> PrecalcTable:
    """Precompute exact AutoDock Vina ``precalculate`` smooth + fast tables for all XS pairs."""
    sf = sf_name.lower()
    if sf == "vina":
        rot_weight = VINA_WEIGHTS["rot"]
    elif sf == "vinardo":
        rot_weight = VINARDO_WEIGHTS["rot"]
    else:
        raise ValueError(f"Unsupported scoring function: {sf_name!r}")

    cutoff_sq = cutoff * cutoff
    num_bins = int(factor * cutoff_sq) + 3
    num_types = XS_TYPE_SIZE
    num_pairs = (num_types * (num_types + 1)) // 2

    rs = np.sqrt(np.arange(num_bins, dtype=np.float64) / factor)

    smooth = np.zeros((num_pairs, num_bins, 2), dtype=np.float32)
    fast = np.zeros((num_pairs, num_bins), dtype=np.float32)

    for t1 in range(num_types):
        for t2 in range(t1, num_types):
            pidx = triangular_pair_index(t1, t2, num_types)
            e = np.minimum(cap, eval_pair_energy_exact(t1, t2, rs, sf_name=sf, cutoff=cutoff))

            # Exact AutoDock Vina precalculate_element::init_from_smooth_fst
            dor = np.zeros(num_bins, dtype=np.float64)
            delta = rs[2:] - rs[:-2]
            dor[1:-1] = (e[2:] - e[:-2]) / (delta * rs[1:-1])

            f = np.zeros(num_bins, dtype=np.float64)
            f[:-1] = 0.5 * (e[:-1] + e[1:])
            f[-1] = 0.5 * e[-1]

            smooth[pidx, :, 0] = e.astype(np.float32)
            smooth[pidx, :, 1] = dor.astype(np.float32)
            fast[pidx, :] = f.astype(np.float32)

    return PrecalcTable(
        sf_name=sf,
        num_types=num_types,
        num_bins=num_bins,
        factor=factor,
        cutoff=cutoff,
        cutoff_sq=cutoff_sq,
        rot_weight=rot_weight,
        smooth_table=smooth,
        fast_table=fast,
    )


def conf_independent(energy: float, num_movable_torsions: float, rot_weight: float = 0.05846) -> float:
    """Apply Vina's conformational entropy rotatable-bond divisor."""
    return float(energy) / (1.0 + rot_weight * float(num_movable_torsions))


def eval_precalc_deriv_cpu(table: PrecalcTable, pair_idx: int, r2: float) -> tuple[float, float]:
    """CPU reference matching ``precalculate_element::eval_deriv``."""
    if r2 >= table.cutoff_sq:
        return 0.0, 0.0
    u = table.factor * r2
    i1 = int(u)
    rem = u - i1
    p1 = table.smooth_table[pair_idx, i1]
    p2 = table.smooth_table[pair_idx, i1 + 1]
    e = float(p1[0] + rem * (p2[0] - p1[0]))
    dor = float(p1[1] + rem * (p2[1] - p1[1]))
    return e, dor


def eval_precalc_fast_cpu(table: PrecalcTable, pair_idx: int, r2: float) -> float:
    """CPU reference matching ``precalculate_element::eval_fast``."""
    if r2 >= table.cutoff_sq:
        return 0.0
    i = int(table.factor * r2)
    return float(table.fast_table[pair_idx, i])


def compute_single_point_cpu(
    receptor_coords: np.ndarray,
    receptor_xs: np.ndarray,
    ligand_coords: np.ndarray,
    ligand_xs: np.ndarray,
    intra_pairs: np.ndarray,
    table: PrecalcTable,
    num_movable_torsions: float,
) -> tuple[float, float, float]:
    """Direct pairwise CPU reference scorer: returns ``(affinity, inter_raw, intra_raw)``."""
    from scipy.spatial import cKDTree

    heavy_lig = np.where(ligand_xs >= 0)[0]
    rec_tree = cKDTree(receptor_coords)
    lig_tree = cKDTree(ligand_coords[heavy_lig])
    pairs = lig_tree.query_ball_tree(rec_tree, r=table.cutoff)

    e_inter = 0.0
    for local_i, rec_list in enumerate(pairs):
        ai = int(heavy_lig[local_i])
        ti = int(ligand_xs[ai])
        p_lig = ligand_coords[ai]
        for rj in rec_list:
            diff = p_lig - receptor_coords[rj]
            r2 = float(np.dot(diff, diff))
            if r2 < table.cutoff_sq:
                pidx = triangular_pair_index(ti, int(receptor_xs[rj]), table.num_types)
                e, _ = eval_precalc_deriv_cpu(table, pidx, r2)
                e_inter += e

    e_intra = 0.0
    for ai, aj, pidx in intra_pairs:
        diff = ligand_coords[int(ai)] - ligand_coords[int(aj)]
        r2 = float(np.dot(diff, diff))
        if r2 < table.cutoff_sq:
            e, _ = eval_precalc_deriv_cpu(table, int(pidx), r2)
            e_intra += e

    affinity = conf_independent(e_inter, num_movable_torsions, table.rot_weight)
    return affinity, e_inter, e_intra
