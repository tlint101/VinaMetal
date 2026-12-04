"""AutoDock Vina, Vinardo, and clean-room SMINA scoring functions and lookup tables.

Clean-room Apache-2.0 implementation of published empirical scoring equations:
- AutoDock Vina empirical scoring function (Trott & Olson, J. Comput. Chem. 31:455-461, 2010).
- Vinardo scoring function (Quiroga & Villarreal, PLOS ONE 11(5):e0155183, 2016;
  retains AutoDock Vina 1.2.7 parameterization for backward compatibility).
- AutoDock 4 empirical free-energy parameters (Huey et al., J. Comput. Chem. 28:1145-1152, 2007).
- SMINA built-in empirical presets ``ad4_scoring``, ``dkoes_scoring``, ``dkoes_fast``,
  and ``dkoes_scoring_old`` (Koes, Baumgartner & Camacho, J. Chem. Inf. Model. 53:1893-1904, 2013).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from vina_metal.atom_types import (
    SMINA_AD_VOLUME,
    SMINA_TAXONOMY,
    XS19_TAXONOMY,
    XS19_VINARDO_TAXONOMY,
    AtomTaxonomy,
    triangular_pair_index,
)

# Exact default AutoDock Vina weights (Trott & Olson, JCC 2010)
VINA_WEIGHTS: dict[str, float] = {
    "gauss1": -0.035579,
    "gauss2": -0.005156,
    "repulsion": 0.840245,
    "hydrophobic": -0.035069,
    "hydrogen": -0.587439,
    "rot": 0.05846,
}

# Exact default AutoDock Vina 1.2.7 Vinardo weights (Quiroga & Villarreal, PLOS ONE 2016)
VINARDO_WEIGHTS: dict[str, float] = {
    "gauss1": -0.045,
    "repulsion": 0.800,
    "hydrophobic": -0.035,
    "hydrogen": -0.600,
    "rot": 0.05846,
}

# Exact verified SMINA built-in preset weights (Koes et al., JCIM 2013; post-Ticket-#4 ad4 hbond)
AD4_SCORING_WEIGHTS: dict[str, float] = {
    "vdw": 0.1560,
    "hbond_lj": 0.0974,
    "solvation": 0.1159,
    "solvation_sigma": 3.5,
    "solvation_q": 0.01097,
    "electrostatic": 0.1465,
    "tors_add": 0.2744,
}

DKOES_SCORING_WEIGHTS: dict[str, float] = {
    "vdw": 0.009900,
    "hydrogen": -0.153055,
    "solvation": 0.048934,
    "solvation_sigma": 3.6,
    "solvation_q": 0.01097,
    "tors_sqr": 0.317267,
    "constant": -2.469020,
}

DKOES_FAST_WEIGHTS: dict[str, float] = {
    "vdw": 0.008962,
    "hydrogen": 0.387739,
    "tors_sqr": 0.285035,
    "constant": -2.467357,
}

DKOES_SCORING_OLD_WEIGHTS: dict[str, float] = {
    "vdw": 0.010607,
    "hydrogen": 0.197201,
    "tors_sqr": 0.285035,
    "constant": -2.585651,
}

SUPPORTED_SCORING_FUNCTIONS: tuple[str, ...] = (
    "default",
    "vina",
    "vinardo",
    "ad4_scoring",
    "dkoes_scoring",
    "dkoes_fast",
    "dkoes_scoring_old",
)


def resolve_sf_name(sf_name: str) -> str:
    """
    Validate and canonicalize a scoring function preset name.

    Maps the SMINA alias ``"default"`` to ``"vina"`` and normalizes casing/whitespace.

    :param sf_name: str
        Scoring function name (case-insensitive): ``"default"``, ``"vina"``, ``"vinardo"``,
        ``"ad4_scoring"``, ``"dkoes_scoring"``, ``"dkoes_fast"``, or ``"dkoes_scoring_old"``.
    :return: str
        Canonical lowercase scoring function preset name.
    """
    sf = sf_name.strip().lower()
    if sf not in SUPPORTED_SCORING_FUNCTIONS:
        raise ValueError(
            f"Unsupported scoring function {sf_name!r}; expected one of {SUPPORTED_SCORING_FUNCTIONS}."
        )
    return "vina" if sf == "default" else sf


@dataclass(frozen=True)
class ChargeSpec:
    """Charge-dependent pairwise scoring specification for SMINA presets.

    Encapsulates the continuous partial-charge parts of ``ad4_solvation(s/q > 0)``
    and ``electrostatic(i, ^, c)`` (scale = 1.0, cap applied to ``1/r^i`` before ``q1*q2``).
    """

    has_solv_q: bool = False
    solv_weight_q: float = 0.0  # w_solv * (s/q)
    solv_inv_4sigma2: float = 0.0  # 1.0 / (4.0 * sigma^2)  [ad4: 3.5, dkoes: 3.6]
    solv_cutoff_sq: float = 64.0
    has_elec: bool = False
    elec_order: int = 0  # 0=off, 1=q1*q2*min(cap,1/r), 2=q1*q2*min(cap,1/r^2)
    elec_weight: float = 0.0  # w_elec (scale=1.0, NO 332.0; ad4_scoring: 0.1465)
    elec_cap: float = 100.0  # radial cap ^ applied to 1/r^i before q1*q2
    elec_cutoff_sq: float = 64.0
    intra_has_charge: int = 0  # bit 0: solv_q in intra, bit 1: elec in intra

    @property
    def elec_weight_scale(self) -> float:
        """
        Return the electrostatic weight scale (alias for ``elec_weight``).

        SMINA uses unit Coulomb scaling (1.0) without a 332.0 kcal/mol conversion factor
        (Koes et al., JCIM 2013).

        :return: float
            Electrostatic term weight ``w_elec``.
        """
        return self.elec_weight

    @property
    def flags(self) -> int:
        """
        Return the 2-bit Metal shader specialization mask for charge-dependent terms.

        Bit 0 indicates ``has_solv_q`` and bit 1 indicates ``has_elec``.

        :return: int
            Integer bitmask in ``{0, 1, 2, 3}``.
        """
        return (1 if self.has_solv_q else 0) | (2 if self.has_elec else 0)

    @property
    def extra_grid_channels(self) -> int:
        """
        Return the number of extra scalar 3D grid channels appended after active type maps.

        :return: int
            Count of additional grid channels (0, 1, or 2 for ``d_grid`` and/or ``e_grid``).
        """
        return (1 if self.has_solv_q else 0) + (1 if self.has_elec else 0)

    @property
    def max_cutoff(self) -> float:
        """
        Return the maximum radial interaction cutoff among enabled charge-dependent terms.

        :return: float
            Maximum cutoff radius in Angstroms (0.0 if no charge terms are enabled).
        """
        c2 = 0.0
        if self.has_solv_q:
            c2 = max(c2, self.solv_cutoff_sq)
        if self.has_elec:
            c2 = max(c2, self.elec_cutoff_sq)
        return math.sqrt(c2)


@dataclass(frozen=True)
class ConfIndepTerm:
    """Single conformation-independent scoring term."""

    kind: str  # "num_tors_div" | "num_tors_add" | "num_tors_sqr" | "constant_term"
    weight: float


@dataclass(frozen=True)
class ConfIndependentSpec:
    """Sequential fold evaluator for Vina/SMINA conformation-independent terms.

    Matches SMINA's conformation-independent rules (Koes et al., JCIM 2013):
    - ``num_tors_div``: ``smooth_div(x, 1 + 0.1 * (w + 1) * N / 5.0)``
    - ``num_tors_add``: ``x + w * N``
    - ``num_tors_sqr``: ``x + (0.1 * w / 5.0) * N^2 = x + 0.02 * w * N^2``
    - ``constant_term``: ``x + w``
    """

    terms: tuple[ConfIndepTerm, ...]

    def evaluate(self, energy: float, num_movable_torsions: float) -> float:
        """
        Sequentially apply all conformation-independent terms to a raw interaction energy.

        :param energy: float
            Raw pre-entropy interaction energy (kcal/mol).
        :param num_movable_torsions: float
            Effective movable torsion count ``N`` for the ligand.
        :return: float
            Predicted binding affinity (kcal/mol) after applying all terms in order.
        """
        x = float(energy)
        n = float(num_movable_torsions)
        for term in self.terms:
            if term.kind == "num_tors_div":
                denom = 1.0 + 0.02 * (term.weight + 1.0) * n
                if abs(x) < 1e-12:
                    x = 0.0
                elif abs(denom) < 1e-12:
                    x = 1e30 if (x * denom > 0.0) else -1e30
                else:
                    x = x / denom
            elif term.kind == "num_tors_add":
                x = x + term.weight * n
            elif term.kind == "num_tors_sqr":
                x = x + 0.02 * term.weight * (n * n)
            elif term.kind == "constant_term":
                x = x + term.weight
            else:
                raise ValueError(f"Unsupported conf_independent term kind: {term.kind!r}")
        return x


@dataclass(frozen=True)
class PrecalcTable:
    """Precalculated pairwise (energy, dor) lookup table for Vina, Vinardo, and SMINA."""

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
    taxonomy: str = "xs19"
    charge_spec: ChargeSpec | None = None
    atom_volumes: np.ndarray | None = None
    conf_indep: ConfIndependentSpec | None = None

    @property
    def has_charges(self) -> bool:
        """
        Check whether this scoring function enables charge-dependent GPU scoring terms.

        :return: bool
            True if either charge-dependent solvation or electrostatics is active.
        """
        return self.charge_spec is not None and (
            self.charge_spec.has_solv_q or self.charge_spec.has_elec
        )

    @property
    def max_cutoff(self) -> float:
        """
        Return the maximum radial interaction cutoff across lookup table and charge terms.

        :return: float
            Maximum interaction cutoff radius in Angstroms.
        """
        if self.charge_spec is None:
            return self.cutoff
        return max(self.cutoff, self.charge_spec.max_cutoff)

    def gpu_smooth_flat(self) -> np.ndarray:
        """
        Return the flattened ``(energy, dor)`` smooth lookup table for Metal upload.

        :return: np.ndarray
            Contiguous ``float32`` 1D array of shape ``(num_pairs * num_bins * 2,)``.
        """
        return np.ascontiguousarray(self.smooth_table.reshape(-1), dtype=np.float32)

    def gpu_fast_flat(self) -> np.ndarray:
        """
        Return the flattened midpoint fast lookup table for Metal upload.

        :return: np.ndarray
            Contiguous ``float32`` 1D array of shape ``(num_pairs * num_bins,)``.
        """
        return np.ascontiguousarray(self.fast_table.reshape(-1), dtype=np.float32)

    def gpu_atom_volumes(self) -> np.ndarray:
        """
        Return the contiguous atomic solvation volume array for Metal upload.

        :return: np.ndarray
            Contiguous ``float32`` 1D array of atomic volumes (empty array if charge-free).
        """
        if self.atom_volumes is None:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(self.atom_volumes, dtype=np.float32)

    def eval_affinity(self, raw_energy: float, ligand: Any) -> float:
        """
        Apply conformation-independent scoring terms to a raw energy for a ligand or torsion count.

        :param raw_energy: float
            Raw intermolecular (or intra-re-referenced) interaction energy in kcal/mol.
        :param ligand: LigandModel or float
            Ligand object exposing ``num_movable_torsions``, or a numeric movable torsion count.
        :return: float
            Final predicted binding affinity in kcal/mol.
        """
        n_tors = (
            float(ligand.num_movable_torsions)
            if hasattr(ligand, "num_movable_torsions")
            else float(ligand)
        )
        if self.conf_indep is not None:
            return self.conf_indep.evaluate(raw_energy, n_tors)
        return conf_independent(raw_energy, n_tors, self.rot_weight)


# ============================================================================
# Modular CPU pairwise term evaluators (float64)
# ============================================================================


def eval_gauss(d: np.ndarray, offset: float, width: float) -> np.ndarray:
    """
    Evaluate the Vina/SMINA Gaussian steric interaction term ``exp(-((d - offset) / width)^2)``.

    :param d: np.ndarray
        Surface distances ``r - (R_1 + R_2)`` in Angstroms.
    :param offset: float
        Gaussian center offset in Angstroms.
    :param width: float
        Gaussian width parameter in Angstroms.
    :return: np.ndarray
        Unweighted Gaussian term values matching the shape of ``d``.
    """
    return np.exp(-(((d - offset) / width) ** 2))


def eval_repulsion(d: np.ndarray, offset: float = 0.0) -> np.ndarray:
    """
    Evaluate the Vina/SMINA quadratic steric repulsion term ``(d - offset)^2`` for ``d < offset``.

    :param d: np.ndarray
        Surface distances ``r - (R_1 + R_2)`` in Angstroms.
    :param offset: float
        Repulsion onset offset in Angstroms (default: 0.0).
    :return: np.ndarray
        Unweighted repulsion values (zero for ``d >= offset``).
    """
    shifted = d - offset
    return np.where(shifted < 0.0, shifted * shifted, 0.0)


def eval_slope_step(d: np.ndarray, good: float, bad: float) -> np.ndarray:
    """
    Evaluate the vectorized piecewise-linear ramp matching Vina/SMINA ``slope_step(bad, good, d)``.

    Returns 1.0 on the ``good`` side, 0.0 on the ``bad`` side, and interpolates linearly between.

    :param d: np.ndarray
        Surface distances ``r - (R_1 + R_2)`` in Angstroms.
    :param good: float
        Threshold surface distance at which the ramp reaches 1.0.
    :param bad: float
        Threshold surface distance at which the ramp reaches 0.0.
    :return: np.ndarray
        Ramp values clipped to ``[0.0, 1.0]``.
    """
    if bad < good:
        return np.clip((d - bad) / (good - bad), 0.0, 1.0)
    return np.clip((bad - d) / (bad - good), 0.0, 1.0)


def _slope_step(x_bad: float, x_good: float, x: np.ndarray) -> np.ndarray:
    """
    Evaluate ``eval_slope_step`` using legacy Vina ``(x_bad, x_good, x)`` argument order.

    :param x_bad: float
        Threshold at which the ramp reaches 0.0.
    :param x_good: float
        Threshold at which the ramp reaches 1.0.
    :param x: np.ndarray
        Input distances or coordinates.
    :return: np.ndarray
        Ramp values clipped to ``[0.0, 1.0]``.
    """
    return eval_slope_step(x, good=x_good, bad=x_bad)


def _find_vdw_coefficients(d0: float, depth: float, n: int, m: int) -> tuple[float, float]:
    """
    Compute generalized ``n``-``m`` Lennard-Jones coefficients with minimum ``-depth`` at ``d0``.

    :param d0: float
        Equilibrium distance in Angstroms.
    :param depth: float
        Positive potential well depth at ``r = d0``.
    :param n: int
        Attractive inverse-power exponent.
    :param m: int
        Repulsive inverse-power exponent (must differ from ``n``).
    :return: tuple[float, float]
        Pair ``(c_n, c_m)`` satisfying ``c_n / r^n + c_m / r^m`` with minimum ``-depth`` at ``d0``.
    """
    if n == m:
        raise ValueError(f"VDW exponents must differ (got n={n}, m={m}).")
    c_n = (d0**n) * depth * float(m) / float(n - m)
    c_m = (d0**m) * depth * float(n) / float(m - n)
    return c_n, c_m


def eval_vdw(
    t1: int,
    t2: int,
    r: np.ndarray,
    i: int = 6,
    j: int = 12,
    smoothing: float = 0.0,
    cap: float = 100.0,
    cutoff: float = 8.0,
    taxonomy: AtomTaxonomy = SMINA_TAXONOMY,
) -> np.ndarray:
    """
    Evaluate the SMINA generalized capped ``i``-``j`` Lennard-Jones potential.

    Uses ``xs_radius`` (``d0 = r_xs[t1] + r_xs[t2]``), fixed well depth ``1.0``,
    and full-``smoothing`` flat-bottom shift (Koes et al., JCIM 2013).

    :param t1: int
        Atom type index of the first atom in ``taxonomy``.
    :param t2: int
        Atom type index of the second atom in ``taxonomy``.
    :param r: np.ndarray
        Interatomic distances in Angstroms.
    :param i: int
        Attractive inverse-power exponent (default: 6; 4 for ``dkoes_*`` presets).
    :param j: int
        Repulsive inverse-power exponent (default: 12; 8 for ``dkoes_*`` presets).
    :param smoothing: float
        Flat-bottom smoothing width in Angstroms (default: 0.0).
    :param cap: float
        Upper repulsive energy cap in raw term units (default: 100.0).
    :param cutoff: float
        Radial cutoff distance in Angstroms beyond which energy is 0.0 (default: 8.0).
    :param taxonomy: AtomTaxonomy
        Atom taxonomy supplying van der Waals radii (default: ``SMINA_TAXONOMY``).
    :return: np.ndarray
        Unweighted ``float64`` van der Waals energy values matching the shape of ``r``.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    d0 = float(taxonomy.vdw_radii[t1] + taxonomy.vdw_radii[t2])
    c_i, c_j = _find_vdw_coefficients(d0, 1.0, i, j)

    if smoothing > 0.0:
        r_eff = np.where(
            r_arr > d0 + smoothing,
            r_arr - smoothing,
            np.where(r_arr < d0 - smoothing, r_arr + smoothing, d0),
        )
    else:
        r_eff = r_arr

    eps = 1e-12
    r_safe = np.where(r_eff > 1e-6, r_eff, 1.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_i = r_safe**i
        r_j = r_safe**j
        raw = c_i / r_i + c_j / r_j
    valid = (r_eff > 1e-6) & (r_i > eps) & (r_j > eps) & np.isfinite(raw)
    val = np.where(valid, np.minimum(cap, raw), cap)
    return np.where(r_arr >= cutoff, 0.0, val)


def eval_non_dir_h_bond_lj(
    t1: int,
    t2: int,
    r: np.ndarray,
    offset: float = -0.7,
    cap: float = 100.0,
    cutoff: float = 8.0,
    taxonomy: AtomTaxonomy = SMINA_TAXONOMY,
) -> np.ndarray:
    """
    Evaluate the SMINA non-directional 10-12 Lennard-Jones hydrogen-bond potential.

    Gated by ``taxonomy.h_bond_possible(t1, t2)`` with ``d0 = r_xs[t1] + r_xs[t2] + offset``
    and fixed well depth ``5.0`` (``5 * [5*(d0/r)^12 - 6*(d0/r)^10]``, minimum ``-5.0`` at ``d0``;
    Koes et al., JCIM 2013).

    :param t1: int
        Atom type index of the first atom in ``taxonomy``.
    :param t2: int
        Atom type index of the second atom in ``taxonomy``.
    :param r: np.ndarray
        Interatomic distances in Angstroms.
    :param offset: float
        Equilibrium distance offset added to ``r_xs[t1] + r_xs[t2]`` (default: -0.7).
    :param cap: float
        Upper repulsive energy cap in raw term units (default: 100.0).
    :param cutoff: float
        Radial cutoff distance in Angstroms beyond which energy is 0.0 (default: 8.0).
    :param taxonomy: AtomTaxonomy
        Atom taxonomy supplying radii and donor/acceptor flags (default: ``SMINA_TAXONOMY``).
    :return: np.ndarray
        Unweighted ``float64`` 10-12 hydrogen-bond energy values (zeros if pair cannot H-bond).
    """
    r_arr = np.asarray(r, dtype=np.float64)
    if not taxonomy.h_bond_possible(t1, t2):
        return np.zeros_like(r_arr, dtype=np.float64)

    d0 = float(taxonomy.vdw_radii[t1] + taxonomy.vdw_radii[t2] + offset)
    c_10, c_12 = _find_vdw_coefficients(d0, 5.0, 10, 12)

    eps = 1e-12
    r_safe = np.where(r_arr > 1e-6, r_arr, 1.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        r_10 = r_safe**10
        r_12 = r_safe**12
        raw = c_10 / r_10 + c_12 / r_12
    valid = (r_arr > 1e-6) & (r_10 > eps) & (r_12 > eps) & np.isfinite(raw)
    val = np.where(valid, np.minimum(cap, raw), cap)
    return np.where(r_arr >= cutoff, 0.0, val)


def eval_ad4_solvation_base(
    t1: int,
    t2: int,
    r: np.ndarray,
    sigma: float = 3.6,
    cutoff: float = 8.0,
    taxonomy: AtomTaxonomy = SMINA_TAXONOMY,
) -> np.ndarray:
    """
    Evaluate the charge-independent AutoDock 4 desolvation term.

    Computes ``(S1 * V2 + S2 * V1) * exp(-r^2 / (4 * sigma^2))`` (Huey et al., JCC 2007;
    Koes et al., JCIM 2013).

    :param t1: int
        Atom type index of the first atom in ``taxonomy``.
    :param t2: int
        Atom type index of the second atom in ``taxonomy``.
    :param r: np.ndarray
        Interatomic distances in Angstroms.
    :param sigma: float
        Desolvation Gaussian width parameter in Angstroms (3.5 for ``ad4_scoring``,
        3.6 for ``dkoes_scoring``; default: 3.6).
    :param cutoff: float
        Radial cutoff distance in Angstroms beyond which energy is 0.0 (default: 8.0).
    :param taxonomy: AtomTaxonomy
        Atom taxonomy supplying ``ad_solvation`` and ``ad_volume`` arrays
        (default: ``SMINA_TAXONOMY``).
    :return: np.ndarray
        Unweighted ``float64`` charge-independent desolvation energies matching the shape of ``r``.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    if taxonomy.ad_solvation is None or taxonomy.ad_volume is None:
        raise ValueError(f"Taxonomy {taxonomy.name!r} lacks AD4 solvation/volume parameters.")
    coeff = float(
        taxonomy.ad_solvation[t1] * taxonomy.ad_volume[t2]
        + taxonomy.ad_solvation[t2] * taxonomy.ad_volume[t1]
    )
    inv_4sigma2 = 1.0 / (4.0 * sigma * sigma)
    val = coeff * np.exp(-(r_arr * r_arr) * inv_4sigma2)
    return np.where(r_arr >= cutoff, 0.0, val)


def eval_solv_q_pair_cpu(
    q1: float,
    v1: float,
    q2: float,
    v2: float,
    r2: float,
    charge_spec: ChargeSpec,
) -> float:
    """
    Evaluate the weighted charge-dependent AutoDock 4 desolvation energy for one atom pair.

    Computes ``w_solv * (s/q) * (|q1| * v2 + |q2| * v1) * exp(-r^2 / (4 * sigma^2))``
    (Huey et al., JCC 2007; Koes et al., JCIM 2013).

    :param q1: float
        Partial charge of atom 1 (in elementary charge units).
    :param v1: float
        AutoDock 4 atomic solvation volume of atom 1 (Angstroms^3).
    :param q2: float
        Partial charge of atom 2 (in elementary charge units).
    :param v2: float
        AutoDock 4 atomic solvation volume of atom 2 (Angstroms^3).
    :param r2: float
        Squared interatomic distance in Angstroms^2.
    :param charge_spec: ChargeSpec
        Charge scoring parameters specifying ``solv_weight_q``, ``solv_inv_4sigma2``,
        and ``solv_cutoff_sq``.
    :return: float
        Weighted charge-dependent desolvation energy in kcal/mol (0.0 if disabled or outside cutoff).
    """
    if not charge_spec.has_solv_q or r2 >= charge_spec.solv_cutoff_sq:
        return 0.0
    coeff = charge_spec.solv_weight_q * (abs(q1) * v2 + abs(q2) * v1)
    return coeff * math.exp(-r2 * charge_spec.solv_inv_4sigma2)


def eval_elec_pair_cpu(
    q1: float,
    q2: float,
    r2: float,
    charge_spec: ChargeSpec,
) -> float:
    """
    Evaluate the weighted SMINA capped inverse-power electrostatic energy for one atom pair.

    Computes ``w_elec * q1 * q2 * min(cap, 1 / r^i)`` with unit Coulomb scale 1.0 and
    radial capping applied before multiplying by ``q1 * q2`` (Koes et al., JCIM 2013).

    :param q1: float
        Partial charge of atom 1 (in elementary charge units).
    :param q2: float
        Partial charge of atom 2 (in elementary charge units).
    :param r2: float
        Squared interatomic distance in Angstroms^2.
    :param charge_spec: ChargeSpec
        Charge scoring parameters specifying ``elec_order``, ``elec_weight``,
        ``elec_cap``, and ``elec_cutoff_sq``.
    :return: float
        Weighted electrostatic energy in kcal/mol (0.0 if disabled or outside cutoff).
    """
    if not charge_spec.has_elec or charge_spec.elec_order == 0 or r2 >= charge_spec.elec_cutoff_sq:
        return 0.0
    if charge_spec.elec_order == 1:
        r_pow = math.sqrt(r2)
    elif charge_spec.elec_order == 2:
        r_pow = r2
    else:
        r_pow = r2 ** (0.5 * charge_spec.elec_order)
    radial = charge_spec.elec_cap if r_pow < 1e-12 else min(charge_spec.elec_cap, 1.0 / r_pow)
    return charge_spec.elec_weight * q1 * q2 * radial


def eval_pair_energy_exact(
    t1: int,
    t2: int,
    r: np.ndarray,
    sf_name: str = "vina",
    cutoff: float = 8.0,
) -> np.ndarray:
    """
    Evaluate exact type-only pairwise interaction energy at distances ``r`` in ``float64``.

    For charge-dependent presets (``ad4_scoring``, ``dkoes_scoring``), this evaluates all
    type-only terms plus the charge-independent part of ``ad4_solvation``, matching the
    values tabulated into ``PrecalcTable.smooth_table`` (Trott & Olson, JCC 2010;
    Quiroga & Villarreal, PLOS ONE 2016; Koes et al., JCIM 2013).

    :param t1: int
        Atom type index of the first atom in the scoring function's active taxonomy.
    :param t2: int
        Atom type index of the second atom in the scoring function's active taxonomy.
    :param r: np.ndarray
        Interatomic distances in Angstroms.
    :param sf_name: str
        Scoring function preset name (default: ``"vina"``).
    :param cutoff: float
        Radial cutoff distance in Angstroms (default: 8.0).
    :return: np.ndarray
        Weighted ``float64`` pairwise interaction energies (0.0 for ``r >= cutoff``).
    """
    sf = resolve_sf_name(sf_name)
    r_arr = np.asarray(r, dtype=np.float64)

    if sf == "vina":
        tax = XS19_TAXONOMY
        d = r_arr - float(tax.vdw_radii[t1] + tax.vdw_radii[t2])
        e = VINA_WEIGHTS["gauss1"] * eval_gauss(d, 0.0, 0.5)
        e = e + VINA_WEIGHTS["gauss2"] * eval_gauss(d, 3.0, 2.0)
        e = e + VINA_WEIGHTS["repulsion"] * eval_repulsion(d, 0.0)
        if bool(tax.is_hydrophobic[t1] and tax.is_hydrophobic[t2]):
            e = e + VINA_WEIGHTS["hydrophobic"] * eval_slope_step(d, good=0.5, bad=1.5)
        if tax.h_bond_possible(t1, t2):
            e = e + VINA_WEIGHTS["hydrogen"] * eval_slope_step(d, good=-0.7, bad=0.0)
        return np.where(r_arr >= cutoff, 0.0, e)

    if sf == "vinardo":
        tax = XS19_VINARDO_TAXONOMY
        d = r_arr - float(tax.vdw_radii[t1] + tax.vdw_radii[t2])
        e = VINARDO_WEIGHTS["gauss1"] * eval_gauss(d, 0.0, 0.8)
        e = e + VINARDO_WEIGHTS["repulsion"] * eval_repulsion(d, 0.0)
        if bool(tax.is_hydrophobic[t1] and tax.is_hydrophobic[t2]):
            e = e + VINARDO_WEIGHTS["hydrophobic"] * eval_slope_step(d, good=0.0, bad=2.5)
        if tax.h_bond_possible(t1, t2):
            e = e + VINARDO_WEIGHTS["hydrogen"] * eval_slope_step(d, good=-0.6, bad=0.0)
        return np.where(r_arr >= cutoff, 0.0, e)

    tax = SMINA_TAXONOMY
    if sf == "ad4_scoring":
        e = AD4_SCORING_WEIGHTS["vdw"] * eval_vdw(
            t1, t2, r_arr, i=6, j=12, smoothing=0.0, cap=100.0, cutoff=cutoff, taxonomy=tax
        )
        e = e + AD4_SCORING_WEIGHTS["hbond_lj"] * eval_non_dir_h_bond_lj(
            t1, t2, r_arr, offset=-0.7, cap=100.0, cutoff=cutoff, taxonomy=tax
        )
        e = e + AD4_SCORING_WEIGHTS["solvation"] * eval_ad4_solvation_base(
            t1,
            t2,
            r_arr,
            sigma=AD4_SCORING_WEIGHTS["solvation_sigma"],
            cutoff=cutoff,
            taxonomy=tax,
        )
        return np.where(r_arr >= cutoff, 0.0, e)

    if sf == "dkoes_scoring":
        d = r_arr - float(tax.vdw_radii[t1] + tax.vdw_radii[t2])
        e = DKOES_SCORING_WEIGHTS["vdw"] * eval_vdw(
            t1, t2, r_arr, i=4, j=8, smoothing=0.0, cap=100.0, cutoff=cutoff, taxonomy=tax
        )
        if tax.h_bond_possible(t1, t2):
            e = e + DKOES_SCORING_WEIGHTS["hydrogen"] * eval_slope_step(d, good=-0.7, bad=0.0)
        e = e + DKOES_SCORING_WEIGHTS["solvation"] * eval_ad4_solvation_base(
            t1,
            t2,
            r_arr,
            sigma=DKOES_SCORING_WEIGHTS["solvation_sigma"],
            cutoff=cutoff,
            taxonomy=tax,
        )
        return np.where(r_arr >= cutoff, 0.0, e)

    if sf == "dkoes_fast":
        d = r_arr - float(tax.vdw_radii[t1] + tax.vdw_radii[t2])
        e = DKOES_FAST_WEIGHTS["vdw"] * eval_vdw(
            t1, t2, r_arr, i=4, j=8, smoothing=0.0, cap=100.0, cutoff=cutoff, taxonomy=tax
        )
        if tax.h_bond_possible(t1, t2):
            e = e + DKOES_FAST_WEIGHTS["hydrogen"] * eval_slope_step(d, good=-0.7, bad=0.0)
        return np.where(r_arr >= cutoff, 0.0, e)

    if sf == "dkoes_scoring_old":
        d = r_arr - float(tax.vdw_radii[t1] + tax.vdw_radii[t2])
        e = DKOES_SCORING_OLD_WEIGHTS["vdw"] * eval_vdw(
            t1, t2, r_arr, i=4, j=8, smoothing=0.0, cap=100.0, cutoff=cutoff, taxonomy=tax
        )
        if tax.h_bond_possible(t1, t2):
            e = e + DKOES_SCORING_OLD_WEIGHTS["hydrogen"] * eval_slope_step(d, good=-0.7, bad=0.0)
        return np.where(r_arr >= cutoff, 0.0, e)

    raise ValueError(f"Unsupported scoring function: {sf_name!r}")


def _preset_metadata(
    sf: str,
    cutoff: float,
) -> tuple[str, int, float, ChargeSpec | None, np.ndarray | None, ConfIndependentSpec]:
    """
    Resolve taxonomy, charge specification, atomic volumes, and entropy terms for a preset.

    :param sf: str
        Canonical lowercase scoring function preset name.
    :param cutoff: float
        Radial interaction cutoff in Angstroms.
    :return: tuple[str, int, float, ChargeSpec | None, np.ndarray | None, ConfIndependentSpec]
        Tuple ``(taxonomy, num_types, rot_weight, charge_spec, atom_volumes, conf_indep)``.
    """
    cutoff_sq = cutoff * cutoff
    if sf == "vina":
        rot_w = VINA_WEIGHTS["rot"]
        return (
            "xs19",
            XS19_TAXONOMY.num_types,
            rot_w,
            None,
            None,
            ConfIndependentSpec((ConfIndepTerm("num_tors_div", 5.0 * rot_w / 0.1 - 1.0),)),
        )
    if sf == "vinardo":
        rot_w = VINARDO_WEIGHTS["rot"]
        return (
            "xs19",
            XS19_VINARDO_TAXONOMY.num_types,
            rot_w,
            None,
            None,
            ConfIndependentSpec((ConfIndepTerm("num_tors_div", 5.0 * rot_w / 0.1 - 1.0),)),
        )
    if sf == "ad4_scoring":
        sigma = AD4_SCORING_WEIGHTS["solvation_sigma"]
        charge_spec = ChargeSpec(
            has_solv_q=True,
            solv_weight_q=AD4_SCORING_WEIGHTS["solvation"] * AD4_SCORING_WEIGHTS["solvation_q"],
            solv_inv_4sigma2=1.0 / (4.0 * sigma * sigma),
            solv_cutoff_sq=cutoff_sq,
            has_elec=True,
            elec_order=1,
            elec_weight=AD4_SCORING_WEIGHTS["electrostatic"],
            elec_cap=100.0,
            elec_cutoff_sq=cutoff_sq,
            intra_has_charge=3,  # bit 0: solv_q, bit 1: elec
        )
        return (
            "smina",
            SMINA_TAXONOMY.num_types,
            0.0,
            charge_spec,
            SMINA_AD_VOLUME.copy(),
            ConfIndependentSpec((ConfIndepTerm("num_tors_add", AD4_SCORING_WEIGHTS["tors_add"]),)),
        )
    if sf == "dkoes_scoring":
        sigma = DKOES_SCORING_WEIGHTS["solvation_sigma"]
        charge_spec = ChargeSpec(
            has_solv_q=True,
            solv_weight_q=DKOES_SCORING_WEIGHTS["solvation"]
            * DKOES_SCORING_WEIGHTS["solvation_q"],
            solv_inv_4sigma2=1.0 / (4.0 * sigma * sigma),
            solv_cutoff_sq=cutoff_sq,
            has_elec=False,
            elec_order=0,
            elec_weight=0.0,
            elec_cap=100.0,
            elec_cutoff_sq=cutoff_sq,
            intra_has_charge=1,  # bit 0: solv_q
        )
        return (
            "smina",
            SMINA_TAXONOMY.num_types,
            0.0,
            charge_spec,
            SMINA_AD_VOLUME.copy(),
            ConfIndependentSpec(
                (
                    ConfIndepTerm("num_tors_sqr", DKOES_SCORING_WEIGHTS["tors_sqr"]),
                    ConfIndepTerm("constant_term", DKOES_SCORING_WEIGHTS["constant"]),
                )
            ),
        )
    if sf == "dkoes_fast":
        return (
            "smina",
            SMINA_TAXONOMY.num_types,
            0.0,
            None,
            None,
            ConfIndependentSpec(
                (
                    ConfIndepTerm("num_tors_sqr", DKOES_FAST_WEIGHTS["tors_sqr"]),
                    ConfIndepTerm("constant_term", DKOES_FAST_WEIGHTS["constant"]),
                )
            ),
        )
    if sf == "dkoes_scoring_old":
        return (
            "smina",
            SMINA_TAXONOMY.num_types,
            0.0,
            None,
            None,
            ConfIndependentSpec(
                (
                    ConfIndepTerm("num_tors_sqr", DKOES_SCORING_OLD_WEIGHTS["tors_sqr"]),
                    ConfIndepTerm("constant_term", DKOES_SCORING_OLD_WEIGHTS["constant"]),
                )
            ),
        )
    raise ValueError(f"Unsupported scoring function: {sf!r}")


def build_precalc_table(
    sf_name: str = "vina",
    factor: float = 32.0,
    cutoff: float = 8.0,
    cap: float = 1e6,
) -> PrecalcTable:
    """
    Precompute smooth and fast pairwise lookup tables for Vina, Vinardo, or SMINA presets.

    Tabulates pairwise ``(energy, dor)`` values on a uniform ``r^2`` grid with resolution
    ``1 / factor``, matching AutoDock Vina's ``precalculate_element`` layout.

    :param sf_name: str
        Scoring function preset name (default: ``"vina"``).
    :param factor: float
        Number of ``r^2`` lookup bins per square Angstrom (default: 32.0).
    :param cutoff: float
        Radial interaction cutoff in Angstroms (default: 8.0).
    :param cap: float
        Maximum pairwise energy cap applied before finite-difference differentiation
        (default: 1e6).
    :return: PrecalcTable
        Precalculated lookup table bundle ready for CPU reference scoring or Metal GPU upload.
    """
    sf = resolve_sf_name(sf_name)
    taxonomy, num_types, rot_weight, charge_spec, atom_volumes, conf_indep = _preset_metadata(
        sf, cutoff=cutoff
    )

    cutoff_sq = cutoff * cutoff
    num_bins = int(factor * cutoff_sq) + 3
    num_pairs = (num_types * (num_types + 1)) // 2

    rs = np.sqrt(np.arange(num_bins, dtype=np.float64) / factor)

    smooth = np.zeros((num_pairs, num_bins, 2), dtype=np.float32)
    fast = np.zeros((num_pairs, num_bins), dtype=np.float32)

    for t1 in range(num_types):
        for t2 in range(t1, num_types):
            pidx = triangular_pair_index(t1, t2, num_types)
            e = np.minimum(cap, eval_pair_energy_exact(t1, t2, rs, sf_name=sf, cutoff=cutoff))

            # Exact AutoDock Vina precalculate_element::init_from_smooth_fst + float32 stability clamp
            dor = np.zeros(num_bins, dtype=np.float64)
            delta = rs[2:] - rs[:-2]
            dor[1:-1] = (e[2:] - e[:-2]) / (delta * rs[1:-1])
            dor = np.clip(dor, -1e6, 1e6)
            dor[0] = 0.0
            dor[-1] = 0.0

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
        taxonomy=taxonomy,
        charge_spec=charge_spec,
        atom_volumes=atom_volumes,
        conf_indep=conf_indep,
    )


def conf_independent(energy: float, num_movable_torsions: float, rot_weight: float = 0.05846) -> float:
    """
    Apply AutoDock Vina's conformational entropy rotatable-bond divisor.

    Computes ``energy / (1 + rot_weight * num_movable_torsions)`` (Trott & Olson, JCC 2010).

    :param energy: float
        Raw interaction energy in kcal/mol.
    :param num_movable_torsions: float
        Effective number of movable ligand torsions.
    :param rot_weight: float
        Rotatable-bond entropy weight (default: 0.05846).
    :return: float
        Entropy-scaled binding affinity in kcal/mol.
    """
    return float(energy) / (1.0 + rot_weight * float(num_movable_torsions))


def eval_precalc_deriv_cpu(table: PrecalcTable, pair_idx: int, r2: float) -> tuple[float, float]:
    """
    Evaluate linearly interpolated pairwise energy and radial derivative ``(dE/dr) / r`` on CPU.

    Reference implementation matching AutoDock Vina's ``precalculate_element::eval_deriv``.

    :param table: PrecalcTable
        Precalculated pairwise lookup table.
    :param pair_idx: int
        Upper-triangular atom-type pair index into ``table.smooth_table``.
    :param r2: float
        Squared interatomic distance in Angstroms^2.
    :return: tuple[float, float]
        Pair ``(energy, dor)`` where ``dor = (dE/dr) / r`` (``(0.0, 0.0)`` outside cutoff).
    """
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
    """
    Evaluate midpoint-tabulated pairwise energy on CPU for affinity grid construction.

    Reference implementation matching AutoDock Vina's ``precalculate_element::eval_fast``.

    :param table: PrecalcTable
        Precalculated pairwise lookup table.
    :param pair_idx: int
        Upper-triangular atom-type pair index into ``table.fast_table``.
    :param r2: float
        Squared interatomic distance in Angstroms^2.
    :return: float
        Fast-table pairwise energy in kcal/mol (0.0 outside cutoff).
    """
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
    receptor_charges: np.ndarray | None = None,
    ligand_charges: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """
    Compute exact single-point pairwise intermolecular, intramolecular, and affinity energies on CPU.

    Supports both legacy ``xs19`` (``vina``/``vinardo``) and SMINA charge-dependent presets
    (``ad4_scoring``, ``dkoes_scoring``) in ``float64`` precision.

    :param receptor_coords: np.ndarray
        Receptor heavy-atom 3D coordinates of shape ``(N_rec, 3)``.
    :param receptor_xs: np.ndarray
        Receptor atom type indices of shape ``(N_rec,)`` in ``table.taxonomy``.
    :param ligand_coords: np.ndarray
        Ligand atom 3D coordinates of shape ``(N_lig, 3)``.
    :param ligand_xs: np.ndarray
        Ligand atom type indices of shape ``(N_lig,)`` in ``table.taxonomy`` (``-1`` for ignored atoms).
    :param intra_pairs: np.ndarray
        Intramolecular 1-5+ movable atom pair table of shape ``(N_intra, 3)`` storing
        ``(atom_i, atom_j, pair_type_idx)``.
    :param table: PrecalcTable
        Precalculated pairwise lookup table and charge/entropy metadata.
    :param num_movable_torsions: float
        Effective movable torsion count for conformation-independent affinity scaling.
    :param receptor_charges: np.ndarray or None
        Optional receptor partial charges of shape ``(N_rec,)`` for charge-dependent presets.
    :param ligand_charges: np.ndarray or None
        Optional ligand partial charges of shape ``(N_lig,)`` for charge-dependent presets.
    :return: tuple[float, float, float]
        Tuple ``(affinity, inter_raw, intra_raw)`` in kcal/mol.
    """
    from scipy.spatial import cKDTree

    heavy_lig = np.where(ligand_xs >= 0)[0]
    rec_tree = cKDTree(receptor_coords)
    lig_tree = cKDTree(ligand_coords[heavy_lig])
    search_cutoff = table.max_cutoff
    pairs = lig_tree.query_ball_tree(rec_tree, r=search_cutoff)

    cs = table.charge_spec
    vols = table.atom_volumes
    has_solv_q = cs is not None and cs.has_solv_q and vols is not None
    has_elec = cs is not None and cs.has_elec

    e_inter = 0.0
    for local_i, rec_list in enumerate(pairs):
        ai = int(heavy_lig[local_i])
        ti = int(ligand_xs[ai])
        p_lig = ligand_coords[ai]
        q_l = float(ligand_charges[ai]) if ligand_charges is not None else 0.0
        v_l = float(vols[ti]) if (has_solv_q and vols is not None) else 0.0
        for rj in rec_list:
            diff = p_lig - receptor_coords[rj]
            r2 = float(np.dot(diff, diff))
            tr = int(receptor_xs[rj])
            if r2 < table.cutoff_sq:
                pidx = triangular_pair_index(ti, tr, table.num_types)
                e, _ = eval_precalc_deriv_cpu(table, pidx, r2)
                e_inter += e
            if cs is not None:
                q_r = float(receptor_charges[rj]) if receptor_charges is not None else 0.0
                if has_solv_q and vols is not None:
                    e_inter += eval_solv_q_pair_cpu(q_l, v_l, q_r, float(vols[tr]), r2, cs)
                if has_elec:
                    e_inter += eval_elec_pair_cpu(q_l, q_r, r2, cs)

    intra_solv_q = has_solv_q and cs is not None and ((cs.intra_has_charge & 1) != 0)
    intra_elec = has_elec and cs is not None and ((cs.intra_has_charge & 2) != 0)

    e_intra = 0.0
    for ai_raw, aj_raw, pidx in intra_pairs:
        ai_i = int(ai_raw)
        aj_i = int(aj_raw)
        diff = ligand_coords[ai_i] - ligand_coords[aj_i]
        r2 = float(np.dot(diff, diff))
        if r2 < table.cutoff_sq:
            e, _ = eval_precalc_deriv_cpu(table, int(pidx), r2)
            e_intra += e
        if cs is not None and (intra_solv_q or intra_elec):
            q_i = float(ligand_charges[ai_i]) if ligand_charges is not None else 0.0
            q_j = float(ligand_charges[aj_i]) if ligand_charges is not None else 0.0
            if intra_solv_q and vols is not None:
                ti = int(ligand_xs[ai_i])
                tj = int(ligand_xs[aj_i])
                e_intra += eval_solv_q_pair_cpu(q_i, float(vols[ti]), q_j, float(vols[tj]), r2, cs)
            if intra_elec:
                e_intra += eval_elec_pair_cpu(q_i, q_j, r2, cs)

    affinity = table.eval_affinity(e_inter, num_movable_torsions)
    return affinity, e_inter, e_intra
