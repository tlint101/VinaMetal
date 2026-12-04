"""AutoDock4 (AD4), X-Score (XS), and SMINA unified atom typing and physical parameters.

Implementation of published atom-typing rules and physical constants:
- AutoDock Vina XS atom typing and van der Waals radii (Trott & Olson, J. Comput. Chem. 2010;
  AutoDock Vina Apache-2.0 specification).
- AutoDock 4 atomic solvation, volume, and Lennard-Jones parameters (Huey et al.,
  J. Comput. Chem. 28:1145-1152, 2007).
- SMINA unified AD4+XS heavy-atom taxonomy and parameters (Koes, Baumgartner & Camacho,
  J. Chem. Inf. Model. 53:1893-1904, 2013; optional Boron extension from GNINA).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# ============================================================================
# AutoDock4 (AD4) atom type indices
# ============================================================================
AD_TYPE_C = 0
AD_TYPE_A = 1
AD_TYPE_N = 2
AD_TYPE_O = 3
AD_TYPE_P = 4
AD_TYPE_S = 5
AD_TYPE_H = 6
AD_TYPE_F = 7
AD_TYPE_I = 8
AD_TYPE_NA = 9
AD_TYPE_OA = 10
AD_TYPE_SA = 11
AD_TYPE_HD = 12
AD_TYPE_Mg = 13
AD_TYPE_Mn = 14
AD_TYPE_Zn = 15
AD_TYPE_Ca = 16
AD_TYPE_Fe = 17
AD_TYPE_Cl = 18
AD_TYPE_Br = 19
AD_TYPE_Si = 20
AD_TYPE_At = 21
AD_TYPE_G0 = 22
AD_TYPE_G1 = 23
AD_TYPE_G2 = 24
AD_TYPE_G3 = 25
AD_TYPE_CG0 = 26
AD_TYPE_CG1 = 27
AD_TYPE_CG2 = 28
AD_TYPE_CG3 = 29
AD_TYPE_W = 30
AD_TYPE_SIZE = 31

AD_NAME_TO_TYPE: dict[str, int] = {
    "C": AD_TYPE_C,
    "A": AD_TYPE_A,
    "N": AD_TYPE_N,
    "O": AD_TYPE_O,
    "P": AD_TYPE_P,
    "S": AD_TYPE_S,
    "H": AD_TYPE_H,
    "F": AD_TYPE_F,
    "I": AD_TYPE_I,
    "NA": AD_TYPE_NA,
    "OA": AD_TYPE_OA,
    "SA": AD_TYPE_SA,
    "HD": AD_TYPE_HD,
    "Mg": AD_TYPE_Mg,
    "MG": AD_TYPE_Mg,
    "Mn": AD_TYPE_Mn,
    "MN": AD_TYPE_Mn,
    "Zn": AD_TYPE_Zn,
    "ZN": AD_TYPE_Zn,
    "Ca": AD_TYPE_Ca,
    "CA": AD_TYPE_Ca,
    "Fe": AD_TYPE_Fe,
    "FE": AD_TYPE_Fe,
    "Cl": AD_TYPE_Cl,
    "CL": AD_TYPE_Cl,
    "Br": AD_TYPE_Br,
    "BR": AD_TYPE_Br,
    "Si": AD_TYPE_Si,
    "SI": AD_TYPE_Si,
    "At": AD_TYPE_At,
    "AT": AD_TYPE_At,
    "G0": AD_TYPE_G0,
    "G1": AD_TYPE_G1,
    "G2": AD_TYPE_G2,
    "G3": AD_TYPE_G3,
    "CG0": AD_TYPE_CG0,
    "CG1": AD_TYPE_CG1,
    "CG2": AD_TYPE_CG2,
    "CG3": AD_TYPE_CG3,
    "W": AD_TYPE_W,
    # Equivalences from AutoDock Vina atom_constants.h
    "Se": AD_TYPE_S,
    "SE": AD_TYPE_S,
    # Common non-standard PDBQT aliases
    "NS": AD_TYPE_N,
    "OS": AD_TYPE_O,
    "HS": AD_TYPE_HD,
    "CG": AD_TYPE_CG0,
    "B": AD_TYPE_C,
}

NON_AD_METALS: frozenset[str] = frozenset(
    {
        "Cu", "CU", "Fe", "FE", "Na", "K", "Hg", "HG", "Co", "CO", "U", "Cd", "CD", "Ni", "NI",
        "Pt", "PT", "Au", "AU", "Ag", "AG", "Li", "LI", "Al", "AL", "Ga", "GA", "Gd", "GD",
        "As", "AS", "Bi", "BI", "Sb", "SB", "Sn", "SN", "Ba", "BA", "Sr", "SR", "Ti", "TI",
        "Ru", "RU", "Pd", "PD", "Cr", "CR", "V", "Te", "TE", "Ge", "GE", "Tc", "TC", "Re", "RE",
        "Lu", "LU", "In", "IN", "La", "LA", "Sm", "SM", "Ra", "RA", "Tl", "TL", "Zr", "ZR",
        "Mo", "MO", "W", "Ir", "IR", "Os", "OS", "Rh", "RH", "Pb", "PB", "Cs", "CS", "Rb", "RB",
        "Be", "BE", "Sc", "SC", "Y",
    }
)

# Exact covalent radii from AutoDock Vina atom_constants.h
AD_COVALENT_RADII = np.array(
    [
        0.77,  # C
        0.77,  # A
        0.75,  # N
        0.73,  # O
        1.06,  # P
        1.02,  # S
        0.37,  # H
        0.71,  # F
        1.33,  # I
        0.75,  # NA
        0.73,  # OA
        1.02,  # SA
        0.37,  # HD
        1.30,  # Mg
        1.39,  # Mn
        1.31,  # Zn
        1.74,  # Ca
        1.25,  # Fe
        0.99,  # Cl
        1.14,  # Br
        1.11,  # Si
        1.44,  # At
        0.77,  # G0
        0.77,  # G1
        0.77,  # G2
        0.77,  # G3
        0.77,  # CG0
        0.77,  # CG1
        0.77,  # CG2
        0.77,  # CG3
        0.00,  # W
    ],
    dtype=np.float64,
)
METAL_COVALENT_RADIUS = 1.75

# ============================================================================
# X-Score (XS) heavy atom type indices (exact AutoDock Vina 1.2 ordering)
# ============================================================================
XS_TYPE_C_H = 0
XS_TYPE_C_P = 1
XS_TYPE_N_P = 2
XS_TYPE_N_D = 3
XS_TYPE_N_A = 4
XS_TYPE_N_DA = 5
XS_TYPE_O_P = 6
XS_TYPE_O_D = 7
XS_TYPE_O_A = 8
XS_TYPE_O_DA = 9
XS_TYPE_S_P = 10
XS_TYPE_P_P = 11
XS_TYPE_F_H = 12
XS_TYPE_Cl_H = 13
XS_TYPE_Br_H = 14
XS_TYPE_I_H = 15
XS_TYPE_Si = 16
XS_TYPE_At = 17
XS_TYPE_Met_D = 18
XS_TYPE_SIZE = 19  # Non-macrocycle scoring types (0..18)
XS_TYPE_IGNORE = -1  # Hydrogens (H/HD) and dummy atoms ignored in Vina scoring

XS_TYPE_NAMES: tuple[str, ...] = (
    "C_H",
    "C_P",
    "N_P",
    "N_D",
    "N_A",
    "N_DA",
    "O_P",
    "O_D",
    "O_A",
    "O_DA",
    "S_P",
    "P_P",
    "F_H",
    "Cl_H",
    "Br_H",
    "I_H",
    "Si",
    "At",
    "Met_D",
)

# Exact Vina van der Waals radii (Angstroms)
XS_VDW_RADII = np.array(
    [
        1.9,  # C_H
        1.9,  # C_P
        1.8,  # N_P
        1.8,  # N_D
        1.8,  # N_A
        1.8,  # N_DA
        1.7,  # O_P
        1.7,  # O_D
        1.7,  # O_A
        1.7,  # O_DA
        2.0,  # S_P
        2.1,  # P_P
        1.5,  # F_H
        1.8,  # Cl_H
        2.0,  # Br_H
        2.2,  # I_H
        2.2,  # Si
        2.3,  # At
        1.2,  # Met_D
    ],
    dtype=np.float64,
)

# Exact Vinardo van der Waals radii (Angstroms)
XS_VINARDO_VDW_RADII = np.array(
    [
        2.0,  # C_H
        2.0,  # C_P
        1.7,  # N_P
        1.7,  # N_D
        1.7,  # N_A
        1.7,  # N_DA
        1.6,  # O_P
        1.6,  # O_D
        1.6,  # O_A
        1.6,  # O_DA
        2.0,  # S_P
        2.1,  # P_P
        1.5,  # F_H
        1.8,  # Cl_H
        2.0,  # Br_H
        2.2,  # I_H
        2.2,  # Si
        2.3,  # At
        1.2,  # Met_D
    ],
    dtype=np.float64,
)


def parse_ad_type(label: str) -> tuple[int, bool]:
    """
    Parse a PDBQT AutoDock4 atom-type label into its type index and metal flag.

    :param label: str
        Atom-type string from columns 78-79 of a PDBQT ``ATOM``/``HETATM`` record.
    :return: tuple[int, bool]
        ``(ad_type, is_non_ad_metal)`` where ``ad_type`` is an ``AD_TYPE_*`` index
        (or ``AD_TYPE_SIZE`` for non-AD metals) and ``is_non_ad_metal`` is True for
        metal elements outside the standard AD4 set.
    """
    s = label.strip()
    if s in AD_NAME_TO_TYPE:
        return AD_NAME_TO_TYPE[s], False
    if s in NON_AD_METALS:
        return AD_TYPE_SIZE, True
    # Case-insensitive fallback
    for k, v in AD_NAME_TO_TYPE.items():
        if k.lower() == s.lower():
            return v, False
    raise ValueError(f"Unknown AutoDock4 atom type in PDBQT: {label!r}")


def ad_is_hydrogen(ad: int) -> bool:
    """
    Check whether an AutoDock4 atom type index represents hydrogen (``H`` or ``HD``).

    :param ad: int
        AutoDock4 atom type index.
    :return: bool
        True if ``ad`` is ``AD_TYPE_H`` or ``AD_TYPE_HD``.
    """
    return ad == AD_TYPE_H or ad == AD_TYPE_HD


def ad_is_heteroatom(ad: int) -> bool:
    """
    Check whether an AutoDock4 atom type index is a heavy heteroatom (not C, A, H, or HD).

    :param ad: int
        AutoDock4 atom type index.
    :return: bool
        True if ``ad`` is a valid AD4 heavy heteroatom type.
    """
    return ad not in (AD_TYPE_A, AD_TYPE_C, AD_TYPE_H, AD_TYPE_HD) and ad < AD_TYPE_SIZE


def xs_is_hydrophobic(xs: int) -> bool:
    """
    Check whether a Vina X-Score (``XS``) atom type is hydrophobic.

    :param xs: int
        X-Score atom type index (``0..XS_TYPE_SIZE-1``).
    :return: bool
        True for ``C_H``, ``F_H``, ``Cl_H``, ``Br_H``, or ``I_H``.
    """
    return xs in (XS_TYPE_C_H, XS_TYPE_F_H, XS_TYPE_Cl_H, XS_TYPE_Br_H, XS_TYPE_I_H)


def xs_is_acceptor(xs: int) -> bool:
    """
    Check whether a Vina X-Score (``XS``) atom type is an H-bond acceptor.

    :param xs: int
        X-Score atom type index (``0..XS_TYPE_SIZE-1``).
    :return: bool
        True for ``N_A``, ``N_DA``, ``O_A``, or ``O_DA``.
    """
    return xs in (XS_TYPE_N_A, XS_TYPE_N_DA, XS_TYPE_O_A, XS_TYPE_O_DA)


def xs_is_donor(xs: int) -> bool:
    """
    Check whether a Vina X-Score (``XS``) atom type is an H-bond donor.

    :param xs: int
        X-Score atom type index (``0..XS_TYPE_SIZE-1``).
    :return: bool
        True for ``N_D``, ``N_DA``, ``O_D``, ``O_DA``, or ``Met_D``.
    """
    return xs in (XS_TYPE_N_D, XS_TYPE_N_DA, XS_TYPE_O_D, XS_TYPE_O_DA, XS_TYPE_Met_D)


def xs_h_bond_possible(t1: int, t2: int) -> bool:
    """
    Check whether two Vina X-Score (``XS``) atom types form an H-bond donor-acceptor pair.

    :param t1: int
        First X-Score atom type index.
    :param t2: int
        Second X-Score atom type index.
    :return: bool
        True if one type is an XS donor and the other is an XS acceptor.
    """
    return (xs_is_donor(t1) and xs_is_acceptor(t2)) or (xs_is_donor(t2) and xs_is_acceptor(t1))


def triangular_pair_index(t1: int, t2: int, num_types: int = XS_TYPE_SIZE) -> int:
    """
    Compute the symmetric upper-triangular lookup index for an atom-type pair.

    :param t1: int
        First atom type index (``0..num_types-1``).
    :param t2: int
        Second atom type index (``0..num_types-1``).
    :param num_types: int
        Total number of atom types in the active taxonomy (default: ``XS_TYPE_SIZE``).
    :return: int
        Flat upper-triangular pair index in ``[0, num_types * (num_types + 1) // 2)``.
    """
    a, b = (t1, t2) if t1 <= t2 else (t2, t1)
    return a * num_types - (a * (a - 1)) // 2 + (b - a)


def detect_covalent_bonds(
    coords: np.ndarray,
    ad_types: np.ndarray,
    non_ad_metals: np.ndarray,
    extra_bonds: list[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """
    Detect covalent bonds using AutoDock Vina's exact covalent-radius distance criterion.

    Two atoms ``i`` and ``j`` are covalently bonded if
    ``dist(i, j) <= 1.1 * (cov_radius(i) + cov_radius(j))``, matching
    ``model::assign_bonds`` in AutoDock Vina (Trott & Olson, J. Comput. Chem. 2010).

    :param coords: np.ndarray
        Atom Cartesian coordinates of shape ``(N, 3)`` in Angstroms.
    :param ad_types: np.ndarray
        Integer AutoDock4 atom type indices of shape ``(N,)``.
    :param non_ad_metals: np.ndarray
        Boolean mask of shape ``(N,)`` indicating non-AD metal atoms.
    :param extra_bonds: list[tuple[int, int]] or None
        Optional explicit ``(atom_i, atom_j)`` bonded pairs (e.g., from ``BRANCH``
        records) added unconditionally to the adjacency list (default: None).
    :return: list[list[int]]
        Undirected covalent adjacency list of length ``N``.
    """
    from scipy.spatial import cKDTree

    n = len(coords)
    adj: list[list[int]] = [[] for _ in range(n)]
    if n == 0:
        return adj

    cov = np.where(
        non_ad_metals,
        METAL_COVALENT_RADIUS,
        AD_COVALENT_RADII[np.clip(ad_types, 0, AD_TYPE_SIZE - 1)],
    )
    max_r = float(np.max(cov)) * 2.2 + 1e-4

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=max_r, output_type="ndarray")
    if len(pairs) > 0:
        i_idx = pairs[:, 0]
        j_idx = pairs[:, 1]
        d = np.linalg.norm(coords[i_idx] - coords[j_idx], axis=1)
        thresh = 1.1 * (cov[i_idx] + cov[j_idx])
        bonded = (d <= thresh) & (d > 1e-4)
        for a, b in pairs[bonded]:
            ia, ib = int(a), int(b)
            adj[ia].append(ib)
            adj[ib].append(ia)

    if extra_bonds:
        for ia, ib in extra_bonds:
            if 0 <= ia < n and 0 <= ib < n and ia != ib:
                if ib not in adj[ia]:
                    adj[ia].append(ib)
                if ia not in adj[ib]:
                    adj[ib].append(ia)

    return adj


def assign_xs_types(
    ad_types: np.ndarray,
    non_ad_metals: np.ndarray,
    adjacency: list[list[int]],
) -> np.ndarray:
    """
    Assign AutoDock Vina X-Score (``XS``) atom types from AD4 types and covalent neighbors.

    Exact match to ``model::assign_types`` in AutoDock Vina (Trott & Olson, J. Comput.
    Chem. 2010):
    - ``H``, ``HD`` -> ``XS_TYPE_IGNORE`` (-1)
    - ``C``, ``A`` -> ``C_P`` if covalently bonded to any heteroatom, else ``C_H``
    - ``N`` -> ``N_D`` if bonded to ``HD``, else ``N_P``
    - ``NA`` -> ``N_DA`` if bonded to ``HD``, else ``N_A``
    - ``O`` -> ``O_D`` if bonded to ``HD``, else ``O_P``
    - ``OA`` -> ``O_DA`` if bonded to ``HD``, else ``O_A``
    - ``Mg``, ``Mn``, ``Zn``, ``Ca``, ``Fe``, and non-AD metals -> ``Met_D``

    :param ad_types: np.ndarray
        Integer AutoDock4 atom type indices of shape ``(N,)``.
    :param non_ad_metals: np.ndarray
        Boolean mask of shape ``(N,)`` indicating non-AD metal atoms.
    :param adjacency: list[list[int]]
        Undirected covalent bond adjacency list of length ``N``.
    :return: np.ndarray
        ``(N,)`` ``int32`` array of XS atom type indices (``XS_TYPE_IGNORE`` for ignored atoms).
    """
    n = len(ad_types)
    xs = np.full(n, XS_TYPE_IGNORE, dtype=np.int32)

    for i in range(n):
        if non_ad_metals[i]:
            xs[i] = XS_TYPE_Met_D
            continue

        ad = int(ad_types[i])
        nbrs = adjacency[i]

        if ad in (AD_TYPE_H, AD_TYPE_HD, AD_TYPE_W, AD_TYPE_G0, AD_TYPE_G1, AD_TYPE_G2, AD_TYPE_G3):
            xs[i] = XS_TYPE_IGNORE
        elif ad in (AD_TYPE_C, AD_TYPE_A, AD_TYPE_CG0, AD_TYPE_CG1, AD_TYPE_CG2, AD_TYPE_CG3):
            has_hetero = any(
                bool(non_ad_metals[j]) or ad_is_heteroatom(int(ad_types[j])) for j in nbrs
            )
            xs[i] = XS_TYPE_C_P if has_hetero else XS_TYPE_C_H
        elif ad == AD_TYPE_N:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            xs[i] = XS_TYPE_N_D if has_hd else XS_TYPE_N_P
        elif ad == AD_TYPE_NA:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            xs[i] = XS_TYPE_N_DA if has_hd else XS_TYPE_N_A
        elif ad == AD_TYPE_O:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            xs[i] = XS_TYPE_O_D if has_hd else XS_TYPE_O_P
        elif ad == AD_TYPE_OA:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            xs[i] = XS_TYPE_O_DA if has_hd else XS_TYPE_O_A
        elif ad in (AD_TYPE_S, AD_TYPE_SA):
            xs[i] = XS_TYPE_S_P
        elif ad == AD_TYPE_P:
            xs[i] = XS_TYPE_P_P
        elif ad == AD_TYPE_F:
            xs[i] = XS_TYPE_F_H
        elif ad == AD_TYPE_Cl:
            xs[i] = XS_TYPE_Cl_H
        elif ad == AD_TYPE_Br:
            xs[i] = XS_TYPE_Br_H
        elif ad == AD_TYPE_I:
            xs[i] = XS_TYPE_I_H
        elif ad == AD_TYPE_Si:
            xs[i] = XS_TYPE_Si
        elif ad == AD_TYPE_At:
            xs[i] = XS_TYPE_At
        elif ad in (AD_TYPE_Mg, AD_TYPE_Mn, AD_TYPE_Zn, AD_TYPE_Ca, AD_TYPE_Fe):
            xs[i] = XS_TYPE_Met_D
        else:
            xs[i] = XS_TYPE_IGNORE

    return xs


# ============================================================================
# SMINA unified heavy-atom taxonomy (25 strict SMINA heavy types + Boron = 26)
# References: Koes et al. (JCIM 2013); Huey et al. (JCC 2007).
# Hydrogens (H/HD), waters (W), and dummy glue atoms (G0..G3) map to -1.
# ============================================================================
SMINA_TYPE_AliphaticCarbonXSHydrophobe = 0
SMINA_TYPE_AliphaticCarbonXSNonHydrophobe = 1
SMINA_TYPE_AromaticCarbonXSHydrophobe = 2
SMINA_TYPE_AromaticCarbonXSNonHydrophobe = 3
SMINA_TYPE_Nitrogen = 4
SMINA_TYPE_NitrogenXSDonor = 5
SMINA_TYPE_NitrogenXSDonorAcceptor = 6
SMINA_TYPE_NitrogenXSAcceptor = 7
SMINA_TYPE_Oxygen = 8
SMINA_TYPE_OxygenXSDonor = 9
SMINA_TYPE_OxygenXSDonorAcceptor = 10
SMINA_TYPE_OxygenXSAcceptor = 11
SMINA_TYPE_Sulfur = 12
SMINA_TYPE_SulfurAcceptor = 13
SMINA_TYPE_Phosphorus = 14
SMINA_TYPE_Fluorine = 15
SMINA_TYPE_Chlorine = 16
SMINA_TYPE_Bromine = 17
SMINA_TYPE_Iodine = 18
SMINA_TYPE_Magnesium = 19
SMINA_TYPE_Manganese = 20
SMINA_TYPE_Zinc = 21
SMINA_TYPE_Calcium = 22
SMINA_TYPE_Iron = 23
SMINA_TYPE_GenericMetal = 24
SMINA_TYPE_Boron = 25
SMINA_TYPE_SIZE = 26
SMINA_TYPE_IGNORE = XS_TYPE_IGNORE  # -1 (H/HD/W/G0..G3/At omitted from SMINA GPU scoring)

SMINA_TYPE_NAMES: tuple[str, ...] = (
    "AliphaticCarbonXSHydrophobe",
    "AliphaticCarbonXSNonHydrophobe",
    "AromaticCarbonXSHydrophobe",
    "AromaticCarbonXSNonHydrophobe",
    "Nitrogen",
    "NitrogenXSDonor",
    "NitrogenXSDonorAcceptor",
    "NitrogenXSAcceptor",
    "Oxygen",
    "OxygenXSDonor",
    "OxygenXSDonorAcceptor",
    "OxygenXSAcceptor",
    "Sulfur",
    "SulfurAcceptor",
    "Phosphorus",
    "Fluorine",
    "Chlorine",
    "Bromine",
    "Iodine",
    "Magnesium",
    "Manganese",
    "Zinc",
    "Calcium",
    "Iron",
    "GenericMetal",
    "Boron",
)

SMINA_AD_NAMES: tuple[str, ...] = (
    "C",
    "C",
    "A",
    "A",
    "N",
    "N",
    "NA",
    "NA",
    "O",
    "O",
    "OA",
    "OA",
    "S",
    "SA",
    "P",
    "F",
    "Cl",
    "Br",
    "I",
    "Mg",
    "Mn",
    "Zn",
    "Ca",
    "Fe",
    "M",
    "B",
)

# Verified 26x10 per-type physical parameter arrays (Koes et al. 2013; Huey et al. 2007)
SMINA_AD_RADIUS = np.array(
    [
        2.000000,  # AliphaticCarbonXSHydrophobe
        2.000000,  # AliphaticCarbonXSNonHydrophobe
        2.000000,  # AromaticCarbonXSHydrophobe
        2.000000,  # AromaticCarbonXSNonHydrophobe
        1.750000,  # Nitrogen
        1.750000,  # NitrogenXSDonor
        1.750000,  # NitrogenXSDonorAcceptor
        1.750000,  # NitrogenXSAcceptor
        1.600000,  # Oxygen
        1.600000,  # OxygenXSDonor
        1.600000,  # OxygenXSDonorAcceptor
        1.600000,  # OxygenXSAcceptor
        2.000000,  # Sulfur
        2.000000,  # SulfurAcceptor
        2.100000,  # Phosphorus
        1.545000,  # Fluorine
        2.045000,  # Chlorine
        2.165000,  # Bromine
        2.360000,  # Iodine
        0.650000,  # Magnesium
        0.650000,  # Manganese
        0.740000,  # Zinc
        0.990000,  # Calcium
        0.650000,  # Iron
        1.200000,  # GenericMetal
        2.040000,  # Boron
    ],
    dtype=np.float64,
)

SMINA_AD_DEPTH = np.array(
    [
        0.150000,  # AliphaticCarbonXSHydrophobe
        0.150000,  # AliphaticCarbonXSNonHydrophobe
        0.150000,  # AromaticCarbonXSHydrophobe
        0.150000,  # AromaticCarbonXSNonHydrophobe
        0.160000,  # Nitrogen
        0.160000,  # NitrogenXSDonor
        0.160000,  # NitrogenXSDonorAcceptor
        0.160000,  # NitrogenXSAcceptor
        0.200000,  # Oxygen
        0.200000,  # OxygenXSDonor
        0.200000,  # OxygenXSDonorAcceptor
        0.200000,  # OxygenXSAcceptor
        0.200000,  # Sulfur
        0.200000,  # SulfurAcceptor
        0.200000,  # Phosphorus
        0.080000,  # Fluorine
        0.276000,  # Chlorine
        0.389000,  # Bromine
        0.550000,  # Iodine
        0.875000,  # Magnesium
        0.875000,  # Manganese
        0.550000,  # Zinc
        0.550000,  # Calcium
        0.010000,  # Iron
        0.000000,  # GenericMetal
        0.180000,  # Boron
    ],
    dtype=np.float64,
)

SMINA_AD_SOLVATION = np.array(
    [
        -0.001430,  # AliphaticCarbonXSHydrophobe
        -0.001430,  # AliphaticCarbonXSNonHydrophobe
        -0.000520,  # AromaticCarbonXSHydrophobe
        -0.000520,  # AromaticCarbonXSNonHydrophobe
        -0.001620,  # Nitrogen
        -0.001620,  # NitrogenXSDonor
        -0.001620,  # NitrogenXSDonorAcceptor
        -0.001620,  # NitrogenXSAcceptor
        -0.002510,  # Oxygen
        -0.002510,  # OxygenXSDonor
        -0.002510,  # OxygenXSDonorAcceptor
        -0.002510,  # OxygenXSAcceptor
        -0.002140,  # Sulfur
        -0.002140,  # SulfurAcceptor
        -0.001100,  # Phosphorus
        -0.001100,  # Fluorine
        -0.001100,  # Chlorine
        -0.001100,  # Bromine
        -0.001100,  # Iodine
        -0.001100,  # Magnesium
        -0.001100,  # Manganese
        -0.001100,  # Zinc
        -0.001100,  # Calcium
        -0.001100,  # Iron
        -0.001100,  # GenericMetal
        -0.001100,  # Boron
    ],
    dtype=np.float64,
)

SMINA_AD_VOLUME = np.array(
    [
        33.510300,  # AliphaticCarbonXSHydrophobe
        33.510300,  # AliphaticCarbonXSNonHydrophobe
        33.510300,  # AromaticCarbonXSHydrophobe
        33.510300,  # AromaticCarbonXSNonHydrophobe
        22.449300,  # Nitrogen
        22.449300,  # NitrogenXSDonor
        22.449300,  # NitrogenXSDonorAcceptor
        22.449300,  # NitrogenXSAcceptor
        17.157300,  # Oxygen
        17.157300,  # OxygenXSDonor
        17.157300,  # OxygenXSDonorAcceptor
        17.157300,  # OxygenXSAcceptor
        33.510300,  # Sulfur
        33.510300,  # SulfurAcceptor
        38.792400,  # Phosphorus
        15.448000,  # Fluorine
        35.823500,  # Chlorine
        42.566100,  # Bromine
        55.058500,  # Iodine
        1.560000,  # Magnesium
        2.140000,  # Manganese
        1.700000,  # Zinc
        2.770000,  # Calcium
        1.840000,  # Iron
        22.449300,  # GenericMetal
        12.052000,  # Boron
    ],
    dtype=np.float64,
)

SMINA_COVALENT_RADIUS = np.array(
    [
        0.770000,  # AliphaticCarbonXSHydrophobe
        0.770000,  # AliphaticCarbonXSNonHydrophobe
        0.770000,  # AromaticCarbonXSHydrophobe
        0.770000,  # AromaticCarbonXSNonHydrophobe
        0.750000,  # Nitrogen
        0.750000,  # NitrogenXSDonor
        0.750000,  # NitrogenXSDonorAcceptor
        0.750000,  # NitrogenXSAcceptor
        0.730000,  # Oxygen
        0.730000,  # OxygenXSDonor
        0.730000,  # OxygenXSDonorAcceptor
        0.730000,  # OxygenXSAcceptor
        1.020000,  # Sulfur
        1.020000,  # SulfurAcceptor
        1.060000,  # Phosphorus
        0.710000,  # Fluorine
        0.990000,  # Chlorine
        1.140000,  # Bromine
        1.330000,  # Iodine
        1.300000,  # Magnesium
        1.390000,  # Manganese
        1.310000,  # Zinc
        1.740000,  # Calcium
        1.250000,  # Iron
        1.750000,  # GenericMetal
        0.900000,  # Boron
    ],
    dtype=np.float64,
)

SMINA_XS_RADIUS = np.array(
    [
        1.900000,  # AliphaticCarbonXSHydrophobe
        1.900000,  # AliphaticCarbonXSNonHydrophobe
        1.900000,  # AromaticCarbonXSHydrophobe
        1.900000,  # AromaticCarbonXSNonHydrophobe
        1.800000,  # Nitrogen
        1.800000,  # NitrogenXSDonor
        1.800000,  # NitrogenXSDonorAcceptor
        1.800000,  # NitrogenXSAcceptor
        1.700000,  # Oxygen
        1.700000,  # OxygenXSDonor
        1.700000,  # OxygenXSDonorAcceptor
        1.700000,  # OxygenXSAcceptor
        2.000000,  # Sulfur
        2.000000,  # SulfurAcceptor
        2.100000,  # Phosphorus
        1.500000,  # Fluorine
        1.800000,  # Chlorine
        2.000000,  # Bromine
        2.200000,  # Iodine
        1.200000,  # Magnesium
        1.200000,  # Manganese
        1.200000,  # Zinc
        1.200000,  # Calcium
        1.200000,  # Iron
        1.200000,  # GenericMetal
        1.920000,  # Boron
    ],
    dtype=np.float64,
)

SMINA_XS_HYDROPHOBE = np.array(
    [
        True,   # AliphaticCarbonXSHydrophobe
        False,  # AliphaticCarbonXSNonHydrophobe
        True,   # AromaticCarbonXSHydrophobe
        False,  # AromaticCarbonXSNonHydrophobe
        False,  # Nitrogen
        False,  # NitrogenXSDonor
        False,  # NitrogenXSDonorAcceptor
        False,  # NitrogenXSAcceptor
        False,  # Oxygen
        False,  # OxygenXSDonor
        False,  # OxygenXSDonorAcceptor
        False,  # OxygenXSAcceptor
        False,  # Sulfur
        False,  # SulfurAcceptor
        False,  # Phosphorus
        True,   # Fluorine
        True,   # Chlorine
        True,   # Bromine
        True,   # Iodine
        False,  # Magnesium
        False,  # Manganese
        False,  # Zinc
        False,  # Calcium
        False,  # Iron
        False,  # GenericMetal
        True,   # Boron
    ],
    dtype=bool,
)

SMINA_XS_DONOR = np.array(
    [
        False,  # AliphaticCarbonXSHydrophobe
        False,  # AliphaticCarbonXSNonHydrophobe
        False,  # AromaticCarbonXSHydrophobe
        False,  # AromaticCarbonXSNonHydrophobe
        False,  # Nitrogen
        True,   # NitrogenXSDonor
        True,   # NitrogenXSDonorAcceptor
        False,  # NitrogenXSAcceptor
        False,  # Oxygen
        True,   # OxygenXSDonor
        True,   # OxygenXSDonorAcceptor
        False,  # OxygenXSAcceptor
        False,  # Sulfur
        False,  # SulfurAcceptor
        False,  # Phosphorus
        False,  # Fluorine
        False,  # Chlorine
        False,  # Bromine
        False,  # Iodine
        True,   # Magnesium
        True,   # Manganese
        True,   # Zinc
        True,   # Calcium
        True,   # Iron
        True,   # GenericMetal
        False,  # Boron
    ],
    dtype=bool,
)

SMINA_XS_ACCEPTOR = np.array(
    [
        False,  # AliphaticCarbonXSHydrophobe
        False,  # AliphaticCarbonXSNonHydrophobe
        False,  # AromaticCarbonXSHydrophobe
        False,  # AromaticCarbonXSNonHydrophobe
        False,  # Nitrogen
        False,  # NitrogenXSDonor
        True,   # NitrogenXSDonorAcceptor
        True,   # NitrogenXSAcceptor
        False,  # Oxygen
        False,  # OxygenXSDonor
        True,   # OxygenXSDonorAcceptor
        True,   # OxygenXSAcceptor
        False,  # Sulfur
        False,  # SulfurAcceptor
        False,  # Phosphorus
        False,  # Fluorine
        False,  # Chlorine
        False,  # Bromine
        False,  # Iodine
        False,  # Magnesium
        False,  # Manganese
        False,  # Zinc
        False,  # Calcium
        False,  # Iron
        False,  # GenericMetal
        False,  # Boron
    ],
    dtype=bool,
)

SMINA_AD_HETEROATOM = np.array(
    [
        False,  # AliphaticCarbonXSHydrophobe
        False,  # AliphaticCarbonXSNonHydrophobe
        False,  # AromaticCarbonXSHydrophobe
        False,  # AromaticCarbonXSNonHydrophobe
        True,   # Nitrogen
        True,   # NitrogenXSDonor
        True,   # NitrogenXSDonorAcceptor
        True,   # NitrogenXSAcceptor
        True,   # Oxygen
        True,   # OxygenXSDonor
        True,   # OxygenXSDonorAcceptor
        True,   # OxygenXSAcceptor
        True,   # Sulfur
        True,   # SulfurAcceptor
        True,   # Phosphorus
        True,   # Fluorine
        True,   # Chlorine
        True,   # Bromine
        True,   # Iodine
        True,   # Magnesium
        True,   # Manganese
        True,   # Zinc
        True,   # Calcium
        True,   # Iron
        True,   # GenericMetal
        False,  # Boron
    ],
    dtype=bool,
)


def smina_is_hydrophobic(smina_type: int) -> bool:
    """
    Check whether a unified SMINA heavy-atom type is hydrophobic.

    :param smina_type: int
        SMINA heavy-atom type index (``0..SMINA_TYPE_SIZE-1``).
    :return: bool
        True if ``smina_type`` is in bounds and hydrophobic under SMINA's default taxonomy.
    """
    return 0 <= smina_type < SMINA_TYPE_SIZE and bool(SMINA_XS_HYDROPHOBE[smina_type])


def smina_is_donor(smina_type: int) -> bool:
    """
    Check whether a unified SMINA heavy-atom type is an H-bond donor.

    :param smina_type: int
        SMINA heavy-atom type index (``0..SMINA_TYPE_SIZE-1``).
    :return: bool
        True if ``smina_type`` is in bounds and a heavy-atom H-bond donor.
    """
    return 0 <= smina_type < SMINA_TYPE_SIZE and bool(SMINA_XS_DONOR[smina_type])


def smina_is_acceptor(smina_type: int) -> bool:
    """
    Check whether a unified SMINA heavy-atom type is an H-bond acceptor.

    :param smina_type: int
        SMINA heavy-atom type index (``0..SMINA_TYPE_SIZE-1``).
    :return: bool
        True if ``smina_type`` is in bounds and a heavy-atom H-bond acceptor.
    """
    return 0 <= smina_type < SMINA_TYPE_SIZE and bool(SMINA_XS_ACCEPTOR[smina_type])


def smina_h_bond_possible(t1: int, t2: int) -> bool:
    """
    Check whether two SMINA heavy-atom types form an H-bond donor-acceptor pair.

    :param t1: int
        First SMINA heavy-atom type index.
    :param t2: int
        Second SMINA heavy-atom type index.
    :return: bool
        True if one type is a SMINA donor and the other is a SMINA acceptor.
    """
    return (smina_is_donor(t1) and smina_is_acceptor(t2)) or (
        smina_is_donor(t2) and smina_is_acceptor(t1)
    )


@dataclass(frozen=True)
class AtomTaxonomy:
    """Atom-type physical property table for a scoring taxonomy (``"xs19"`` or ``"smina"``)."""

    name: str
    num_types: int
    type_names: tuple[str, ...]
    vdw_radii: np.ndarray
    is_hydrophobic: np.ndarray
    is_donor: np.ndarray
    is_acceptor: np.ndarray
    ad_radius: np.ndarray | None = None
    ad_depth: np.ndarray | None = None
    ad_solvation: np.ndarray | None = None
    ad_volume: np.ndarray | None = None
    covalent_radius: np.ndarray | None = None
    ad_heteroatom: np.ndarray | None = None

    def h_bond_possible(self, t1: int, t2: int) -> bool:
        """
        Check whether two atom types in this taxonomy form an H-bond donor-acceptor pair.

        :param t1: int
            First atom type index in ``[0, self.num_types)``.
        :param t2: int
            Second atom type index in ``[0, self.num_types)``.
        :return: bool
            True if one type is a donor and the other is an acceptor.
        """
        return bool(
            (self.is_donor[t1] and self.is_acceptor[t2])
            or (self.is_donor[t2] and self.is_acceptor[t1])
        )


XS19_TAXONOMY = AtomTaxonomy(
    name="xs19",
    num_types=XS_TYPE_SIZE,
    type_names=XS_TYPE_NAMES,
    vdw_radii=XS_VDW_RADII,
    is_hydrophobic=np.array([xs_is_hydrophobic(t) for t in range(XS_TYPE_SIZE)], dtype=bool),
    is_donor=np.array([xs_is_donor(t) for t in range(XS_TYPE_SIZE)], dtype=bool),
    is_acceptor=np.array([xs_is_acceptor(t) for t in range(XS_TYPE_SIZE)], dtype=bool),
)

XS19_VINARDO_TAXONOMY = AtomTaxonomy(
    name="xs19_vinardo",
    num_types=XS_TYPE_SIZE,
    type_names=XS_TYPE_NAMES,
    vdw_radii=XS_VINARDO_VDW_RADII,
    is_hydrophobic=XS19_TAXONOMY.is_hydrophobic,
    is_donor=XS19_TAXONOMY.is_donor,
    is_acceptor=XS19_TAXONOMY.is_acceptor,
)

SMINA_TAXONOMY = AtomTaxonomy(
    name="smina",
    num_types=SMINA_TYPE_SIZE,
    type_names=SMINA_TYPE_NAMES,
    vdw_radii=SMINA_XS_RADIUS,
    is_hydrophobic=SMINA_XS_HYDROPHOBE,
    is_donor=SMINA_XS_DONOR,
    is_acceptor=SMINA_XS_ACCEPTOR,
    ad_radius=SMINA_AD_RADIUS,
    ad_depth=SMINA_AD_DEPTH,
    ad_solvation=SMINA_AD_SOLVATION,
    ad_volume=SMINA_AD_VOLUME,
    covalent_radius=SMINA_COVALENT_RADIUS,
    ad_heteroatom=SMINA_AD_HETEROATOM,
)

ATOM_TAXONOMIES: dict[str, AtomTaxonomy] = {
    "xs19": XS19_TAXONOMY,
    "smina": SMINA_TAXONOMY,
}


def get_atom_taxonomy(name: str) -> AtomTaxonomy:
    """
    Look up an ``AtomTaxonomy`` table by canonical name.

    :param name: str
        Taxonomy identifier (``"xs19"`` or ``"smina"``, case-insensitive).
    :return: AtomTaxonomy
        Physical atom-property table for the requested taxonomy.
    """
    key = name.strip().lower()
    if key not in ATOM_TAXONOMIES:
        raise ValueError(
            f"Unsupported atom taxonomy {name!r}; expected one of {sorted(ATOM_TAXONOMIES)}."
        )
    return ATOM_TAXONOMIES[key]


def assign_smina_types(
    ad_types: np.ndarray,
    non_ad_metals: np.ndarray,
    adjacency: list[list[int]],
    ad_labels: Sequence[str] | None = None,
) -> np.ndarray:
    """
    Assign unified SMINA heavy-atom types from AD4 types and covalent neighbors.

    Clean-room implementation of the SMINA/GNINA typing rules (Koes et al., JCIM 2013;
    Huey et al., JCC 2007):
    - ``H``, ``HD``, ``W``, ``G0..G3``, and unsupported ``At`` -> ``SMINA_TYPE_IGNORE`` (-1)
    - ``C`` / ``CG0..CG3`` -> ``AliphaticCarbonXSNonHydrophobe`` if bonded to a heteroatom,
      else ``AliphaticCarbonXSHydrophobe``
    - ``A`` -> ``AromaticCarbonXSNonHydrophobe`` if bonded to a heteroatom,
      else ``AromaticCarbonXSHydrophobe``
    - ``N`` -> ``NitrogenXSDonor`` if bonded to ``HD``, else ``Nitrogen``
    - ``NA`` -> ``NitrogenXSDonorAcceptor`` if bonded to ``HD``, else ``NitrogenXSAcceptor``
    - ``O`` -> ``OxygenXSDonor`` if bonded to ``HD``, else ``Oxygen``
    - ``OA`` -> ``OxygenXSDonorAcceptor`` if bonded to ``HD``, else ``OxygenXSAcceptor``
    - ``S`` (including ``Se`` equivalence) -> ``Sulfur``; ``SA`` -> ``SulfurAcceptor``
    - ``P``, ``F``, ``Cl``, ``Br``, ``I`` -> element-specific SMINA types
    - ``Mg``, ``Mn``, ``Zn``, ``Ca``, ``Fe`` -> element-specific metal types
    - ``Si`` and non-AD metals -> ``GenericMetal``
    - ``B`` (when ``ad_labels`` is supplied) -> ``Boron`` (non-heteroatom)

    :param ad_types: np.ndarray
        Integer AutoDock4 atom type indices of shape ``(N,)``.
    :param non_ad_metals: np.ndarray
        Boolean mask of shape ``(N,)`` indicating non-AD metal atoms.
    :param adjacency: list[list[int]]
        Undirected covalent bond adjacency list of length ``N``.
    :param ad_labels: Sequence[str] or None
        Optional raw PDBQT AD4 type labels of length ``N`` used to identify Boron
        (``"B"``) atoms (default: None).
    :return: np.ndarray
        ``(N,)`` ``int32`` array of SMINA heavy-atom type indices
        (``SMINA_TYPE_IGNORE`` for ignored atoms).
    """
    n = len(ad_types)
    if ad_labels is not None and len(ad_labels) != n:
        raise ValueError(f"ad_labels length ({len(ad_labels)}) must match ad_types ({n}).")

    # Pass 1: assign base SMINA heavy-atom type for every atom (before neighbor adjustment)
    base = np.full(n, SMINA_TYPE_IGNORE, dtype=np.int32)
    for i in range(n):
        if non_ad_metals[i]:
            base[i] = SMINA_TYPE_GenericMetal
            continue

        if ad_labels is not None and ad_labels[i].strip().upper() == "B":
            base[i] = SMINA_TYPE_Boron
            continue

        ad = int(ad_types[i])
        if ad in (
            AD_TYPE_H,
            AD_TYPE_HD,
            AD_TYPE_W,
            AD_TYPE_G0,
            AD_TYPE_G1,
            AD_TYPE_G2,
            AD_TYPE_G3,
            AD_TYPE_At,
        ):
            base[i] = SMINA_TYPE_IGNORE
        elif ad in (AD_TYPE_C, AD_TYPE_CG0, AD_TYPE_CG1, AD_TYPE_CG2, AD_TYPE_CG3):
            base[i] = SMINA_TYPE_AliphaticCarbonXSHydrophobe
        elif ad == AD_TYPE_A:
            base[i] = SMINA_TYPE_AromaticCarbonXSHydrophobe
        elif ad == AD_TYPE_N:
            base[i] = SMINA_TYPE_Nitrogen
        elif ad == AD_TYPE_NA:
            base[i] = SMINA_TYPE_NitrogenXSAcceptor
        elif ad == AD_TYPE_O:
            base[i] = SMINA_TYPE_Oxygen
        elif ad == AD_TYPE_OA:
            base[i] = SMINA_TYPE_OxygenXSAcceptor
        elif ad == AD_TYPE_S:
            base[i] = SMINA_TYPE_Sulfur
        elif ad == AD_TYPE_SA:
            base[i] = SMINA_TYPE_SulfurAcceptor
        elif ad == AD_TYPE_P:
            base[i] = SMINA_TYPE_Phosphorus
        elif ad == AD_TYPE_F:
            base[i] = SMINA_TYPE_Fluorine
        elif ad == AD_TYPE_Cl:
            base[i] = SMINA_TYPE_Chlorine
        elif ad == AD_TYPE_Br:
            base[i] = SMINA_TYPE_Bromine
        elif ad == AD_TYPE_I:
            base[i] = SMINA_TYPE_Iodine
        elif ad == AD_TYPE_Mg:
            base[i] = SMINA_TYPE_Magnesium
        elif ad == AD_TYPE_Mn:
            base[i] = SMINA_TYPE_Manganese
        elif ad == AD_TYPE_Zn:
            base[i] = SMINA_TYPE_Zinc
        elif ad == AD_TYPE_Ca:
            base[i] = SMINA_TYPE_Calcium
        elif ad == AD_TYPE_Fe:
            base[i] = SMINA_TYPE_Iron
        elif ad == AD_TYPE_Si:
            base[i] = SMINA_TYPE_GenericMetal
        else:
            base[i] = SMINA_TYPE_IGNORE

    # Pass 2: adjust C/A hydrophobicity (heteroatom neighbor) and N/NA/O/OA donor state (HD neighbor)
    smina = base.copy()
    for i in range(n):
        t = int(base[i])
        if t < 0:
            continue
        nbrs = adjacency[i]
        if t == SMINA_TYPE_AliphaticCarbonXSHydrophobe:
            has_hetero = any(
                int(base[j]) >= 0 and bool(SMINA_AD_HETEROATOM[int(base[j])]) for j in nbrs
            )
            smina[i] = (
                SMINA_TYPE_AliphaticCarbonXSNonHydrophobe
                if has_hetero
                else SMINA_TYPE_AliphaticCarbonXSHydrophobe
            )
        elif t == SMINA_TYPE_AromaticCarbonXSHydrophobe:
            has_hetero = any(
                int(base[j]) >= 0 and bool(SMINA_AD_HETEROATOM[int(base[j])]) for j in nbrs
            )
            smina[i] = (
                SMINA_TYPE_AromaticCarbonXSNonHydrophobe
                if has_hetero
                else SMINA_TYPE_AromaticCarbonXSHydrophobe
            )
        elif t == SMINA_TYPE_Nitrogen:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            smina[i] = SMINA_TYPE_NitrogenXSDonor if has_hd else SMINA_TYPE_Nitrogen
        elif t == SMINA_TYPE_NitrogenXSAcceptor:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            smina[i] = (
                SMINA_TYPE_NitrogenXSDonorAcceptor if has_hd else SMINA_TYPE_NitrogenXSAcceptor
            )
        elif t == SMINA_TYPE_Oxygen:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            smina[i] = SMINA_TYPE_OxygenXSDonor if has_hd else SMINA_TYPE_Oxygen
        elif t == SMINA_TYPE_OxygenXSAcceptor:
            has_hd = any(int(ad_types[j]) == AD_TYPE_HD for j in nbrs)
            smina[i] = (
                SMINA_TYPE_OxygenXSDonorAcceptor if has_hd else SMINA_TYPE_OxygenXSAcceptor
            )

    return smina
