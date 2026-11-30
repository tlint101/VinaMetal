"""AutoDock4 (AD4) and X-Score (XS) atom typing and van der Waals radii.

Derived from AutoDock Vina (src/lib/atom_constants.h, Apache License 2.0).
"""

from __future__ import annotations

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
    """Return ``(ad_type, is_non_ad_metal)`` for a PDBQT atom-type string."""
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
    return ad == AD_TYPE_H or ad == AD_TYPE_HD


def ad_is_heteroatom(ad: int) -> bool:
    return ad not in (AD_TYPE_A, AD_TYPE_C, AD_TYPE_H, AD_TYPE_HD) and ad < AD_TYPE_SIZE


def xs_is_hydrophobic(xs: int) -> bool:
    return xs in (XS_TYPE_C_H, XS_TYPE_F_H, XS_TYPE_Cl_H, XS_TYPE_Br_H, XS_TYPE_I_H)


def xs_is_acceptor(xs: int) -> bool:
    return xs in (XS_TYPE_N_A, XS_TYPE_N_DA, XS_TYPE_O_A, XS_TYPE_O_DA)


def xs_is_donor(xs: int) -> bool:
    return xs in (XS_TYPE_N_D, XS_TYPE_N_DA, XS_TYPE_O_D, XS_TYPE_O_DA, XS_TYPE_Met_D)


def xs_h_bond_possible(t1: int, t2: int) -> bool:
    return (xs_is_donor(t1) and xs_is_acceptor(t2)) or (xs_is_donor(t2) and xs_is_acceptor(t1))


def triangular_pair_index(t1: int, t2: int, num_types: int = XS_TYPE_SIZE) -> int:
    """Symmetric upper-triangular index for atom type pair ``(t1, t2)``."""
    a, b = (t1, t2) if t1 <= t2 else (t2, t1)
    return a * num_types - (a * (a - 1)) // 2 + (b - a)


def detect_covalent_bonds(
    coords: np.ndarray,
    ad_types: np.ndarray,
    non_ad_metals: np.ndarray,
    extra_bonds: list[tuple[int, int]] | None = None,
) -> list[list[int]]:
    """Detect covalent bonds using AutoDock Vina's exact distance criterion.

    Two atoms ``i`` and ``j`` are covalently bonded if:
        ``dist(i, j) <= 1.1 * (cov_radius(i) + cov_radius(j))``
    Matches ``model::assign_bonds`` in AutoDock Vina.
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
    """Assign AutoDock Vina X-Score (``XS``) types from AD4 types + covalent neighbors.

    Exact match to ``model::assign_types`` in AutoDock Vina:
    - ``H``, ``HD`` -> ``XS_TYPE_IGNORE`` (-1)
    - ``C``, ``A`` -> ``C_P`` if covalently bonded to any heteroatom, else ``C_H``
    - ``N`` -> ``N_D`` if bonded to ``HD``, else ``N_P``
    - ``NA`` -> ``N_DA`` if bonded to ``HD``, else ``N_A``
    - ``O`` -> ``O_D`` if bonded to ``HD``, else ``O_P``
    - ``OA`` -> ``O_DA`` if bonded to ``HD``, else ``O_A``
    - ``Mg``, ``Mn``, ``Zn``, ``Ca``, ``Fe``, and non-AD metals -> ``Met_D``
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
