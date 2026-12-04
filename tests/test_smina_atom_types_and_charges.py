"""Unit tests for SMINA unified atom typing, PDBQT column 69..76 charge parsing, and taxonomy slicing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vina_metal.atom_types import (
    AD_TYPE_A,
    AD_TYPE_C,
    AD_TYPE_F,
    AD_TYPE_G0,
    AD_TYPE_H,
    AD_TYPE_HD,
    AD_TYPE_I,
    AD_TYPE_N,
    AD_TYPE_NA,
    AD_TYPE_O,
    AD_TYPE_OA,
    AD_TYPE_P,
    AD_TYPE_S,
    AD_TYPE_SA,
    AD_TYPE_W,
    SMINA_AD_DEPTH,
    SMINA_AD_HETEROATOM,
    SMINA_AD_NAMES,
    SMINA_AD_RADIUS,
    SMINA_AD_SOLVATION,
    SMINA_AD_VOLUME,
    SMINA_COVALENT_RADIUS,
    SMINA_TAXONOMY,
    SMINA_TYPE_IGNORE,
    SMINA_TYPE_NAMES,
    SMINA_TYPE_SIZE,
    SMINA_XS_ACCEPTOR,
    SMINA_XS_DONOR,
    SMINA_XS_HYDROPHOBE,
    SMINA_XS_RADIUS,
    XS19_TAXONOMY,
    XS_TYPE_IGNORE,
    XS_TYPE_SIZE,
    AD_TYPE_At,
    AD_TYPE_Br,
    AD_TYPE_Ca,
    AD_TYPE_Cl,
    AD_TYPE_Fe,
    AD_TYPE_Mg,
    AD_TYPE_Mn,
    AD_TYPE_Si,
    AD_TYPE_Zn,
    SMINA_TYPE_AliphaticCarbonXSHydrophobe,
    SMINA_TYPE_AliphaticCarbonXSNonHydrophobe,
    SMINA_TYPE_AromaticCarbonXSHydrophobe,
    SMINA_TYPE_AromaticCarbonXSNonHydrophobe,
    SMINA_TYPE_Boron,
    SMINA_TYPE_Bromine,
    SMINA_TYPE_Calcium,
    SMINA_TYPE_Chlorine,
    SMINA_TYPE_Fluorine,
    SMINA_TYPE_GenericMetal,
    SMINA_TYPE_Iodine,
    SMINA_TYPE_Iron,
    SMINA_TYPE_Magnesium,
    SMINA_TYPE_Manganese,
    SMINA_TYPE_Nitrogen,
    SMINA_TYPE_NitrogenXSAcceptor,
    SMINA_TYPE_NitrogenXSDonor,
    SMINA_TYPE_NitrogenXSDonorAcceptor,
    SMINA_TYPE_Oxygen,
    SMINA_TYPE_OxygenXSAcceptor,
    SMINA_TYPE_OxygenXSDonor,
    SMINA_TYPE_OxygenXSDonorAcceptor,
    SMINA_TYPE_Phosphorus,
    SMINA_TYPE_Sulfur,
    SMINA_TYPE_SulfurAcceptor,
    SMINA_TYPE_Zinc,
    XS_TYPE_At,
    XS_TYPE_Si,
    assign_smina_types,
    assign_xs_types,
    get_atom_taxonomy,
    smina_h_bond_possible,
    smina_is_acceptor,
    smina_is_donor,
    smina_is_hydrophobic,
    triangular_pair_index,
)
from vina_metal.pdbqt import (
    _parse_atom_line,
    parse_ligand_pdbqt,
    parse_receptor_pdbqt,
)
from vina_metal.prep import prep_receptor, prep_sdf_ligand

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "tutorial" / "dataset"
RECEPTOR_PDB = DATASET_DIR / "6t41_NoLig.pdb"
LIGAND_SDF = DATASET_DIR / "6t41_ligand.sdf"


def _fmt_pdbqt_atom(
    serial: int,
    name: str,
    x: float,
    y: float,
    z: float,
    charge: float | str | None,
    ad_type: str,
    resname: str = "LIG",
    chain: str = "A",
    resseq: int = 1,
    occ: float = 1.0,
    bfac: float = 0.0,
) -> str:
    """Format a standard fixed-width PDBQT ATOM line (charge in 1-indexed cols 69..76)."""
    if charge is None:
        q_str = " " * 8
    elif isinstance(charge, str):
        q_str = f"{charge:>8s}"[:8]
    else:
        q_str = f"{charge:+8.3f}"
    # Columns: 1-6 ATOM, 7-11 serial, 13-16 name, 18-20 resname, 22 chain, 23-26 resseq,
    # 31-38 x, 39-46 y, 47-54 z, 55-60 occ, 61-66 bfac, 67-68 blank, 69-76 charge, 77 blank, 78-79+ type
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:<3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occ:6.2f}{bfac:6.2f}  {q_str} {ad_type:<2s}"
    )


def test_smina_constants_and_taxonomy_integrity() -> None:
    assert XS_TYPE_SIZE == 19
    assert SMINA_TYPE_SIZE == 26
    assert len(SMINA_TYPE_NAMES) == SMINA_TYPE_SIZE
    assert len(SMINA_AD_NAMES) == SMINA_TYPE_SIZE

    for arr in (
        SMINA_AD_RADIUS,
        SMINA_AD_DEPTH,
        SMINA_AD_SOLVATION,
        SMINA_AD_VOLUME,
        SMINA_COVALENT_RADIUS,
        SMINA_XS_RADIUS,
    ):
        assert arr.shape == (SMINA_TYPE_SIZE,)
        assert arr.dtype == np.float64
        assert np.all(np.isfinite(arr))

    for arr in (SMINA_XS_HYDROPHOBE, SMINA_XS_DONOR, SMINA_XS_ACCEPTOR, SMINA_AD_HETEROATOM):
        assert arr.shape == (SMINA_TYPE_SIZE,)
        assert arr.dtype == bool

    # Spot-check verified physical parameters (Koes et al. 2013; Huey et al. 2007)
    assert SMINA_AD_SOLVATION[SMINA_TYPE_AliphaticCarbonXSHydrophobe] == pytest.approx(-0.001430)
    assert SMINA_AD_SOLVATION[SMINA_TYPE_AromaticCarbonXSHydrophobe] == pytest.approx(-0.000520)
    assert SMINA_AD_VOLUME[SMINA_TYPE_AliphaticCarbonXSHydrophobe] == pytest.approx(33.510300)
    assert SMINA_AD_VOLUME[SMINA_TYPE_Nitrogen] == pytest.approx(22.449300)
    assert SMINA_AD_VOLUME[SMINA_TYPE_Oxygen] == pytest.approx(17.157300)
    assert SMINA_XS_RADIUS[SMINA_TYPE_AliphaticCarbonXSHydrophobe] == pytest.approx(1.90)
    assert SMINA_XS_RADIUS[SMINA_TYPE_NitrogenXSDonor] == pytest.approx(1.80)
    assert SMINA_XS_RADIUS[SMINA_TYPE_OxygenXSAcceptor] == pytest.approx(1.70)
    assert SMINA_AD_RADIUS[SMINA_TYPE_Boron] == pytest.approx(2.04)
    assert SMINA_AD_VOLUME[SMINA_TYPE_Boron] == pytest.approx(12.052)
    assert SMINA_XS_RADIUS[SMINA_TYPE_Boron] == pytest.approx(1.92)
    assert bool(SMINA_XS_HYDROPHOBE[SMINA_TYPE_Boron]) is True
    assert bool(SMINA_AD_HETEROATOM[SMINA_TYPE_Boron]) is False

    # Predicate helpers and taxonomy registry
    assert smina_is_hydrophobic(SMINA_TYPE_AromaticCarbonXSHydrophobe)
    assert not smina_is_hydrophobic(SMINA_TYPE_AromaticCarbonXSNonHydrophobe)
    assert smina_is_donor(SMINA_TYPE_Zinc)
    assert smina_is_acceptor(SMINA_TYPE_OxygenXSAcceptor)
    assert smina_h_bond_possible(SMINA_TYPE_NitrogenXSDonor, SMINA_TYPE_OxygenXSAcceptor)
    assert smina_h_bond_possible(SMINA_TYPE_Zinc, SMINA_TYPE_NitrogenXSAcceptor)
    assert not smina_h_bond_possible(SMINA_TYPE_Nitrogen, SMINA_TYPE_Oxygen)
    assert not smina_is_donor(SMINA_TYPE_IGNORE)

    assert get_atom_taxonomy("xs19") is XS19_TAXONOMY
    assert get_atom_taxonomy("SMINA") is SMINA_TAXONOMY
    assert SMINA_TAXONOMY.h_bond_possible(
        SMINA_TYPE_OxygenXSDonorAcceptor, SMINA_TYPE_NitrogenXSAcceptor
    )
    with pytest.raises(ValueError, match="Unsupported atom taxonomy"):
        get_atom_taxonomy("unknown_tax")


def test_parse_pdbqt_charge_columns_69_to_76_and_fallbacks() -> None:
    # Standard positive, negative, and zero charges in 1-indexed cols 69..76 (line[68:76])
    rec_pos = _parse_atom_line(_fmt_pdbqt_atom(1, "C1", 1.0, 2.0, 3.0, +0.274, "C"))
    rec_neg = _parse_atom_line(_fmt_pdbqt_atom(2, "O1", 2.0, 2.0, 3.0, -0.558, "OA"))
    rec_zero = _parse_atom_line(_fmt_pdbqt_atom(3, "C2", 3.0, 2.0, 3.0, 0.000, "A"))
    assert rec_pos.charge == pytest.approx(0.274)
    assert rec_neg.charge == pytest.approx(-0.558)
    assert rec_zero.charge == pytest.approx(0.0)

    # Full 8-character charge spanning cols 69..76 (would be truncated if using line[70:76]!)
    line_8char_neg = _fmt_pdbqt_atom(4, "O2", 1.0, 2.0, 3.0, "-10.1234", "OA")
    assert line_8char_neg[68:76] == "-10.1234"
    assert _parse_atom_line(line_8char_neg).charge == pytest.approx(-10.1234)

    line_8char_pos = _fmt_pdbqt_atom(5, "N1", 1.0, 2.0, 3.0, "+12.3456", "N")
    assert line_8char_pos[68:76] == "+12.3456"
    assert _parse_atom_line(line_8char_pos).charge == pytest.approx(12.3456)

    # Fixed-width uncharged PDBQT with non-zero B-factor: must return 0.0, NEVER B-factor!
    line_blank_q = _fmt_pdbqt_atom(6, "CA", 1.0, 2.0, 3.0, None, "C", occ=1.0, bfac=25.40)
    assert line_blank_q[68:76].strip() == ""
    assert _parse_atom_line(line_blank_q).charge == pytest.approx(0.0)

    # Truncated short line without charge field (only occ, bfac, type) -> 0.0
    line_trunc = "ATOM      7  CA  ALA A   1       1.000   2.000   3.000  1.00 25.40 C"
    rec_trunc = _parse_atom_line(line_trunc)
    assert rec_trunc.ad_label == "C"
    assert rec_trunc.charge == pytest.approx(0.0)

    # Non-fixed-width short line with 4 tail fields (occ, bfac, charge, type) -> fallback token[-2]
    line_compact = "ATOM      8  O1  LIG A   1       1.000   2.000   3.000 1.00 0.00 -0.345 OA"
    assert len(line_compact) < 76
    rec_compact = _parse_atom_line(line_compact)
    assert rec_compact.ad_label == "OA"
    assert rec_compact.charge == pytest.approx(-0.345)

    # Non-numeric text in charge column -> gracefully defaults to 0.0 without raising
    line_bad_q = _fmt_pdbqt_atom(9, "C3", 1.0, 2.0, 3.0, "   N/A  ", "C")
    assert _parse_atom_line(line_bad_q).charge == pytest.approx(0.0)


def test_assign_smina_types_all_rules_and_edge_cases() -> None:
    # Build synthetic atoms and explicit adjacency graph covering every typing branch:
    #  0: C (bonded only to C[1]) -> AliphaticCarbonXSHydrophobe
    #  1: C (bonded to C[0] and O[6]) -> AliphaticCarbonXSNonHydrophobe
    #  2: A (bonded only to A[3]) -> AromaticCarbonXSHydrophobe
    #  3: A (bonded to A[2] and N[4]) -> AromaticCarbonXSNonHydrophobe
    #  4: N (bonded to A[3] and H[20], NO HD) -> Nitrogen (non-polar H must NOT make donor)
    #  5: N (bonded to HD[21]) -> NitrogenXSDonor
    #  6: O (bonded to C[1]) -> Oxygen
    #  7: O (bonded to HD[22]) -> OxygenXSDonor
    #  8: NA (no HD) -> NitrogenXSAcceptor
    #  9: NA (bonded to HD[23]) -> NitrogenXSDonorAcceptor
    # 10: OA (no HD) -> OxygenXSAcceptor
    # 11: OA (bonded to HD[24]) -> OxygenXSDonorAcceptor
    # 12: S -> Sulfur
    # 13: SA -> SulfurAcceptor
    # 14: P -> Phosphorus
    # 15: F -> Fluorine
    # 16: Cl -> Chlorine
    # 17: Br -> Bromine
    # 18: I -> Iodine
    # 19: Mg -> Magnesium
    # 20: H -> IGNORE (-1)
    # 21..24: HD -> IGNORE (-1)
    # 25: Mn, 26: Zn, 27: Ca, 28: Fe -> individual metals
    # 29: non-AD metal (Cu) -> GenericMetal
    # 30: Si -> GenericMetal
    # 31: At -> IGNORE (-1) in SMINA (active in XS19)
    # 32: B (ad_type=AD_TYPE_C, ad_label="B") -> Boron (non-heteroatom)
    # 33: C bonded ONLY to B[32] -> stays AliphaticCarbonXSHydrophobe (Boron is not heteroatom)
    # 34: W -> IGNORE (-1), 35: G0 -> IGNORE (-1)
    ad_types = np.array(
        [
            AD_TYPE_C, AD_TYPE_C, AD_TYPE_A, AD_TYPE_A,
            AD_TYPE_N, AD_TYPE_N, AD_TYPE_O, AD_TYPE_O,
            AD_TYPE_NA, AD_TYPE_NA, AD_TYPE_OA, AD_TYPE_OA,
            AD_TYPE_S, AD_TYPE_SA, AD_TYPE_P,
            AD_TYPE_F, AD_TYPE_Cl, AD_TYPE_Br, AD_TYPE_I,
            AD_TYPE_Mg, AD_TYPE_H, AD_TYPE_HD, AD_TYPE_HD, AD_TYPE_HD, AD_TYPE_HD,
            AD_TYPE_Mn, AD_TYPE_Zn, AD_TYPE_Ca, AD_TYPE_Fe,
            AD_TYPE_C,  # index 29 is non-AD metal Cu
            AD_TYPE_Si, AD_TYPE_At, AD_TYPE_C, AD_TYPE_C, AD_TYPE_W, AD_TYPE_G0,
        ],
        dtype=np.int32,
    )
    non_ad_metals = np.zeros(len(ad_types), dtype=bool)
    non_ad_metals[29] = True

    ad_labels = [
        "C", "C", "A", "A",
        "N", "N", "O", "O",
        "NA", "NA", "OA", "OA",
        "S", "SA", "P",
        "F", "Cl", "Br", "I",
        "Mg", "H", "HD", "HD", "HD", "HD",
        "Mn", "Zn", "Ca", "Fe",
        "Cu", "Si", "At", "B", "C", "W", "G0",
    ]
    adj: list[list[int]] = [[] for _ in range(len(ad_types))]
    for a, b in [(0, 1), (1, 6), (2, 3), (3, 4), (4, 20), (5, 21), (7, 22), (9, 23), (11, 24), (32, 33)]:
        adj[a].append(b)
        adj[b].append(a)

    smina = assign_smina_types(ad_types, non_ad_metals, adj, ad_labels=ad_labels)
    xs = assign_xs_types(ad_types, non_ad_metals, adj)

    assert smina[0] == SMINA_TYPE_AliphaticCarbonXSHydrophobe
    assert smina[1] == SMINA_TYPE_AliphaticCarbonXSNonHydrophobe
    assert smina[2] == SMINA_TYPE_AromaticCarbonXSHydrophobe
    assert smina[3] == SMINA_TYPE_AromaticCarbonXSNonHydrophobe
    assert smina[4] == SMINA_TYPE_Nitrogen
    assert smina[5] == SMINA_TYPE_NitrogenXSDonor
    assert smina[6] == SMINA_TYPE_Oxygen
    assert smina[7] == SMINA_TYPE_OxygenXSDonor
    assert smina[8] == SMINA_TYPE_NitrogenXSAcceptor
    assert smina[9] == SMINA_TYPE_NitrogenXSDonorAcceptor
    assert smina[10] == SMINA_TYPE_OxygenXSAcceptor
    assert smina[11] == SMINA_TYPE_OxygenXSDonorAcceptor
    assert smina[12] == SMINA_TYPE_Sulfur
    assert smina[13] == SMINA_TYPE_SulfurAcceptor
    assert smina[14] == SMINA_TYPE_Phosphorus
    assert smina[15] == SMINA_TYPE_Fluorine
    assert smina[16] == SMINA_TYPE_Chlorine
    assert smina[17] == SMINA_TYPE_Bromine
    assert smina[18] == SMINA_TYPE_Iodine
    assert smina[19] == SMINA_TYPE_Magnesium
    assert smina[20] == SMINA_TYPE_IGNORE
    assert all(smina[k] == SMINA_TYPE_IGNORE for k in (21, 22, 23, 24))
    assert smina[25] == SMINA_TYPE_Manganese
    assert smina[26] == SMINA_TYPE_Zinc
    assert smina[27] == SMINA_TYPE_Calcium
    assert smina[28] == SMINA_TYPE_Iron
    assert smina[29] == SMINA_TYPE_GenericMetal
    assert smina[30] == SMINA_TYPE_GenericMetal
    assert smina[31] == SMINA_TYPE_IGNORE
    assert smina[32] == SMINA_TYPE_Boron
    assert smina[33] == SMINA_TYPE_AliphaticCarbonXSHydrophobe
    assert smina[34] == SMINA_TYPE_IGNORE
    assert smina[35] == SMINA_TYPE_IGNORE

    # Cross-check XS19 stays untouched and differs intentionally on Si/At
    assert xs[30] == XS_TYPE_Si
    assert xs[31] == XS_TYPE_At
    assert xs[20] == XS_TYPE_IGNORE


def test_receptor_model_charges_and_taxonomy_slicing() -> None:
    # Synthetic receptor containing H/HD/W/G0, Se->S, Si->GenericMetal, Cu->GenericMetal,
    # B->Boron, At (XS19-only), Zn, aromatic A, aliphatic C, and OA-HD donor/acceptor pair.
    pdbqt_lines = [
        _fmt_pdbqt_atom(1, "C1", 0.0, 0.0, 0.0, +0.100, "C"),
        _fmt_pdbqt_atom(2, "A1", 10.0, 0.0, 0.0, +0.050, "A"),
        _fmt_pdbqt_atom(3, "O1", 20.0, 0.0, 0.0, -0.450, "OA"),
        _fmt_pdbqt_atom(4, "H1", 20.96, 0.0, 0.0, +0.350, "HD"),  # bonded to O1 (0.96 A)
        _fmt_pdbqt_atom(5, "H2", 0.0, 1.09, 0.0, +0.010, "H"),    # bonded to C1
        _fmt_pdbqt_atom(6, "ZN", 30.0, 0.0, 0.0, +2.000, "Zn"),
        _fmt_pdbqt_atom(7, "CU", 40.0, 0.0, 0.0, +1.000, "Cu"),
        _fmt_pdbqt_atom(8, "SI", 50.0, 0.0, 0.0, +0.250, "Si"),
        _fmt_pdbqt_atom(9, "AT", 60.0, 0.0, 0.0, -0.111, "At"),   # active in xs19, ignored in smina
        _fmt_pdbqt_atom(10, "B1", 70.0, 0.0, 0.0, +0.333, "B"),
        _fmt_pdbqt_atom(11, "SE", 80.0, 0.0, 0.0, -0.222, "Se"),  # Se -> Sulfur
        _fmt_pdbqt_atom(12, "W1", 90.0, 0.0, 0.0, 0.000, "W"),
        _fmt_pdbqt_atom(13, "G0", 95.0, 0.0, 0.0, 0.000, "G0"),
    ]
    rec = parse_receptor_pdbqt("\n".join(pdbqt_lines), is_string=True)

    assert len(rec.all_coords) == 13
    assert len(rec.all_charges) == 13
    assert len(rec.all_smina_types) == 13

    # XS19 has 9 heavy atoms (excludes H, HD, W, G0; includes At)
    xs_coords, xs_types, xs_charges = rec.heavy_atoms_for("xs19")
    assert len(xs_coords) == 9
    assert np.array_equal(xs_coords, rec.coords)
    assert np.array_equal(xs_types, rec.xs_types)
    assert np.array_equal(xs_charges, rec.charges)
    assert XS_TYPE_At in xs_types.tolist()

    # SMINA has 8 heavy atoms (excludes H, HD, W, G0, AND At)
    sm_coords, sm_types, sm_charges = rec.heavy_atoms_for("smina")
    assert len(sm_coords) == 8
    assert np.all(sm_types >= 0)
    assert sm_coords.dtype == np.float32
    assert sm_types.dtype == np.int32
    assert sm_charges.dtype == np.float32

    # Check exact order and charges of SMINA heavy atoms: C1, A1, O1(OA+HD), ZN, CU, SI, B1, SE
    expected_types = [
        SMINA_TYPE_AliphaticCarbonXSHydrophobe,
        SMINA_TYPE_AromaticCarbonXSHydrophobe,
        SMINA_TYPE_OxygenXSDonorAcceptor,
        SMINA_TYPE_Zinc,
        SMINA_TYPE_GenericMetal,  # Cu
        SMINA_TYPE_GenericMetal,  # Si
        SMINA_TYPE_Boron,         # B
        SMINA_TYPE_Sulfur,        # Se -> S
    ]
    expected_charges = [0.100, 0.050, -0.450, 2.000, 1.000, 0.250, 0.333, -0.222]
    assert sm_types.tolist() == expected_types
    assert np.allclose(sm_charges, expected_charges, atol=1e-6)

    # Confirm explicit H/HD/W/G0/At are -1 in all_smina_types
    for idx in (3, 4, 8, 11, 12):
        assert rec.all_smina_types[idx] == SMINA_TYPE_IGNORE

    with pytest.raises(ValueError, match="Unsupported atom taxonomy"):
        rec.heavy_atoms_for("invalid")


def test_ligand_model_charges_smina_types_and_intra_pairs() -> None:
    # Flexible ligand with:
    # - ROOT: bent aromatic-aliphatic anchor A1-A2-C3 (serials 1, 2, 3) + terminal -OH branch (O8-HD9)
    # - BRANCH 3 4: C4-C5-C6 (serials 4, 5, 6) + At7 (serial 7, active in xs19 only) + B10 (serial 10)
    # Chain geometry gives non-collinear 1-5+ movable pairs between ROOT (1, 2) and BRANCH (5, 6, 7, 10)
    pdbqt = "\n".join(
        [
            "REMARK  Name = synth_smina_lig",
            "ROOT",
            _fmt_pdbqt_atom(1, "A1", 0.000, 1.400, 0.000, -0.120, "A"),
            _fmt_pdbqt_atom(2, "A2", 1.400, 1.400, 0.000, +0.080, "A"),
            _fmt_pdbqt_atom(3, "C3", 2.100, 0.000, 0.000, +0.150, "C"),
            "ENDROOT",
            "BRANCH   3   4",
            _fmt_pdbqt_atom(4, "C4", 3.600, 0.000, 0.000, +0.050, "C"),
            _fmt_pdbqt_atom(5, "C5", 4.300, 1.300, 0.000, -0.040, "C"),
            _fmt_pdbqt_atom(6, "CL1", 5.800, 1.300, 0.800, -0.180, "Cl"),
            _fmt_pdbqt_atom(7, "AT1", 4.300, 1.300, -1.900, -0.090, "At"),
            _fmt_pdbqt_atom(10, "B1", 4.300, 2.700, 0.400, +0.210, "B"),
            "ENDBRANCH   3   4",
            "BRANCH   1   8",
            _fmt_pdbqt_atom(8, "O1", -1.400, 1.400, 0.000, -0.420, "OA"),
            _fmt_pdbqt_atom(9, "HO1", -1.800, 2.250, 0.000, +0.360, "HD"),
            "ENDBRANCH   1   8",
            "TORSDOF 2",
        ]
    )

    lig = parse_ligand_pdbqt(pdbqt, is_string=True)
    assert lig.name == "synth_smina_lig"
    assert lig.num_atoms == 10
    assert lig.num_torsions == 2
    assert lig.num_heavy_torsions == 1  # BRANCH 3-4 moves >=2 heavy atoms each side; BRANCH 1-8 is terminal -OH
    assert lig.num_movable_torsions == pytest.approx(1.5)
    assert lig.num_heavy_atoms == 9  # all except HD9

    # Check charges reordered by node match exact parsed floats
    assert lig.charges.shape == (10,)
    assert lig.charges.dtype == np.float32
    expected_reordered_charges = [
        -0.120, 0.080, 0.150,  # node 0: serials 1, 2, 3
        0.050, -0.040, -0.180, -0.090, 0.210,  # node 1: serials 4, 5, 6, 7, 10
        -0.420, 0.360,  # node 2: serials 8, 9
    ]
    assert np.allclose(lig.charges, expected_reordered_charges, atol=1e-6)

    # Check SMINA types (A1 bonded to O1 -> AromaticCarbonXSNonHydrophobe; O1 bonded to HD -> OxygenXSDonorAcceptor)
    assert lig.smina_types[0] == SMINA_TYPE_AromaticCarbonXSNonHydrophobe
    assert lig.smina_types[1] == SMINA_TYPE_AromaticCarbonXSHydrophobe
    assert lig.smina_types[5] == SMINA_TYPE_Chlorine
    assert lig.smina_types[6] == SMINA_TYPE_IGNORE  # At ignored in SMINA
    assert lig.smina_types[7] == SMINA_TYPE_Boron
    assert lig.smina_types[8] == SMINA_TYPE_OxygenXSDonorAcceptor
    assert lig.smina_types[9] == SMINA_TYPE_IGNORE  # HD ignored in SMINA

    # Check intra_pairs_for("xs19") matches legacy lig.intra_pairs identically
    xs_intra = lig.intra_pairs_for("xs19")
    assert np.array_equal(xs_intra, lig.intra_pairs)
    assert len(xs_intra) > 0

    # Check intra_pairs_for("smina") excludes At (idx 6) and HD (idx 9), and uses SMINA_TYPE_SIZE pair indices
    sm_intra = lig.intra_pairs_for("smina")
    assert len(sm_intra) > 0
    assert len(sm_intra) < len(xs_intra)  # At pairs present in xs19 are filtered out for smina
    for ai, aj, pair_idx in sm_intra:
        assert ai != 6 and aj != 6  # At excluded
        assert ai != 9 and aj != 9  # HD excluded
        ti = int(lig.smina_types[ai])
        tj = int(lig.smina_types[aj])
        assert ti >= 0 and tj >= 0
        assert int(pair_idx) == triangular_pair_index(ti, tj, SMINA_TYPE_SIZE)

    # Confirm HD (idx 9) never appears in intra_atom_pairs either
    assert np.all(lig.intra_atom_pairs != 9)

    with pytest.raises(ValueError, match="Unsupported atom taxonomy"):
        lig.intra_pairs_for("bogus")


def test_real_6t41_receptor_and_ligand_smina_typing_and_charges(tmp_path: Path) -> None:
    rec_pdbqt = tmp_path / "6t41_NoLig.pdbqt"
    prep_receptor(RECEPTOR_PDB, rec_pdbqt)
    rec = parse_receptor_pdbqt(rec_pdbqt)

    sm_coords, sm_types, sm_charges = rec.heavy_atoms_for("smina")
    assert len(sm_coords) == 2855
    assert np.all(sm_types >= 0)
    assert np.any(sm_charges > 0.1) and np.any(sm_charges < -0.1)
    unique_rec_types = set(sm_types.tolist())
    assert SMINA_TYPE_AliphaticCarbonXSHydrophobe in unique_rec_types
    assert SMINA_TYPE_AromaticCarbonXSHydrophobe in unique_rec_types
    assert SMINA_TYPE_NitrogenXSDonor in unique_rec_types
    assert SMINA_TYPE_OxygenXSAcceptor in unique_rec_types

    lig_prep = prep_sdf_ligand(LIGAND_SDF)
    lig = parse_ligand_pdbqt(lig_prep.pdbqt, is_string=True, name=lig_prep.name)
    assert lig.num_heavy_atoms == 19
    assert np.any(lig.charges != 0.0)
    assert SMINA_TYPE_Chlorine in lig.active_smina_types
    assert SMINA_TYPE_AromaticCarbonXSHydrophobe in lig.active_smina_types
    sm_intra = lig.intra_pairs_for("smina")
    assert sm_intra.shape[1] == 3
    for ai, aj, _ in sm_intra:
        assert lig.smina_types[ai] >= 0 and lig.smina_types[aj] >= 0
