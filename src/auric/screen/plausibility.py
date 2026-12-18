"""Chemical eligibility rules for neutral precursors."""

from rdkit import Chem

MS_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I", "As"}

_SOFT = [
    ("acyl_halide", "[CX3](=[OX1])[F,Cl,Br,I]"),
    ("hetero_halide", "[!#6;!#1;!$([P,S]=O)][F,Cl,Br,I]"),
    ("acyclic_peroxide", "[OX2;!R;!$(O=*)][OX2;!R;!$(O=*)]"),
    ("gem_diol", "[CX4]([OX2H])[OX2H]"),
    ("acyclic_hemiketal", "[CX4;!R]([OX2H])[OX2][#6]"),
    ("acyclic_orthoester", "[CX4;!R]([OX2])([OX2])[OX2]"),
    ("acyclic_aminal", "[CX4;!R]([NX3;!$(N[C,S,P]=[O,S,N])])[NX3;!$(N[C,S,P]=[O,S,N])]"),
    ("ketene", "[CX3]=[CX2]=[OX1]"),
    ("carbodiimide", "[NX2]=[CX2]=[NX2]"),
    ("aliphatic_azo", "[CX4][NX2]=[NX2][CX4]"),
    ("tetrazene", "[#7;!a]~[#7;!a]~[#7;!a]~[#7;!a]"),
    ("cyclopropene", "[CX3;R1]1=[CX3;R1][#6;R1]1"),
    ("small_ring_allene", "[CX3]=[CX2;r3,r4,r5,r6,r7]=[CX3]"),
    ("dioxirane_like", "[OX2;r3,r4][OX2;r3,r4]"),
    ("acyclic_anhydride", "[CX3;!R](=[OX1])[OX2;!R][CX3;!R]=[OX1]"),
    ("aliphatic_thioketone", "[CX4][CX3;!a](=[SX1])[CX4]"),
    ("phosphaalkene", "[PX2]=[CX3]"),
]
SOFT = [(n, Chem.MolFromSmarts(s)) for n, s in _SOFT]
if any(pattern is None for _, pattern in SOFT):
    raise ValueError("Invalid plausibility pattern")


_ENOL = Chem.MolFromSmarts("[OX2H][CX3;!a]=[CX3;!a]")
_STABILISER = Chem.MolFromSmarts(
    "[$([CX3]=[OX1]),$([CX3]#N),$([NX3](=O)=O),$([SX4](=O)=O),a,F,Cl,Br,I,$([OX2]),$([NX3])]"
)


def _unstabilized_enol(mol) -> bool:

    stab = {a[0] for a in mol.GetSubstructMatches(_STABILISER)}
    for o, c1, c2 in mol.GetSubstructMatches(_ENOL):
        others = {n.GetIdx() for c in (c1, c2) for n in mol.GetAtomWithIdx(c).GetNeighbors()} - {
            o,
            c1,
            c2,
        }
        if not (others & stab):
            return True
    return False


def _strained_alkyne(mol) -> bool:

    ri = mol.GetRingInfo()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.TRIPLE:
            continue
        for size in range(3, 8):
            if ri.IsBondInRingOfSize(bond.GetIdx(), size):
                return True
    return False


def _antibredt(mol) -> bool:

    ri = mol.GetRingInfo()
    if ri.NumRings() < 2:
        return False
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        if not bond.IsInRing():
            continue
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            idx = atom.GetIdx()
            rings = [r for r in ri.AtomRings() if idx in r]
            if len(rings) < 2:
                continue
            if len(set(rings[0]) | set(rings[1])) <= 7:
                return True
    return False


def violations(smiles: str, molecule: Chem.Mol) -> list[str]:
    reasons = {
        "multi_component": "." in smiles,
        "net_charge": Chem.GetFormalCharge(molecule) != 0,
        "radical": any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()),
        "non_ms_element": any(atom.GetSymbol() not in MS_ELEMENTS for atom in molecule.GetAtoms()),
        "isotope_label": any(atom.GetIsotope() for atom in molecule.GetAtoms()),
        "unstabilized_enol": _unstabilized_enol(molecule),
        "anti_bredt": _antibredt(molecule),
        "strained_ring_alkyne": _strained_alkyne(molecule),
    }
    failed = [name for name, pattern in SOFT if molecule.HasSubstructMatch(pattern)]
    return sorted(failed + [name for name, fails in reasons.items() if fails])
