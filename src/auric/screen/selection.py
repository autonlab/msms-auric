"""Choose one structure per connectivity within each of ChEMBL, MINE and ChEBI."""

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from rdkit import Chem

from .chemistry import connectivity
from .sources import Record


class Choice(NamedTuple):
    components: int
    charged: bool
    smiles: str
    identifier: str


def normalize(row: Record) -> tuple[str, Choice] | None:
    mol = Chem.MolFromSmiles(row.smiles.strip()) if row.smiles.strip() else None
    if mol is None and row.inchi:
        mol = Chem.MolFromInchi(row.inchi)
    if mol is None or not mol.GetNumAtoms():
        return None
    if any(atom.GetAtomicNum() == 0 or atom.HasQuery() for atom in mol.GetAtoms()):
        return None
    choice = Choice(
        len(Chem.GetMolFrags(mol)),
        Chem.GetFormalCharge(mol) != 0,
        Chem.MolToSmiles(mol),
        row.identifier,
    )
    Chem.RemoveStereochemistry(mol)
    return connectivity(mol) or "SMI:" + Chem.MolToSmiles(mol), choice


def representatives(rows: Iterable[tuple[str, Choice] | None]) -> Iterator[Record]:
    chosen = {}
    repeated = set()
    for row in rows:
        if row is None:
            continue
        key, choice = row
        if key in chosen:
            repeated.add(key)
            choice = min(choice, chosen[key])
        chosen[key] = choice
    for key, choice in chosen.items():
        if key not in repeated:
            yield Record(choice.smiles, choice.identifier)
    for choice in sorted(chosen[key] for key in repeated):
        yield Record(choice.smiles, choice.identifier)
