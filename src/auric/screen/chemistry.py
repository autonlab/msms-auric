"""MassSpecGym exclusions and canonical representations."""

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from .plausibility import violations

MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


class Structure(NamedTuple):
    smiles: str
    graph: str
    key: str


def connectivity(mol: Chem.Mol) -> str:
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except (RuntimeError, ValueError):
        return ""


def structure_from_mol(mol: Chem.Mol, canonical: str, key_mol: Chem.Mol) -> Structure:
    key = connectivity(key_mol)
    Chem.RemoveStereochemistry(mol)
    return Structure(canonical, Chem.MolToSmiles(mol), key)


def canonicalize(smiles: str) -> Structure | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return None
    return structure_from_mol(mol, Chem.MolToSmiles(mol), mol)


def fingerprints(mol: Chem.Mol) -> tuple[bytes, bytes]:
    return (
        DataStructs.BitVectToBinaryText(MORGAN.GetFingerprint(mol)),
        DataStructs.BitVectToBinaryText(Chem.RDKFingerprint(mol)),
    )


@dataclass
class Connectivities:
    graphs: set[str] = field(default_factory=set)
    keys: set[str] = field(default_factory=set)

    def add(self, structure: Structure) -> None:
        self.graphs.add(structure.graph)
        if structure.key:
            self.keys.add(structure.key)

    def __contains__(self, structure: Structure) -> bool:
        return structure.graph in self.graphs or structure.key in self.keys


@dataclass
class Benchmark:
    experimental: Connectivities = field(default_factory=Connectivities)
    test_graphs: set[str] = field(default_factory=set)
    morgan: set[bytes] = field(default_factory=set)
    paths: set[bytes] = field(default_factory=set)

    @classmethod
    def load(cls, path: Path) -> "Benchmark":
        reference = cls()
        with path.open() as stream:
            rows = {(r["fold"], r["smiles"]) for r in csv.DictReader(stream, delimiter="\t")}
        for fold, smiles in rows:
            structure = canonicalize(smiles)
            if structure is None:
                raise ValueError(f"Invalid benchmark SMILES: {smiles}")
            reference.experimental.add(structure)
            if fold == "test":
                reference.test_graphs.add(structure.graph)
                ecfp, path_bits = fingerprints(Chem.MolFromSmiles(smiles))
                reference.morgan.add(ecfp)
                reference.paths.add(path_bits)
        return reference

    def eligible(self, smiles: str, primary: bool = False) -> Structure | None:
        original = Chem.MolFromSmiles(smiles)
        if original is None or not original.GetNumAtoms():
            return None
        canonical = Chem.MolToSmiles(original)
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            return None
        # The first six collections used the canonical parse for the InChIKey.
        structure = structure_from_mol(original, canonical, mol if primary else original)
        if structure in self.experimental:
            return None
        ecfp, paths = fingerprints(mol)
        if ecfp in self.morgan or paths in self.paths or violations(structure.smiles, mol):
            return None
        return structure


def verify_structure(structure: Structure) -> tuple[str, str]:
    reparsed = canonicalize(structure.smiles)
    if reparsed is None:
        raise ValueError(f"Cannot reparse {structure.smiles}")
    reasons = violations(reparsed.smiles, Chem.MolFromSmiles(reparsed.smiles))
    if reasons:
        return "ms_implausible", ",".join(reasons)
    if reparsed != structure:
        return "canonical_mismatch", ""
    return "", ""
