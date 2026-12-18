"""Batched bond and degree bounds and the atom-neighborhood bound in Appendix B."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def parse_molecule(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid MCES graph: {smiles}")
    return mol


@dataclass
class Graph:
    bonds: dict[tuple[str, str], list[float]]
    labels: Counter
    degrees: dict[str, list[float]]

    @classmethod
    def from_mol(cls, mol: Chem.Mol) -> "Graph":
        symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
        degree = [0.0] * len(symbols)
        bonds, degrees, labels = defaultdict(list), defaultdict(list), Counter()
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            elements = tuple(sorted((symbols[i], symbols[j])))
            weight = bond.GetBondTypeAsDouble()
            bonds[elements].append(weight)
            labels[elements, weight] += 1
            degree[i] += weight
            degree[j] += weight
        for element, value in zip(symbols, degree, strict=True):
            degrees[element].append(value)
        return cls(bonds, labels, degrees)


def slots(counts: Iterable[dict]) -> dict:
    widths = Counter()
    for row in counts:
        widths |= Counter(row)
    offset = 0
    spans = {}
    for label, width in widths.items():
        spans[label] = slice(offset, offset + width)
        offset += width
    return spans


def ordered_values(rows: list[dict], spans: dict) -> np.ndarray:
    width = max((s.stop for s in spans.values()), default=0)
    values = np.zeros((len(rows), width), dtype=np.float32)
    for i, row in enumerate(rows):
        for label, weights in row.items():
            if label not in spans:
                continue
            span = spans[label]
            ordered = sorted(weights, reverse=True)[: span.stop - span.start]
            values[i, span.start : span.start + len(ordered)] = ordered
    return values


@dataclass
class Features:
    weights: np.ndarray
    presence: np.ndarray
    exact: np.ndarray
    degrees: np.ndarray
    total_weight: np.ndarray
    edge_count: np.ndarray


class Bounds:
    def __init__(self, test: list[str]):
        self.molecules = [parse_molecule(s) for s in test]
        graphs = [Graph.from_mol(mol) for mol in self.molecules]
        # Test maxima preserve both multiset intersections. Truncating excess
        # query degrees can only weaken B3.
        self.bond_slots = slots({k: len(v) for k, v in g.bonds.items()} for g in graphs)
        self.label_slots = slots(g.labels for g in graphs)
        self.degree_slots = slots({k: len(v) for k, v in g.degrees.items()} for g in graphs)
        self.test = self.encode(graphs)

    def encode(self, graphs: list[Graph]) -> Features:
        weights = ordered_values([g.bonds for g in graphs], self.bond_slots)
        exact = np.zeros(
            (len(graphs), sum(s.stop - s.start for s in self.label_slots.values())), np.float32
        )
        for i, graph in enumerate(graphs):
            for label, count in graph.labels.items():
                if span := self.label_slots.get(label):
                    exact[i, span.start : min(span.start + count, span.stop)] = 1
        degrees = ordered_values([g.degrees for g in graphs], self.degree_slots)
        return Features(
            weights,
            (weights > 0).astype(np.float32),
            exact,
            degrees,
            np.array([sum(map(sum, g.bonds.values())) for g in graphs], np.float32),
            np.array([g.labels.total() for g in graphs], np.float32),
        )

    def lower_bounds(self, smiles: list[str]) -> np.ndarray:
        query = self.encode([Graph.from_mol(parse_molecule(s)) for s in smiles])
        test = self.test
        # B1 counts the lightest surplus bonds of each element pair.
        lost = query.total_weight[:, None] - query.weights @ test.presence.T
        gained = test.total_weight - query.presence @ test.weights.T
        # B2 charges at least half an edit for a change of bond order.
        shared = query.exact @ test.exact.T
        extra = np.abs(query.edge_count[:, None] - test.edge_count)
        changed = np.minimum(query.edge_count[:, None], test.edge_count) - shared
        result = np.maximum(lost + gained, extra + 0.5 * changed)
        # B3 uses half the L1 distance without a queries x tests x atoms array.
        degrees = cdist(query.degrees, test.degrees, metric="cityblock")
        return np.maximum(result, degrees * 0.5, out=result)


def incident_bonds(mol: Chem.Mol) -> dict[str, list[dict]]:
    atoms = defaultdict(list)
    for atom in mol.GetAtoms():
        neighbors = defaultdict(list)
        for bond in atom.GetBonds():
            neighbors[bond.GetOtherAtom(atom).GetSymbol()].append(bond.GetBondTypeAsDouble())
        atoms[atom.GetSymbol()].append(neighbors)
    return atoms


@dataclass
class Neighborhood:
    profiles: dict[str, np.ndarray]
    weight: float

    @classmethod
    def encode(cls, atoms: dict, spans: dict) -> "Neighborhood":
        profiles = {element: ordered_values(rows, spans) for element, rows in atoms.items()}
        # Include every bond in the deletion cost, even if no test atom can match it.
        weight = sum(
            sum(orders) for rows in atoms.values() for row in rows for orders in row.values()
        )
        return cls(profiles, weight / 2)

    def lower_bound(self, other: "Neighborhood") -> float:
        """Myopic MCES filter2 expressed as a maximum-weight assignment per element."""
        cost = self.weight + other.weight
        for element in self.profiles.keys() & other.profiles.keys():
            left, right = self.profiles[element], other.profiles[element]
            # Matching saves min(w, w') at each endpoint. Unmatched atoms save zero.
            saved = np.minimum(left[:, None, :], right[None, :, :]).sum(axis=2)
            rows, cols = linear_sum_assignment(saved, maximize=True)
            cost -= float(saved[rows, cols].sum())
        return cost


class Neighborhoods:
    def __init__(self, test: list[Chem.Mol]):
        atoms = [incident_bonds(mol) for mol in test]
        self.spans = slots(
            {element: len(orders) for element, orders in row.items()}
            for graph in atoms
            for rows in graph.values()
            for row in rows
        )
        self.test = [Neighborhood.encode(graph, self.spans) for graph in atoms]

    def encode(self, query: Chem.Mol) -> Neighborhood:
        return Neighborhood.encode(incident_bonds(query), self.spans)
