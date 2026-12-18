"""Threshold screening with myopic MCES 1.3.2 and CBC."""

from dataclasses import dataclass
from enum import IntEnum
from math import isfinite
from time import monotonic

import numpy as np
from cbcbox import cbc_bin_path
from myopic_mces.filter_MCES import ComputationMode
from myopic_mces.graph import construct_graph
from myopic_mces.MCES_ILP import MCES_ILP

from .bounds import Bounds, Neighborhoods, parse_molecule

THRESHOLD = 10
TIME_LIMITS = (60, 900, 7200)


class Verdict(IntEnum):
    SEPARATED = 0
    ANALOG = 1
    INCONCLUSIVE = 2


def interpret(distance: float, mode: int, elapsed: float, limit: float) -> Verdict:
    if not isfinite(distance) or distance < 0:
        return Verdict.INCONCLUSIVE
    if mode == ComputationMode.EXACT.value:
        return Verdict.ANALOG if distance < THRESHOLD else Verdict.SEPARATED
    # A feasible incumbent is an upper bound. CBC can also report infeasibility
    # close to its time limit, so only trust that status on an early return.
    if mode == ComputationMode.TIMEOUT_ILP_UNPROVEN.value and distance < THRESHOLD:
        return Verdict.ANALOG
    if mode == ComputationMode.ABOVE_THRESHOLD.value and elapsed < 0.8 * limit:
        return Verdict.SEPARATED
    return Verdict.INCONCLUSIVE


def compare(query, test) -> Verdict:
    for limit in TIME_LIMITS:
        start = monotonic()
        distance, mode = MCES_ILP(
            query,
            test,
            threshold=THRESHOLD,
            solver="COIN_CMD",
            solver_options={"timeLimit": limit, "threads": 1, "path": cbc_bin_path(), "msg": False},
        )
        result = interpret(distance, mode, monotonic() - start, limit)
        if result != Verdict.INCONCLUSIVE:
            return result
    return Verdict.INCONCLUSIVE


@dataclass
class Shortlist:
    """Packed test indices in ascending bound order, one segment per candidate."""

    indices: np.ndarray
    offsets: np.ndarray

    @classmethod
    def from_bounds(cls, bounds: np.ndarray) -> "Shortlist":
        rows = []
        for row in bounds:
            indices = np.flatnonzero(row < THRESHOLD)
            rows.append(indices[np.argsort(row[indices])])
        offsets = np.cumsum([0, *map(len, rows)])
        return cls(np.concatenate(rows).astype(np.min_scalar_type(bounds.shape[1])), offsets)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.indices[self.offsets[i] : self.offsets[i + 1]]


class Screen:
    def __init__(self, test: list[str]):
        if not test:
            raise ValueError("Empty benchmark test fold")
        self.bounds = Bounds(test)
        self.neighborhoods = Neighborhoods(self.bounds.molecules)
        self.test_graphs = {}

    def shortlist(self, graphs: list[str]) -> Shortlist:
        return Shortlist.from_bounds(self.bounds.lower_bounds(graphs))

    def classify(self, query: str, candidates: np.ndarray) -> Verdict:
        if not len(candidates):
            return Verdict.SEPARATED
        mol = parse_molecule(query)
        neighborhood = self.neighborhoods.encode(mol)
        graph = None
        result = Verdict.SEPARATED
        for index in candidates:
            if neighborhood.lower_bound(self.neighborhoods.test[index]) >= THRESHOLD:
                continue
            if graph is None:
                graph = construct_graph(mol)
            if index not in self.test_graphs:
                self.test_graphs[index] = construct_graph(self.bounds.molecules[index])
            verdict = compare(graph, self.test_graphs[index])
            if verdict == Verdict.ANALOG:
                return verdict
            if verdict == Verdict.INCONCLUSIVE:
                result = verdict
        return result

    def classify_batch(self, graphs: list[str], plan: Shortlist | None = None) -> bytes:
        if plan is None:
            plan = self.shortlist(graphs)
        return bytes(self.classify(graph, plan[i]) for i, graph in enumerate(graphs))
