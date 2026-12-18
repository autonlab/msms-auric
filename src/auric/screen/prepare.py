"""Prepare ordered candidate tables and the distinct graphs for the MCES screen."""

import csv
import json
import logging
from array import array
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from multiprocessing import get_context
from multiprocessing.pool import Pool
from pathlib import Path

from rdkit import RDLogger

from ..files import atomic_output, checksums, record_hashes, sha256
from .chemistry import Benchmark, Connectivities, Structure, canonicalize, verify_structure
from .selection import normalize, representatives
from .sources import (
    ADDITIONS,
    CSU,
    PRIMARY,
    Record,
    additional_rows,
    csu_rows,
    nonempty,
    primary_rows,
)

TEST_HASH = "a7012579da1c25ea17d673bfdfbb6a683a027a1afa6fcc323182f1f67a0e5825"
STAGES = ("primary", "additional", "csu")
FIELDS = (
    "smiles",
    "flat",
    "inchikey14",
    "sources",
    "source_ids",
    "exclusion_reason",
    "plausibility_rules",
)

_benchmark: Benchmark


def init_worker(benchmark: Benchmark) -> None:
    global _benchmark
    _benchmark = benchmark
    RDLogger.DisableLog("rdApp.*")


def primary_candidate(row: Record) -> tuple[Structure | None, str]:
    return _benchmark.eligible(row.smiles, primary=True), row.identifier


def additional_candidate(row: Record) -> tuple[Structure | None, str]:
    return _benchmark.eligible(row.smiles), row.identifier


@dataclass(slots=True)
class Candidate:
    structure: Structure
    sources: int
    identifiers: list[str]
    reason: str = ""
    rules: str = ""


class Representatives:
    """Connected components under either connectivity key, in first occurrence order."""

    def __init__(self):
        self.by_graph: dict[str, int] = {}
        self.by_key: dict[str, int] = {}
        self.parents = array("I")
        self.groups: list[Candidate | None] = []

    def root(self, index: int) -> int:
        while self.parents[index] != index:
            self.parents[index] = self.parents[self.parents[index]]
            index = self.parents[index]
        return index

    def add(self, structure: Structure, bit: int, identifier: str) -> None:
        matches = {
            self.root(index)
            for index in (self.by_graph.get(structure.graph), self.by_key.get(structure.key))
            if index is not None
        }
        if not matches:
            leader = len(self.groups)
            self.parents.append(leader)
            self.groups.append(Candidate(structure, bit, [identifier]))
        else:
            leader = min(matches)
            group = self.groups[leader]
            for other in matches - {leader}:
                merged = self.groups[other]
                self.parents[other] = leader
                group.sources |= merged.sources
                group.identifiers.extend(merged.identifiers)
                self.groups[other] = None
            group.sources |= bit
            group.identifiers.append(identifier)
        self.by_graph[structure.graph] = leader
        if structure.key:
            self.by_key[structure.key] = leader


def primary_candidates(paths: dict[str, Path], pool: Pool) -> Iterator[Candidate]:
    seen = {}
    for i, source in enumerate(PRIMARY):
        logging.info("Reading %s", source)
        rows = nonempty(primary_rows(paths[source], source), source)
        for structure, identifier in pool.imap(primary_candidate, rows, chunksize=500):
            if structure is None:
                continue
            if structure.smiles not in seen:
                seen[structure.smiles] = Candidate(structure, 0, [])
            group = seen[structure.smiles]
            group.sources |= 1 << i
            if identifier:
                group.identifiers.append(f"{source}:{identifier}")
    yield from seen.values()


def collect_identifiers(rows, source, writer):
    for row in rows:
        if row is not None:
            _, choice = row
            writer.writerow([choice.smiles, source, choice.identifier])
        yield row


def additions(
    paths: dict[str, Path], previous: Connectivities, pool: Pool, *, csu: bool, identifiers=None
) -> Iterator[Candidate]:
    groups = Representatives()
    for i, name in enumerate(CSU if csu else ADDITIONS):
        logging.info("Reading %s", name)
        if csu:
            records = csu_rows(paths["csu"], name)
        else:
            raw = nonempty(additional_rows(paths[name], name), name)
            normalized = pool.imap(normalize, raw, chunksize=500)
            if name in ("chembl", "chebi"):
                normalized = collect_identifiers(normalized, name, identifiers)
            # Finish normalization before scheduling a second pass through the same worker pool.
            records = list(representatives(normalized))
        for structure, identifier in pool.imap(additional_candidate, records, chunksize=500):
            if structure is not None and structure not in previous:
                groups.add(structure, 1 << i, f"{name}:{identifier}")
        del records
    return (g for g in groups.groups if g is not None)


def verify_candidate(candidate: Candidate) -> Candidate:
    candidate.reason, candidate.rules = verify_structure(candidate.structure)
    return candidate


def write_candidates(
    path: Path,
    candidates: Iterable[Candidate],
    sources: tuple[str, ...],
) -> None:
    with atomic_output(path) as temp, temp.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(FIELDS)
        for candidate in candidates:
            names = ",".join(name for i, name in enumerate(sources) if candidate.sources & (1 << i))
            ids = json.dumps(candidate.identifiers, separators=(",", ":"))
            writer.writerow([*candidate.structure, names, ids, candidate.reason, candidate.rules])


def read_candidates(path: Path) -> Iterator[tuple[Structure, str, str, str, str]]:
    csv.field_size_limit(10_000_000)
    with path.open(newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        if tuple(next(rows)) != FIELDS:
            raise ValueError(f"Unexpected header in {path}")
        for smiles, graph, key, sources, ids, reason, rules in rows:
            yield Structure(smiles, graph, key), sources, ids, reason, rules


def previous_connectivities(work: Path, pool: Pool) -> Connectivities:
    result = Connectivities()
    smiles = (s.smiles for s, *_ in read_candidates(work / "primary.tsv"))
    for structure in pool.imap(canonicalize, smiles, chunksize=500):
        if structure is None:
            raise ValueError("A retained primary structure cannot be reparsed")
        result.add(structure)
    return result


def verified_additions(
    candidates: Iterable[Candidate], pool: Pool, previous: Connectivities | None = None
) -> Iterator[Candidate]:
    for candidate in pool.imap(verify_candidate, candidates, chunksize=500):
        if previous is not None and not candidate.reason:
            previous.add(candidate.structure)
        yield candidate


def prepare(paths: dict[str, Path], work: Path, workers: int) -> None:
    if work.exists() and any(work.iterdir()):
        raise ValueError("Use an empty work directory for a new source collection")
    csv.field_size_limit(10_000_000)
    digests = {name: sha256(path) for name, path in paths.items()}
    reference_hashes = checksums("inputs.sha256")
    if digests["massspecgym"] != reference_hashes["massspecgym"]:
        raise ValueError("The benchmark SHA-256 differs from MassSpecGym 1.5")
    for name, expected in reference_hashes.items():
        if digests[name] != expected:
            logging.warning("%s differs from the paper's source snapshot", name)
    reference = Benchmark.load(paths["massspecgym"])
    with atomic_output(work / "test.smi", TEST_HASH) as path:
        path.write_text("".join(s + "\n" for s in sorted(reference.test_graphs)))
    with get_context("spawn").Pool(workers, init_worker, (reference,)) as pool:
        write_candidates(work / "primary.tsv", primary_candidates(paths, pool), PRIMARY)
        previous = previous_connectivities(work, pool)
        with atomic_output(work / "identifiers.tsv") as path, path.open("w", newline="") as stream:
            ids = csv.writer(stream, delimiter="\t", lineterminator="\n")
            candidates = additions(paths, previous, pool, csu=False, identifiers=ids)
            write_candidates(
                work / "additional.tsv", verified_additions(candidates, pool, previous), ADDITIONS
            )
        candidates = additions(paths, previous, pool, csu=True)
        write_candidates(work / "csu.tsv", verified_additions(candidates, pool), tuple(CSU))
    with atomic_output(work / "sources.json") as out:
        out.write_text(json.dumps(digests, indent=2) + "\n")
    tables = ["sources.json", "identifiers.tsv", *(f"{stage}.tsv" for stage in STAGES)]
    record_hashes(work / "prepare.json", tables)
