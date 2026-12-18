"""Checkpoint graph decisions and restore the original order of stereoisomers."""

import csv
import hashlib
import json
import logging
from collections import defaultdict
from collections.abc import Iterator
from itertools import islice
from multiprocessing import get_context
from multiprocessing.pool import Pool
from pathlib import Path
from typing import NamedTuple

from ..files import atomic_output, check_file, record_hashes, verify_hashes
from .distance import THRESHOLD, Screen, Shortlist, Verdict
from .prepare import STAGES, TEST_HASH, read_candidates

_screen: Screen


def init_screen(test: list[str]) -> None:
    global _screen
    _screen = Screen(test)


def graph_blocks(rows: Iterator[str], size: int = 200) -> Iterator[list[str]]:
    while block := list(islice(rows, size)):
        yield block


def distinct_graphs(path: Path) -> Iterator[str]:
    seen = set()
    for structure, *_ in read_candidates(path):
        if structure.graph not in seen:
            seen.add(structure.graph)
            yield structure.graph


class Block(NamedTuple):
    path: Path
    graphs: list[str]
    plan: Shortlist | None

    @property
    def cost(self) -> int:
        return len(self.plan.indices) if self.plan is not None else 0


def plan_block(task: tuple[Path, list[str]]) -> Block:
    directory, graphs = task
    key = hashlib.sha256("\n".join([str(THRESHOLD), *graphs]).encode()).hexdigest()
    path = directory / key[:2] / key
    return Block(path, graphs, None if path.exists() else _screen.shortlist(graphs))


def decide_block(task: Block) -> tuple[list[str], bytes]:
    path, graphs, plan = task
    if plan is None:
        data = path.read_bytes()
        digest, result = data[:32], data[32:]
        if digest != hashlib.sha256(path.name.encode() + result).digest():
            raise ValueError(f"Corrupt MCES decisions in {path}")
    else:
        result = _screen.classify_batch(graphs, plan)
        if Verdict.INCONCLUSIVE in result:
            example = graphs[result.index(Verdict.INCONCLUSIVE)]
            raise RuntimeError(f"Cannot certify an MCES split for {example}")
        with atomic_output(path) as temp:
            temp.write_bytes(hashlib.sha256(path.name.encode() + result).digest() + result)
    if len(result) != len(graphs) or any(v not in (0, 1) for v in result):
        raise ValueError(f"Invalid cached verdicts in {path}")
    return graphs, result


def screen_stage(path: Path, directory: Path, pool: Pool) -> dict[str, int]:
    tasks = ((directory, block) for block in graph_blocks(distinct_graphs(path)))
    decisions = {}
    pending = []
    for task in pool.imap(plan_block, tasks):
        if task.plan is None:
            graphs, result = decide_block(task)
            decisions.update(zip(graphs, result, strict=True))
        else:
            pending.append(task)
    # Start the most expensive blocks first without computing the bounds twice.
    pending.sort(key=lambda block: block.cost, reverse=True)
    logging.info(
        "%d cached graphs, %d new blocks, %d pairs below ten after B1-B3",
        len(decisions),
        len(pending),
        sum(block.cost for block in pending),
    )
    for graphs, result in pool.imap_unordered(decide_block, pending):
        decisions.update(zip(graphs, result, strict=True))
    return decisions


def exact_identifiers(path: Path) -> dict[str, list[tuple[str, str]]]:
    identifiers = defaultdict(list)
    with path.open(newline="") as stream:
        for smiles, source, identifier in csv.reader(stream, delimiter="\t"):
            identifiers[smiles].append((source, identifier))
    return identifiers


def accessions_for(stage: str, identifiers: str, exact: list[tuple[str, str]]):
    for item in dict.fromkeys(json.loads(identifiers)):
        source, identifier = item.split(":", 1)
        if stage == "primary":
            yield source, identifier, "canonical_isomeric"
        elif stage == "csu":
            yield source, identifier, "csu_connectivity_member"
        elif source == "mine":
            yield source, identifier, "candidate_smiles"
    for source, identifier in sorted(set(exact)):
        yield source, identifier, "canonical_isomeric"


def write_stage(
    path: Path, decisions: dict[str, int], retained, rejected, accessions, exact: dict, number: int
) -> int:
    for structure, sources, identifiers, reason, rules in read_candidates(path):
        flag = Verdict(decisions[structure.graph])
        if flag == Verdict.INCONCLUSIVE:
            raise ValueError(f"Missing proof for {structure.smiles}")
        fold, status = ("test", "mces_lt_10") if flag == Verdict.ANALOG else ("train", "ok")
        if reason:
            rejected.writerow(
                [structure.smiles, structure.key, sources, identifiers, status, reason, rules]
            )
        else:
            number += 1
            retained.writerow([number, structure.smiles, structure.graph, fold, status, sources])
            for link in accessions_for(path.stem, identifiers, exact.get(structure.smiles, [])):
                accessions.writerow([number, *link])
    return number


def screen(work: Path, workers: int) -> None:
    if not (work / "prepare.json").is_file():
        raise ValueError("Run prepare before screening")
    if (work / "screen.json").exists():
        raise ValueError("Screening is already complete in this directory")
    check_file(work / "test.smi", TEST_HASH)
    verify_hashes(work / "prepare.json")
    test = (work / "test.smi").read_text().splitlines()
    directory = work / "decisions" / TEST_HASH
    exact = exact_identifiers(work / "identifiers.tsv")
    with (
        get_context("spawn").Pool(workers, init_screen, (test,)) as pool,
        atomic_output(work / "rejected_structures.tsv") as failures,
        atomic_output(work / "structures.tsv") as structures,
        atomic_output(work / "accessions.tsv") as links,
        links.open("w", newline="") as accessions_file,
        structures.open("w", newline="") as kept,
        failures.open("w", newline="") as dropped,
    ):
        retained = csv.writer(kept, delimiter="\t", lineterminator="\n")
        rejected = csv.writer(dropped, delimiter="\t", lineterminator="\n")
        accessions = csv.writer(accessions_file, delimiter="\t", lineterminator="\n")
        accessions.writerow(["molecule_id", "source", "record_id", "match_type"])
        retained.writerow(["molecule_id", "smiles", "graph", "fold", "mces_status", "sources"])
        number = 0
        rejected.writerow(
            [
                "smiles",
                "inchikey14",
                "sources",
                "source_ids",
                "original_mces_status",
                "exclusion_reason",
                "plausibility_rules",
            ]
        )
        for stage in STAGES:
            path = work / f"{stage}.tsv"
            logging.info("Screening %s", stage)
            decisions = screen_stage(path, directory, pool)
            number = write_stage(path, decisions, retained, rejected, accessions, exact, number)
            del decisions
    files = ("structures.tsv", "rejected_structures.tsv", "accessions.tsv", "sources.json")
    record_hashes(work / "screen.json", files)
