"""Assign each distinct simulator input to one shard in first-occurrence order."""

import csv
import json
from array import array
from pathlib import Path

import numpy as np

from ..files import atomic_output, check_file, sha256

SHARD_SIZE = 10_000


def structures(work: Path):
    with (work / "structures.tsv").open(newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream, delimiter="\t"), 1):
            if int(row["molecule_id"]) != number or (row["fold"], row["mces_status"]) not in {
                ("train", "ok"),
                ("test", "mces_lt_10"),
            }:
                raise ValueError(f"Invalid screened row {number}")
            yield row


def index(work: Path, model: str, shard_size: int = SHARD_SIZE) -> None:
    from rdkit import Chem, rdBase

    root = work / model
    digest = json.loads((work / "screen.json").read_text())["structures.tsv"]
    check_file(work / "structures.tsv", digest)
    if (root / "index.json").exists():
        raise ValueError(f"{model} already indexed")
    seen = {}
    aliases = array("q")
    pending = []
    parts = []

    def flush():
        file = root / f"inputs/{len(parts):05d}.smi"
        with atomic_output(file) as out:
            out.write_text("".join(s + "\n" for s in pending))
        parts.append({"count": len(pending), "sha256": sha256(file)})
        pending.clear()

    for row in structures(work):
        if row["fold"] != "train":
            continue
        if model == "GLACIER":
            mol = Chem.MolFromSmiles(row["smiles"])
            smiles = Chem.MolToSmiles(mol) if mol else row["smiles"]
        else:
            smiles = row["graph"]
        if smiles not in seen:
            seen[smiles] = len(seen)
            pending.append(smiles)
            if len(pending) == shard_size:
                flush()
        aliases.append(seen[smiles])
    if pending:
        flush()
    if not aliases:
        raise ValueError("No training molecules")
    with atomic_output(root / "aliases.npy") as tmp, tmp.open("wb") as stream:
        np.save(stream, np.frombuffer(aliases, dtype=np.int64))
    manifest = {
        "structures": digest,
        "rdkit": rdBase.rdkitVersion,
        "aliases": sha256(root / "aliases.npy"),
        "parts": parts,
    }
    with atomic_output(root / "index.json") as tmp:
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")


def index_manifest(work: Path, model: str) -> dict:
    manifest = json.loads((work / model / "index.json").read_text())
    if manifest["structures"] != json.loads((work / "screen.json").read_text())["structures.tsv"]:
        raise ValueError(f"{model} index belongs to a different molecular screen")
    return manifest


def shard_inputs(root: Path, shard: int, part: dict) -> list[str]:
    source = root / f"inputs/{shard:05d}.smi"
    check_file(source, part["sha256"])
    smiles = source.read_text().splitlines()
    if len(smiles) != part["count"]:
        raise ValueError(f"Wrong number of inputs in {source}")
    return smiles
