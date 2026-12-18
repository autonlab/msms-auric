"""Read molecular structures in source order, retaining their original accessions."""

import csv
import gzip
import io
import json
import sqlite3
import tomllib
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import NamedTuple
from xml.etree.ElementTree import iterparse
from zipfile import ZipFile

PRIMARY = ("moses", "coconut", "dsstox", "hmdb", "msg4m", "msg2p5m")
ADDITIONS = ("chembl", "mine", "chebi")
CSU = {
    "bloodexp": "BloodexpDB",
    "chebi": "ChebiDB",
    "chemfont": "ChemfontDB",
    "contaminantdb": "ContaminantdbDB",
    "drugbank": "DrugbankDB",
    "ecmdb": "EcmdbDB",
    "exposome": "ExposomeDB",
    "foodb": "FoodbDB",
    "hmdb": "HmdbDB",
    "kegg": "KeggDB",
    "knapsack": "KnapsackDB",
    "mcdb": "MilkDB",
    "mimedb": "MimedbDB",
    "nanpdb": "NanpdbDB",
    "npatlas": "NpatlasDB",
    "phenol": "PhenolDB",
    "pmhub": "PmhubDB",
    "pmn": "PmnDB",
    "smpdb": "SmpdbDB",
    "stoffident": "StoffDB",
    "t3db": "T3dbDB",
    "tcmsp": "TcmspDB",
    "ymdb": "YmdbDB",
}
SOURCE_NAMES = ("massspecgym", *PRIMARY, *ADDITIONS, "csu")


class Record(NamedTuple):
    smiles: str
    identifier: str = ""
    inchi: str = ""


def nonempty(records: Iterator[Record], name: str) -> Iterator[Record]:
    first = next(records, None)
    if first is None:
        raise ValueError(f"No structures found in {name}. Check the input format.")
    yield first
    yield from records


def source_paths(config: Path) -> dict[str, Path]:
    with config.open("rb") as stream:
        section = tomllib.load(stream).get("sources", {})
    if not isinstance(section, dict) or set(section) != set(SOURCE_NAMES):
        raise ValueError(f"Expected [sources] with keys {', '.join(SOURCE_NAMES)} in {config}")
    paths = {}
    for name in SOURCE_NAMES:
        value = section[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing source path for {name}")
        path = config.parent / Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} source: {path}")
        paths[name] = path
    return paths


def csv_archive(path: Path, source: str) -> Iterator[Record]:
    column, accession = (
        ("canonical_smiles", "identifier") if source == "coconut" else ("SMILES", "DTXSID")
    )
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv")]
        if source == "dsstox" and len(names) > 1:
            names = [name for name in names if not name.endswith("DSSToxCCDdump.csv")]
        for name in names:
            with archive.open(name) as member:
                rows = csv.DictReader(
                    io.TextIOWrapper(member, encoding="utf-8-sig", errors="replace")
                )
                if column not in (rows.fieldnames or []):
                    continue
                if accession not in rows.fieldnames:
                    raise ValueError(f"Missing {accession} column in {name} from {path}")
                for row in rows:
                    if row[column] and row[column] != "NULL":
                        yield Record(row[column], row[accession] or "")


def primary_rows(path: Path, source: str) -> Iterator[Record]:
    if source in {"coconut", "dsstox"}:
        yield from csv_archive(path, source)
    elif source == "hmdb":
        with ZipFile(path) as archive, archive.open("hmdb_metabolites.xml") as file:
            for _, tag in iterparse(file):
                if tag.tag.rsplit("}", 1)[-1] == "metabolite":
                    smiles = tag.findtext("{*}smiles")
                    if smiles:
                        yield Record(smiles.strip(), tag.findtext("{*}accession") or "")
                    tag.clear()
    elif source in {"moses", "msg4m", "msg2p5m"}:
        with path.open() as stream:
            if source != "msg2p5m":
                next(stream)
            for line in stream:
                smiles = line.partition("," if source == "moses" else "\t")[0]
                yield Record("".join(smiles.split()))
    else:
        raise ValueError(source)


def additional_rows(path: Path, source: str) -> Iterator[Record]:
    if source == "chembl":
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
            rows = database.execute("""
                SELECT s.canonical_smiles, m.chembl_id
                FROM molecule_dictionary m JOIN compound_structures s USING (molregno)
                WHERE s.canonical_smiles IS NOT NULL ORDER BY m.molregno
            """)
            for smiles, identifier in rows:
                yield Record(smiles, identifier)
    elif source == "mine":
        with gzip.open(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                yield Record(row.get("SMILES") or "", row["database"] + ":" + row["_id"])
    elif source == "chebi":
        entries = {}
        with gzip.open(path, "rt", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if row["default_structure"] != "true":
                    continue
                key = "CHEBI:" + row["compound_id"]
                entries[key] = Record(row["smiles"], key, row["standard_inchi"])
        for key in sorted(entries):
            yield entries[key]
    else:
        raise ValueError(source)


def csu_rows(path: Path, source: str) -> Iterator[Record]:
    table = CSU[source]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        rows = database.execute(f'SELECT smiles FROM "{table}" ORDER BY rowid')
        for n, (smiles,) in enumerate(rows, 1):
            if isinstance(smiles, str) and smiles.strip():
                yield Record(smiles.strip(), f"{table}_{n}")
