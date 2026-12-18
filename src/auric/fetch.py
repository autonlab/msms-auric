"""Download MINE structures using the public expansion inventories."""

import gzip
import json
import logging
import time
from collections.abc import Iterator
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .files import atomic_output

MINE = "https://minedatabase.ci.northwestern.edu/mineserver/"


def request(url: str, data: dict | None = None):
    body = None if data is None else json.dumps(data).encode()
    req = Request(url, data=body, headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urlopen(req, timeout=120) as response:
                return json.load(response)
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, json.JSONDecodeError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def inventories(database: str) -> Iterator[list[str]]:
    url = MINE + f"get-ids/{database}/compounds"
    if not database.startswith("kegg_"):
        yield request(url)
        return
    # Bound the largest inventory requests by disjoint ID ranges.
    edges = ["C" + x for x in "0123456789abcdefg"]
    ranges = [{"$lt": edges[0]}]
    ranges.extend({"$gte": lo, "$lt": hi} for lo, hi in zip(edges[:-1], edges[1:], strict=True))
    ranges.append({"$gte": edges[-1]})
    for bounds in ranges:
        query = quote(json.dumps({"_id": bounds}, separators=(",", ":")), safe="")
        yield request(url + "/q=" + query)


def mine_rows() -> Iterator[dict]:
    for name in ("kegg", "ecocyc", "ymdb"):
        database = f"{name}_lte600_500mcy_2_1_0"
        seen = set()
        for ids in inventories(database):
            if (
                not isinstance(ids, list)
                or any(key in seen for key in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError(f"Invalid MINE inventory for {name}")
            seen.update(ids)
            for start in range(0, len(ids), 2000):
                batch = ids[start : start + 2000]
                query = {"id_list": batch, "return_extra_info": False}
                rows = request(MINE + "get-comps/core", query)
                by_id = {r["_id"]: r for r in rows if r}
                for key in batch:
                    if key not in by_id:
                        data = request(
                            MINE + "get-comps/" + database,
                            {"id_list": [key], "return_extra_info": False},
                        )
                        if not data or not data[0] or data[0]["_id"] != key:
                            raise ValueError(f"Missing MINE record {name}:{key}")
                        by_id[key] = data[0]
                    yield {"database": name, "_id": key, "SMILES": by_id[key].get("SMILES")}
        if not seen:
            raise ValueError(f"No MINE records for {name}")
        logging.info("Read %d records from %s", len(seen), database)


def fetch_mine(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to replace {path}")
    with (
        atomic_output(path) as tmp,
        tmp.open("wb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=3, mtime=0) as out,
    ):
        for row in mine_rows():
            out.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
