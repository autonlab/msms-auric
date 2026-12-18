"""Write Hugging Face configurations directly from screening and simulation results."""

import csv
import json
import shutil
from collections import Counter
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import ENERGIES
from .files import REFERENCE, check_file, sha256, verify_hashes
from .simulate.inputs import index_manifest, shard_inputs, structures
from .simulate.predict import CHECKPOINTS, FRAGNNET_CONFIG, SCHEMA, completed

MOLECULES = pa.schema(
    [
        ("molecule_id", pa.int64()),
        ("smiles", pa.string()),
        ("mces_status", pa.string()),
        ("sources", pa.string()),
        ("glacier_index", pa.int64()),
        ("fragnnet_index", pa.int64()),
    ]
)
EXCLUSIONS = pa.schema([("molecule_id", pa.int64()), ("reason", pa.string())])
ENCODING = {
    "compression": "zstd",
    "compression_level": 2,
    "use_dictionary": SCHEMA.names[:8] + ["precursor_mz"],
    "use_byte_stream_split": ["mz.list.element", "intensity.list.element"],
    "write_statistics": ["prediction_index", "normalized_collision_energy"],
}


class TableWriter:
    """Bound memory while collecting metadata rows for a single split."""

    def __init__(self, output: Path, split: str, schema: pa.Schema):
        self.output = output
        self.split = split
        self.schema = schema
        self.count = 0
        self.rows = []
        self.part = 0

    def add(self, row: dict):
        self.rows.append(row)
        self.count += 1
        if len(self.rows) == 500_000:
            self.flush()

    def flush(self):
        if self.rows:
            path = self.output / f"data/{self.split}-{self.part:05d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            table = pa.Table.from_pylist(self.rows, schema=self.schema)
            pq.write_table(table, path, compression="zstd")
            self.part += 1
            self.rows.clear()


def provenance(work: Path, output: Path, name: str) -> int:
    with (work / f"{name}.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        schema = pa.schema(
            [
                (key, pa.int64() if key == "molecule_id" else pa.string())
                for key in reader.fieldnames
            ]
        )
        writer = TableWriter(output, f"{name}/records", schema)
        for row in reader:
            if "molecule_id" in row:
                row["molecule_id"] = int(row["molecule_id"])
            writer.add(row)
        writer.flush()
        return writer.count


def append_predictions(path: Path, writer: pq.ParquetWriter, start: int, smiles: list[str]) -> int:
    inputs = pa.array(smiles, type=pa.string())
    expected_rows = len(inputs) * len(ENERGIES)
    rows = peaks = 0
    with pa.memory_map(str(path), "r") as source:
        reader = pa.ipc.open_file(source)
        if reader.schema != SCHEMA:
            raise ValueError(f"Unexpected spectrum schema in {path}")
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            local = batch["prediction_index"].to_numpy()
            expected, energy = np.divmod(np.arange(rows, rows + len(batch)), len(ENERGIES))
            if rows + len(batch) > expected_rows or not np.array_equal(local, expected):
                raise ValueError(f"Discontinuous prediction indices in {path}")
            if not batch["canonical_smiles"].equals(inputs.take(local)):
                raise ValueError(f"Spectra do not match the retained inputs in {path}")
            if not np.array_equal(batch["normalized_collision_energy"], np.take(ENERGIES, energy)):
                raise ValueError(f"Incorrect collision energies in {path}")
            batch = batch.set_column(0, "prediction_index", pa.array(local + start))
            writer.write_batch(batch)
            rows += len(batch)
            peaks += len(batch["mz"].values)
    if rows != expected_rows:
        raise ValueError(f"Incomplete spectrum grid in {path}")
    return peaks


def spectra(
    work: Path, output: Path, model: str, manifest: dict
) -> tuple[np.ndarray, dict[int, str]]:
    root = work / model
    index = index_manifest(work, model)
    check_file(root / "aliases.npy", index["aliases"])
    aliases = np.load(root / "aliases.npy", allow_pickle=False)
    total = sum(part["count"] for part in index["parts"])
    if aliases.min() < 0 or aliases.max() >= total:
        raise ValueError(f"Invalid {model} input index")
    lookup = np.empty(total, dtype=np.int64)
    reasons = {}
    start = offset = 0
    parts = iter(enumerate(index["parts"]))
    shard = 0
    while group := list(islice(parts, 10)):
        name = f"data/{model.lower()}/train-{shard:05d}.parquet"
        first = start
        peaks = 0
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(path, SCHEMA, **ENCODING) as writer:
            for i, part in group:
                record = completed(root, i, part)
                valid = np.ones(part["count"], dtype=bool)
                for key, reason in record["failures"].items():
                    pos = int(key)
                    if not 0 <= pos < len(valid) or not reason:
                        raise ValueError(f"Invalid {model} exclusion in shard {i}")
                    valid[pos] = False
                    reasons[offset + pos] = reason
                inputs = shard_inputs(root, i, part)
                retained = [s for s, keep in zip(inputs, valid, strict=True) if keep]
                peaks += append_predictions(root / f"{i:05d}.arrow", writer, start, retained)
                lookup[offset : offset + len(valid)] = np.where(
                    valid, start + np.cumsum(valid) - 1, -1
                )
                start += len(retained)
                offset += len(valid)
        if first == start:
            path.unlink()
            continue
        manifest["parts"].append(
            {
                "model": model,
                "path": name,
                "first_prediction_index": first,
                "predictions": start - first,
                "spectra": (start - first) * len(ENERGIES),
                "peaks": peaks,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
        shard += 1
    if not start:
        raise ValueError(f"No successful predictions for {model}")
    indices = lookup[aliases]
    missing = {int(row): reasons[aliases[row]] for row in np.flatnonzero(indices < 0)}
    manifest["models"][model] = {
        "unique_molecules": start,
        "covered_train_rows": len(indices) - len(missing),
        "spectra": start * len(ENERGIES),
        "checkpoint_sha256": CHECKPOINTS[model],
        "rdkit": index["rdkit"],
    }
    return indices, missing


def molecules(work: Path, output: Path, assignments: dict, manifest: dict) -> None:
    writers = {
        name: TableWriter(output, f"molecules/{name}", MOLECULES) for name in ("train", "test")
    }
    excluded = {
        name: TableWriter(output, f"exclusions/{name.lower()}", EXCLUSIONS) for name in assignments
    }
    memberships = Counter()
    for row in structures(work):
        fold = row["fold"]
        number = int(row["molecule_id"])
        row["molecule_id"] = number
        memberships.update(row["sources"].split(","))
        for model, (indices, missing) in assignments.items():
            value = None
            if fold == "train":
                i = writers["train"].count
                value = int(indices[i])
                if value == -1:
                    excluded[model].add({"molecule_id": number, "reason": missing[i]})
            row[model.lower() + "_index"] = value
        writers[fold].add(row)
    for indices, _ in assignments.values():
        if len(indices) != writers["train"].count:
            raise ValueError("Simulator inputs do not cover exactly the training rows")
    for writer in (*writers.values(), *excluded.values()):
        writer.flush()
        manifest["table_rows"][writer.split] = writer.count
    manifest["molecules"] = {fold: writer.count for fold, writer in writers.items()}
    manifest["source_memberships"] = sorted(memberships)
    manifest["model_exclusion_coverage"] = {
        name: dict(Counter(missing.values())) for name, (_, missing) in assignments.items()
    }
    with (
        (REFERENCE / "SOURCES.tsv").open() as src,
        (output / "SOURCES.tsv").open("w", newline="") as out,
    ):
        rows = csv.reader(src, delimiter="\t")
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow([*next(rows), "retained_memberships"])
        for row in rows:
            writer.writerow([*row, memberships[row[0]] if row[0] not in ("csu", "ecocyc") else ""])


def dataset_card(manifest: dict) -> str:
    splits = {
        "molecules": ["train", "test"],
        "glacier": ["train"],
        "fragnnet": ["train"],
        "accessions": ["records"],
        "rejected_structures": ["records"],
        "exclusions": ["glacier", "fragnnet"],
    }
    rows = manifest["table_rows"]
    header = ["---", "license: cc-by-nc-4.0", "configs:"]
    for name, options in splits.items():
        present = [s for s in options if rows.get(f"{name}/{s}", 0)]
        if not present:
            continue
        header.extend([f"- config_name: {name}", "  data_files:"])
        for split in present:
            header.extend([f"  - split: {split}", f"    path: data/{name}/{split}-*.parquet"])
        if name == "molecules":
            header.append("  default: true")
    # The generated card links to the files in this release.
    card = (REFERENCE / "card.md").read_text()
    card = card.replace("](https://huggingface.co/datasets/kmusieli/AURIC/blob/main/", "](")
    card = card.replace("](dataset-license.md)", "](LICENSE.md)")
    return "\n".join([*header, "---", "", card])


def assemble(work: Path, output: Path) -> None:
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use an empty output directory")
    verify_hashes(work / "screen.json")
    for model in CHECKPOINTS:
        for i, _ in enumerate(index_manifest(work, model)["parts"]):
            if not (work / model / f"{i:05d}.json").is_file():
                raise ValueError(f"Missing {model} predictions for shard {i}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as directory:
        staging = Path(directory)
        write_release(work, staging)
        staging.replace(output)


def write_release(work: Path, output: Path) -> None:
    manifest = {"name": "AURIC", "nce_grid": ENERGIES, "models": {}, "parts": [], "table_rows": {}}
    assignments = {model: spectra(work, output, model, manifest) for model in CHECKPOINTS}
    manifest["models"]["FraGNNet"]["config_sha256"] = FRAGNNET_CONFIG
    molecules(work, output, assignments, manifest)
    for name in ("accessions", "rejected_structures"):
        manifest["table_rows"][f"{name}/records"] = provenance(work, output, name)
    manifest["full_name"] = (
        "AutonLab Reference Corpus of In Silico Mass Spectra with Constrained Structural Proximity"
    )
    manifest["counts"] = {
        "molecules": sum(manifest["molecules"].values()),
        "spectra": sum(m["spectra"] for m in manifest["models"].values()),
    }
    manifest["checkpoint"] = CHECKPOINTS
    shutil.copyfile(REFERENCE / "CITATIONS.md", output / "CITATIONS.md")
    shutil.copyfile(REFERENCE / "dataset-license.md", output / "LICENSE.md")
    for model, counts in manifest["models"].items():
        manifest["table_rows"][f"{model.lower()}/train"] = counts["spectra"]
    (output / "README.md").write_text(dataset_card(manifest))
    (output / "provenance").mkdir(exist_ok=True)
    shutil.copyfile(work / "sources.json", output / "provenance/source_snapshots.json")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    digests = {part["path"]: part["sha256"] for part in manifest["parts"]}
    checksums = output / "SHA256SUMS"
    with checksums.open("w") as stream:
        for file in sorted(output.rglob("*")):
            if file.is_file() and file != checksums:
                name = file.relative_to(output).as_posix()
                stream.write(f"{digests.get(name) or sha256(file)}  {name}\n")
