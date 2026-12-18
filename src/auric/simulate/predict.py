"""Generate spectra for one or more independently schedulable input shards."""

import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa

from .. import ADDUCT, ENERGIES
from ..files import atomic_output, check_file, sha256
from . import PROTON_MASS, Molecule, Spectrum
from .config import ModelFiles
from .inputs import index_manifest, shard_inputs

CHECKPOINTS = {
    "GLACIER": "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11",
    "FraGNNet": "23fc84996470152a2f871de1911c656bbd22957b00549bbdc49693f39ac458a8",
}
FRAGNNET_CONFIG = "ee045117a0edb2a553b6b787664a14348b009aa4aea4dba56681aead96f346ad"
PEAKS = pa.list_(pa.field("element", pa.float32()))
SCHEMA = pa.schema(
    [
        ("prediction_index", pa.int64()),
        ("canonical_smiles", pa.string()),
        ("inchikey", pa.string()),
        ("formula", pa.string()),
        ("exact_mass", pa.float64()),
        ("heavy_atoms", pa.uint16()),
        ("adduct", pa.string()),
        ("normalized_collision_energy", pa.float32()),
        ("collision_energy_ev", pa.float32()),
        ("precursor_mz", pa.float32()),
        ("mz", PEAKS),
        ("intensity", PEAKS),
    ]
)


def describe(smiles: str, model: str) -> Molecule | str:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        return "invalid_smiles"
    if model == "GLACIER":
        mol = Chem.RemoveHs(mol)
        if mol.GetNumAtoms() > 100:
            return "too_many_heavy_atoms"
        try:
            Chem.Kekulize(Chem.Mol(mol), clearAromaticFlags=True)
        except ValueError:
            return "glacier_kekulization_failed"
    mass = Descriptors.ExactMolWt(mol)
    if model == "FraGNNet":
        if mass > 999:
            return "exact_mass_gt_999"
        if mol.GetNumHeavyAtoms() > 128:
            return "too_many_heavy_atoms"
    key = Chem.MolToInchiKey(mol)
    if model == "GLACIER" and not key:
        return "canonicalization_failed"
    return Molecule(smiles, key, rdMolDescriptors.CalcMolFormula(mol), mass, mol.GetNumHeavyAtoms())


def spectrum_batch(inputs: list[Molecule], spectra: list[Spectrum], first: int) -> pa.RecordBatch:
    n = len(inputs)
    width = len(ENERGIES)
    if len(spectra) != n * width:
        raise ValueError("Expected eight spectra per input")
    columns = {"prediction_index": np.repeat(np.arange(first, first + n), width)}
    for name in Molecule._fields:
        columns[name] = np.repeat([getattr(m, name) for m in inputs], width)
    columns["adduct"] = [ADDUCT] * len(spectra)
    columns["normalized_collision_energy"] = np.tile(ENERGIES, n)
    columns["collision_energy_ev"] = [s.energy_ev for s in spectra]
    columns["precursor_mz"] = columns["exact_mass"] + PROTON_MASS
    if not np.allclose(
        columns["collision_energy_ev"],
        columns["precursor_mz"] * columns["normalized_collision_energy"] / 500,
        atol=1e-5,
    ):
        raise ValueError("Prediction order or collision energy differs from the AURIC grid")
    for name in ("mz", "intensity"):
        columns[name] = [getattr(s, name) for s in spectra]
    if any(len(s.mz) != len(s.intensity) for s in spectra):
        raise ValueError("Unequal peak array lengths")
    return pa.record_batch(columns, schema=SCHEMA)


def predicted_batches(
    simulator, model: str, smiles: list[str], failures: dict[int, str]
) -> Iterator[pa.RecordBatch]:
    first = 0
    for start in range(0, len(smiles), 200):
        inputs = {}
        for i, s in enumerate(smiles[start : start + 200], start):
            value = describe(s, model)
            if isinstance(value, str):
                failures[i] = value
            else:
                inputs[i] = value
        if not inputs:
            continue
        rows = []
        retained = []
        for (i, molecule), result in zip(
            inputs.items(), simulator.simulate(list(inputs.values())), strict=True
        ):
            if isinstance(result, str):
                failures[i] = result
            else:
                if len(result) != len(ENERGIES):
                    raise ValueError("Incomplete collision energy grid")
                retained.append(molecule)
                rows.extend(result)
        if retained:
            yield spectrum_batch(retained, rows, first)
            first += len(retained)


def completed(root: Path, shard: int, part: dict) -> dict:
    record = json.loads((root / f"{shard:05d}.json").read_text())
    if record["input"] != part["sha256"] or record["weights"] != CHECKPOINTS[root.name]:
        raise ValueError(f"Different inputs or weights for {root.name} shard {shard}")
    if root.name == "FraGNNet" and record.get("config") != FRAGNNET_CONFIG:
        raise ValueError(f"Different FraGNNet configuration for shard {shard}")
    check_file(root / f"{shard:05d}.arrow", record["sha256"])
    return record


def run_shard(root: Path, shard: int, part: dict, simulator) -> None:
    smiles = shard_inputs(root, shard, part)
    failures = {}
    target = root / f"{shard:05d}.arrow"
    options = pa.ipc.IpcWriteOptions(compression="zstd")
    with atomic_output(target) as tmp, pa.ipc.new_file(str(tmp), SCHEMA, options=options) as writer:
        for batch in predicted_batches(simulator, root.name, smiles, failures):
            writer.write_batch(batch)
    result = {
        "input": part["sha256"],
        "weights": CHECKPOINTS[root.name],
        "sha256": sha256(target),
        "failures": failures,
    }
    if root.name == "FraGNNet":
        result["config"] = FRAGNNET_CONFIG
    with atomic_output(root / f"{shard:05d}.json") as tmp:
        tmp.write_text(json.dumps(result) + "\n")


def predict(
    work: Path,
    model: str,
    shard: int | None,
    files: ModelFiles,
    device: str,
    batch_size: int | None,
) -> None:
    check_file(files.checkpoint, CHECKPOINTS[model])
    if model == "FraGNNet":
        check_file(files.checkpoint.with_name("config.json"), FRAGNNET_CONFIG)

    from rdkit import rdBase

    index = index_manifest(work, model)
    if index["rdkit"] != rdBase.rdkitVersion:
        raise ValueError(f"Use RDKit {index['rdkit']} to match the {model} input index")
    parts = index["parts"]
    if shard is not None and not 0 <= shard < len(parts):
        raise ValueError(f"Unknown {model} shard {shard}")
    root = work / model
    pending = []
    for i in range(len(parts)) if shard is None else [shard]:
        if (root / f"{i:05d}.json").exists():
            completed(root, i, parts[i])
        else:
            pending.append(i)
    if not pending:
        return
    if model == "GLACIER":
        from .glacier import Glacier

        simulator = Glacier(files.checkpoint, device, batch_size or 64)
    else:
        from .fragnnet import FraGNNet

        simulator = FraGNNet(files.checkpoint, device, batch_size or 16, files.checkout)
    for i in pending:
        logging.info("Simulating %s shard %d of %d", model, i, len(parts))
        run_shard(root, i, parts[i], simulator)
