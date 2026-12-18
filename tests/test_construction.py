"""Exercise construction with tiny examples of all source formats."""

import gzip
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq
import pytest

from auric import ENERGIES, fetch
from auric.files import sha256
from auric.release import assemble, dataset_card
from auric.simulate import PROTON_MASS, Spectrum, select_peaks
from auric.simulate.inputs import index, index_manifest
from auric.simulate.predict import CHECKPOINTS, completed, run_shard

pytest.importorskip("rdkit")
from auric.screen import pipeline, prepare
from auric.screen.selection import normalize, representatives
from auric.screen.sources import CSU, Record, source_paths


def test_representative_choice_and_inchi_fallback():
    rows = [
        Record("CCO", "Z"),
        Record("OCC", "B"),
        Record("*C", "D"),
        Record("", "C", "InChI=1S/CH4/h1H4"),
    ]
    assert list(representatives(map(normalize, rows))) == [Record("C", "C"), Record("CCO", "B")]


def test_mine_preserves_membership_and_inventory_order(monkeypatch):
    monkeypatch.setattr(fetch, "inventories", lambda db: iter([["B", "A"]]))

    def request(url, data):
        if url.endswith("core"):
            return [{"_id": "A", "SMILES": "CO"}, None]
        return [{"_id": "B", "SMILES": "CC"}]

    monkeypatch.setattr(fetch, "request", request)
    assert [(row["database"], row["_id"]) for row in fetch.mine_rows()] == [
        (s, i) for s in ("kegg", "ecocyc", "ymdb") for i in ("B", "A")
    ]


def example_sources(root: Path):
    config = root / "example.toml"
    config.write_text((Path(__file__).parents[1] / "config.example.toml").read_text())
    inputs = root / "inputs"
    inputs.mkdir()
    (inputs / "MassSpecGym1.5.tsv").write_text("fold\tsmiles\ntrain\tCO\nval\tCN\ntest\tCC\n")
    (inputs / "moses.csv").write_text(
        "SMILES,SPLIT\nCO,train\nCCCC,train\nCC(=O)Oc1ccccc1C(=O)O,train\n"
    )
    with ZipFile(inputs / "coconut.zip", "w") as out:
        out.writestr("coconut.csv", "canonical_smiles,identifier\nCC(=O)Oc1ccccc1C(=O)O,CNP1\n")
    with ZipFile(inputs / "dsstox.zip", "w") as out:
        out.writestr("1.csv", "SMILES,DTXSID\nCC(=O)Nc1ccc(O)cc1,DTXSID1\n")
        out.writestr("DSSToxCCDdump.csv", "SMILES,DTXSID\nCCC,ignored\n")
    with ZipFile(inputs / "hmdb_metabolites.zip", "w") as out:
        out.writestr(
            "hmdb_metabolites.xml",
            '<hmdb xmlns="urn:hmdb"><metabolite><accession>HM1</accession><smiles>CC(=O)Nc1ccc(O)cc1</smiles></metabolite></hmdb>',
        )
    (inputs / "MassSpecGym_molecules_MCES2_disjoint_with_test_fold_4M.tsv").write_text(
        "smiles\nC[C@H](O)CCCCCCCCCCC\n"
    )
    (inputs / "MassSpecGym1.5_pretraining_molecules_2.5M_tani070.txt").write_text(
        "C [C@@H] ( O ) C C C C C C C C C C C\t1 2\n"
    )
    with closing(sqlite3.connect(inputs / "chembl_37.db")) as db:
        db.executescript("""
            CREATE TABLE molecule_dictionary (molregno INTEGER, chembl_id TEXT);
            CREATE TABLE compound_structures (molregno INTEGER, canonical_smiles TEXT);
            INSERT INTO molecule_dictionary VALUES (1,'CHEMBL1'),(2,'CHEMBL2');
            INSERT INTO compound_structures VALUES (1,'CC(=O)Oc1ccccc1C(=O)O'),(2,'CCCCCCCCCCCCO');
        """)
    with gzip.open(inputs / "mine.jsonl.gz", "wt") as out:
        out.write(json.dumps({"database": "kegg", "_id": "id1", "SMILES": "CCCCCCCCCCCCO"}) + "\n")
        out.write(
            json.dumps({"database": "kegg", "_id": "id2", "SMILES": "C1=CC2=CC(=C1)C2COCCc1ccccc1"})
            + "\n"
        )
    with gzip.open(inputs / "chebi-254-structures.tsv.gz", "wt") as out:
        out.write(
            "compound_id\tsmiles\tstandard_inchi\tdefault_structure\n13\tCCCCCCCCCCCCN\t\ttrue\n13\tCCC\t\tfalse\n"
        )
    with closing(sqlite3.connect(inputs / "csu_ms2_db.db")) as db:
        for table in CSU.values():
            db.execute(f'CREATE TABLE "{table}" (smiles TEXT)')
        db.execute("INSERT INTO BloodexpDB VALUES ('CCCCCCCCCCCCF')")
        db.commit()
    return source_paths(config)


class ExampleModel:
    def simulate(self, inputs):
        for mol in inputs:
            if mol.canonical_smiles.endswith("N"):
                yield "skipped"
            else:
                yield [
                    Spectrum(
                        nce * (mol.exact_mass + PROTON_MASS) / 500,
                        np.array([20.0, 30.0]),
                        np.array([1.0, 0.5]),
                    )
                    for nce in ENERGIES
                ]


@pytest.fixture
def simulated_work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sources = example_sources(tmp_path)
    work = tmp_path / "work"
    monkeypatch.setattr(
        prepare, "checksums", lambda _: {"massspecgym": sha256(sources["massspecgym"])}
    )
    for module in (prepare, pipeline):
        monkeypatch.setattr(module, "TEST_HASH", hashlib.sha256(b"CC\n").hexdigest())
    prepare.prepare(sources, work, workers=1)
    pipeline.screen(work, workers=1)
    for model in CHECKPOINTS:
        index(work, model, shard_size=2)
        parts = index_manifest(work, model)["parts"]
        for i, part in reversed(list(enumerate(parts))):
            run_shard(work / model, i, part, ExampleModel())
    return work


def test_inconsistent_exclusions_leave_no_partial_release(simulated_work):
    work = simulated_work
    output = Path("result")
    shard = work / "FraGNNet/00002.json"
    original = shard.read_text()
    record = json.loads(original)
    assert record["failures"] == {"0": "skipped"}
    record["failures"] = {"1": "skipped"}
    shard.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="retained inputs"):
        assemble(work, output)
    assert not output.exists()
    shard.write_text(original)
    output.mkdir()
    assemble(work, output)
    assert (output / "SHA256SUMS").is_file()
    with pytest.raises(ValueError, match="empty output"):
        assemble(work, output)


def test_sources_to_hugging_face(simulated_work):
    work = simulated_work
    output = Path("result")
    assemble(work, output)
    card = (output / "README.md").read_text()
    for target in ("manifest.json", "provenance/source_snapshots.json", "LICENSE.md"):
        assert f"]({target})" in card
        assert (output / target).is_file()

    def table(name):
        return pq.read_table(output / f"data/{name}-00000.parquet").to_pylist()

    train = table("molecules/train")
    test = table("molecules/test")
    assert len(test) == 1 and test[0]["smiles"] == "CCCC"
    assert test[0]["glacier_index"] is None and test[0]["fragnnet_index"] is None
    assert len(train) == 7 and train[0]["sources"] == "moses,coconut"
    assert train[1]["sources"] == "dsstox,hmdb"
    assert train[2]["glacier_index"] != train[3]["glacier_index"]
    assert train[2]["fragnnet_index"] == train[3]["fragnnet_index"]
    assert train[4]["sources"] == "chembl,mine"
    links = {row["record_id"]: row["molecule_id"] for row in table("accessions/records")}
    assert links["CHEMBL1"] == links["CNP1"] == train[0]["molecule_id"]
    assert links["kegg:id1"] == links["CHEMBL2"] == train[4]["molecule_id"]
    assert links["BloodexpDB_1"] == train[-1]["molecule_id"]
    for model, n in (("glacier", 6), ("fragnnet", 5)):
        assert table("exclusions/" + model) == [
            {"molecule_id": train[-2]["molecule_id"], "reason": "skipped"}
        ]
        assert train[-2][model + "_index"] == -1
        rows = table(model + "/train")
        assert len(rows) == n * 8
        assert [r["prediction_index"] for r in rows] == [i // 8 for i in range(n * 8)]
        assert [r["normalized_collision_energy"] for r in rows] == list(ENERGIES) * n
        assert train[-1][model + "_index"] == n - 1
    assert table("rejected_structures/records")[0]["plausibility_rules"] == "anti_bredt"
    assert json.loads((output / "manifest.json").read_text())["molecules"] == {
        "train": 7,
        "test": 1,
    }
    for line in (output / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        assert digest == sha256(output / name)
    part = index_manifest(work, "FraGNNet")["parts"][0]
    (work / "FraGNNet" / "00000.arrow").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        completed(work / "FraGNNet", 0, part)


def test_peak_selection():
    mz = np.array([3, 0, 1, 2, 5, 4, 6, np.nan])
    intensity = np.array([3, 10, 1, 2, 1000, 4, 5, 10])
    selected, weights = select_peaks(mz, intensity, sparse=True)
    assert selected.tolist() == [2, 3, 4, 5, 6]
    assert weights.max() == 1
    selected, _ = select_peaks(mz, intensity, sparse=False)
    assert selected.tolist() == [1, 2, 3, 4, 5, 6]


def test_empty_splits_omitted_from_card():
    card = dataset_card(
        {"table_rows": {"molecules/train": 1, "molecules/test": 0, "exclusions/glacier": 1}}
    )
    assert "split: test" not in card
    assert "split: glacier" in card
    assert "split: fragnnet" not in card
    assert "config_name: rejected_structures" not in card


def test_api_download_is_reproducible_and_preserves_original_ids(tmp_path, monkeypatch):
    row = {"database": "kegg", "_id": "123", "SMILES": "CCC"}
    monkeypatch.setattr(fetch, "mine_rows", lambda: iter([row]))
    paths = [tmp_path / "first.gz", tmp_path / "second.gz"]
    for path in paths:
        fetch.fetch_mine(path)
        with gzip.open(path, "rt") as stream:
            assert json.load(stream) == row
    assert sha256(paths[0]) == sha256(paths[1])
    with pytest.raises(FileExistsError):
        fetch.fetch_mine(paths[0])
