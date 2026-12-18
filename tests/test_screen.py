import csv
import io
from multiprocessing import get_context

import pytest

pytest.importorskip("rdkit")
from myopic_mces.filter_MCES import filter2
from myopic_mces.graph import construct_graph
from rdkit import Chem

from auric.screen import distance, pipeline
from auric.screen.bounds import Bounds
from auric.screen.chemistry import Benchmark, Structure, canonicalize
from auric.screen.distance import Screen, Verdict, interpret
from auric.screen.pipeline import (
    decide_block,
    distinct_graphs,
    init_screen,
    plan_block,
    screen_stage,
    write_stage,
)
from auric.screen.prepare import (
    Candidate,
    Representatives,
    write_candidates,
)


def test_exclusions_and_stereochemistry(tmp_path):
    msg = tmp_path / "msg.tsv"
    msg.write_text("smiles\tfold\nCCO\ttrain\nC[C@H](F)Cl\tval\nc1ccccc1\ttest\n")
    reference = Benchmark.load(msg)
    for smiles in [
        "OCC",
        "C[C@@H](F)Cl",
        "c1ccccc1",
        "CCC.Cl",
        "[13CH4]",
        "CC(=O)Cl",
        "COOC",
        "C=CO",
    ]:
        assert reference.eligible(smiles) is None
    assert reference.eligible("CC(=O)O")
    left = canonicalize("C[C@H](Br)I")
    right = canonicalize("C[C@@H](Br)I")
    assert left.graph == right.graph and left.smiles != right.smiles


def test_fingerprint_exclusion_without_connectivity_match():
    reference = Benchmark()
    from rdkit import Chem

    from auric.screen.chemistry import fingerprints

    morgan, paths = fingerprints(Chem.MolFromSmiles("CCC"))
    reference.morgan.add(morgan)
    assert reference.eligible("CCC") is None
    reference.morgan.clear()
    reference.paths.add(paths)
    assert reference.eligible("CCC") is None


def test_bridged_groups_keep_first_representative():
    groups = Representatives()
    a, b = Structure("A", "a", "X"), Structure("B", "b", "Y")
    groups.add(a, 1, "chembl:1")
    groups.add(b, 4, "mine:2")
    groups.add(Structure("C", "a", "Y"), 8, "chebi:3")
    groups.add(Structure("D", "b", ""), 8, "chebi:4")
    assert [group for group in groups.groups if group] == [
        Candidate(a, 13, ["chembl:1", "mine:2", "chebi:3", "chebi:4"])
    ]


@pytest.mark.parametrize(
    ("mode", "distance", "elapsed", "expected"),
    [
        (1, 9.5, 1, Verdict.ANALOG),
        (1, 10, 1, Verdict.SEPARATED),
        (2, 11, 50, Verdict.INCONCLUSIVE),
        (2, 11, 1, Verdict.SEPARATED),
        (5, 9, 60, Verdict.ANALOG),
        (5, 10, 60, Verdict.INCONCLUSIVE),
        (6, -1, 60, Verdict.INCONCLUSIVE),
        (1, float("nan"), 1, Verdict.INCONCLUSIVE),
    ],
)
def test_solver_status(mode, distance, elapsed, expected):
    assert interpret(distance, mode, elapsed, 60) == expected


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        pytest.param("CC", "CN", 2, id="B1-surplus-bond-classes"),
        pytest.param("C=C", "CCO", 1.5, id="B2-bond-order"),
        pytest.param("CC", "C#C", 2, id="B3-weighted-degrees"),
    ],
)
def test_each_bound_can_be_strongest(left, right, expected):
    bounds = Bounds([left, right]).lower_bounds([left, right])
    assert bounds.tolist() == [[0, expected], [expected, 0]]


def test_vector_bounds_and_boundary():
    queries = ["C" * 10, "C" * 12, "C" * 14]
    assert Bounds(["CC"]).lower_bounds(queries).ravel().tolist() == [8, 10, 12]
    screen = Screen(["CC"])
    assert screen.classify_batch(queries) == bytes([1, 0, 0])
    screen = Screen(["CCO"])
    queries = ["CCO", "CCN"]
    assert screen.classify_batch(queries) == bytes([1, 1])


def test_neighborhood_bound_matches_reference():
    tests = ["CC", "C=O", "N#CC#N", "c1ccccc1O", "CC(=O)O"]
    profiles = Screen(tests).neighborhoods
    for query in [*tests, "CC(C)(C)C", "CC(Cl)(Cl)F", "C1=CCCC1", "O=S(=O)(C)C"]:
        profile = profiles.encode(Chem.MolFromSmiles(query))
        for reference, target in zip(tests, profiles.test, strict=True):
            expected = filter2(construct_graph(query), construct_graph(reference))
            assert profile.lower_bound(target) == expected


def test_neighborhood_at_ten_skips_integer_program(monkeypatch):
    screen = Screen(["c1ccccc1O"])
    plan = screen.shortlist(["C=O"])
    assert plan[0].tolist() == [0]
    monkeypatch.setattr(distance, "compare", lambda *_: pytest.fail("Unnecessary integer program"))
    assert screen.classify_batch(["C=O"], plan) == bytes([Verdict.SEPARATED])


def test_increasing_bounds_and_first_witness(monkeypatch):
    screen = Screen(["CCCC", "CC", "CCC", "C" * 12])
    plan = screen.shortlist(["CC"])
    assert plan[0].tolist() == [1, 2, 0]
    calls = []

    def compare(query, test):
        calls.append(len(test))
        return Verdict.INCONCLUSIVE if len(test) == 2 else Verdict.ANALOG

    monkeypatch.setattr(distance, "compare", compare)
    assert screen.classify_batch(["CC"], plan) == bytes([Verdict.ANALOG])
    assert calls == [2, 3]


def test_retry_limits_and_no_decision_on_timeout(tmp_path, monkeypatch):
    limits = []

    def time_out(*args, solver_options, **kwargs):
        limits.append(solver_options["timeLimit"])
        assert solver_options["threads"] == 1
        return 10, 5

    monkeypatch.setattr(distance, "MCES_ILP", time_out)
    init_screen(["CC"])
    block = plan_block((tmp_path, ["CCC"]))
    with pytest.raises(RuntimeError, match="Cannot certify"):
        decide_block(block)
    assert limits == [60, 900, 7200]
    assert not block.path.exists()


def test_distinct_graph_sharing_and_resume(tmp_path):
    structures = [canonicalize(s) for s in ["C[C@H](F)Cl", "C[C@@H](F)Cl", "C" * 12]]
    path = tmp_path / "primary.tsv"
    write_candidates(path, [Candidate(s, 1, []) for s in structures], ("moses",))
    assert len(list(distinct_graphs(path))) == 2
    with get_context("spawn").Pool(1, init_screen, (["CC"],)) as pool:
        decisions = screen_stage(path, tmp_path, pool)
        assert decisions == screen_stage(path, tmp_path, pool)
    text = io.StringIO()
    write_stage(
        path,
        decisions,
        csv.writer(text),
        csv.writer(io.StringIO()),
        csv.writer(io.StringIO()),
        {},
        0,
    )
    assert [row[3] for row in csv.reader(io.StringIO(text.getvalue()))] == ["test", "test", "train"]


def test_most_expensive_blocks_run_first(tmp_path, monkeypatch):
    class RecordingPool:
        imap = staticmethod(map)

        def imap_unordered(self, function, tasks):
            self.costs = [task.cost for task in tasks]
            return map(function, tasks)

    init_screen(["CC", "CCC"])
    path = tmp_path / "primary.tsv"
    molecules = ["C" * 15, "C" * 12, "CC"]
    write_candidates(path, [Candidate(canonicalize(s), 1, []) for s in molecules], ("moses",))
    monkeypatch.setattr(pipeline, "graph_blocks", lambda graphs: ([s] for s in graphs))
    pool = RecordingPool()
    results = screen_stage(path, tmp_path, pool)
    assert pool.costs == [2, 1, 0]
    assert [results[s] for s in molecules] == [0, 1, 1]


def test_detect_flipped_cached_verdict(tmp_path):
    init_screen(["CC"])
    task = tmp_path, ["C" * 12]
    _, result = decide_block(plan_block(task))
    assert result == bytes([Verdict.SEPARATED])
    (path,) = tmp_path.glob("*/*")
    path.write_bytes(path.read_bytes()[:-1] + bytes([Verdict.ANALOG]))
    with pytest.raises(ValueError, match="Corrupt MCES"):
        decide_block(plan_block(task))
