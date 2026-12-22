"""Tests for the exact methods. Run from the repository root:

    python -m pytest conformance/exact

Every faster method must return exactly what brute force returns: the same
minimum cost, the same tied realizations in the same order, and the same
violation messages.
"""

from itertools import product
import json
from pathlib import Path

import pytest

from . import branch_and_bound, brute_force, incremental, silent, state_merging
from .declare import (
    AltPrecedence, AtMost1, End, UnknownLabelError, build_constraints,
    declare_cost, keep_best, read_pnml,
)


METHODS = [incremental, branch_and_bound, state_merging]
FIG1 = Path(__file__).resolve().parents[1] / "wnsample" / "sketch"


# Controlled model: label A is either t1 (needs B before it) or t2 (needs D).
CONTROLLED_MAP = {"B": ["tB"], "D": ["tD"], "A": ["t1", "t2"], "E": ["tE"]}


def controlled_constraints():
    return [
        AltPrecedence(["tB"], ["t1"]),
        AltPrecedence(["tD"], ["t2"]),
        AltPrecedence(["t1", "t2"], ["tE"]),
    ]


def all_template_constraints():
    # End and AtMost1 keep extra state, which state merging must include.
    return [End(["t1"]), AtMost1(["t1"]), AltPrecedence(["tB"], ["t1"])]


def assert_all_methods_agree(transitions_map, make_constraints, alphabet, max_length):
    for length in range(max_length + 1):
        for labels in product(alphabet, repeat=length):
            expected = brute_force.align_trace(list(labels), transitions_map, make_constraints())
            for method in METHODS:
                actual = method.align_trace(list(labels), transitions_map, make_constraints())
                assert actual == expected, (method.__name__, labels)


# --- Brute force: the reference --------------------------------------------

def test_brute_force_picks_the_cheapest_interpretation():
    cost, realizations, details = brute_force.align_trace(
        ["B", "A", "E"], CONTROLLED_MAP, controlled_constraints()
    )
    assert (cost, realizations, details) == (0, [("tB", "t1", "tE")], [[]])


def test_brute_force_keeps_all_ties():
    cost, realizations, _ = brute_force.align_trace(
        ["A", "A"], {"A": ["t1", "t2"]}, [AtMost1(["t1"])]
    )
    assert cost == 0
    assert realizations == [("t1", "t2"), ("t2", "t1"), ("t2", "t2")]


def test_end_is_judged_only_at_the_end():
    assert declare_cost(["t1", "tB"], [End(["t1"])])[0] == 1
    assert declare_cost(["tB", "t1"], [End(["t1"])])[0] == 0
    assert declare_cost([], [End(["t1"])]) == (1, ["[pos END] End missing (id t1)"])


# --- The faster methods give exactly the brute-force answer -----------------

def test_all_methods_agree_on_the_controlled_model():
    assert_all_methods_agree(CONTROLLED_MAP, controlled_constraints, "ABDE", 5)


def test_all_methods_agree_with_every_template():
    assert_all_methods_agree({"A": ["t1", "t2"], "B": ["tB"]}, all_template_constraints, "AB", 6)


def test_all_methods_agree_with_three_ids_in_reversed_order():
    # Tie order follows the order of the transition map, whatever it is.
    transitions_map = {**CONTROLLED_MAP, "A": ["t3", "t2", "t1"]}
    assert_all_methods_agree(transitions_map, controlled_constraints, "ABDE", 4)


def test_all_methods_agree_on_sp3llswizard_fig1():
    transitions_map, _ = read_pnml(FIG1 / "FIG1.pnml")
    spec = json.loads((FIG1 / "FIG1.json").read_text("utf-8"))
    spec["transitionsMap"] = transitions_map

    cost, realizations, _ = brute_force.align_trace(
        ["A", "B", "B", "D"], transitions_map, build_constraints(spec)
    )
    assert cost == 1 and len(realizations) == 5

    assert_all_methods_agree(transitions_map, lambda: build_constraints(spec), "ABD", 4)


@pytest.mark.parametrize("method", [brute_force, *METHODS], ids=lambda m: m.__name__)
def test_unknown_labels_are_rejected(method):
    with pytest.raises(UnknownLabelError) as error:
        method.align_trace(["X", "A", "X", "Y"], CONTROLLED_MAP, controlled_constraints())
    assert error.value.labels == ("X", "Y")


@pytest.mark.parametrize("method", [brute_force, *METHODS], ids=lambda m: m.__name__)
def test_the_given_constraints_are_not_changed(method):
    constraints = controlled_constraints()
    method.align_trace(["B", "A", "E"], CONTROLLED_MAP, constraints)
    assert all(c.pos == -1 and c.msg == [] for c in constraints)


def test_state_merging_handles_long_traces():
    # 1,500 events: longer than Python's recursion limit, and 2^500 interpretations.
    labels = ["B", "A", "E"] * 500
    cost, realizations, _ = state_merging.align_trace(labels, CONTROLLED_MAP, controlled_constraints())
    assert cost == 0 and len(realizations) == 1


# --- Reading Sp3llsWizard specifications ------------------------------------

def test_unknown_template_is_rejected():
    spec = {"transitionsMap": CONTROLLED_MAP,
            "constraints": [{"template": "AtMostOne", "parameters": [["t1"]]}]}
    with pytest.raises(ValueError, match="AtMostOne"):
        build_constraints(spec)


def test_strict_ids_rejects_labels_and_accepts_silent_ids():
    # "--symbols labels" output writes A instead of t1: A would merge t1 and t2.
    spec = {"transitionsMap": CONTROLLED_MAP,
            "constraints": [{"template": "AlternatePrecedence", "parameters": [["tB"], ["A"]]}]}
    with pytest.raises(ValueError, match="'A'"):
        build_constraints(spec, strict_ids=True)

    # tau1 is silent: not in the label map, but listed in "tasks".
    spec = {"transitionsMap": CONTROLLED_MAP, "tasks": ["t1", "tB", "tau1"],
            "constraints": [{"template": "AlternatePrecedence", "parameters": [["t1"], ["tau1"]]}]}
    assert build_constraints(spec, strict_ids=True)[0].Y == {"tau1"}


def test_read_pnml_splits_visible_and_silent_transitions():
    transitions_map, silent_ids = read_pnml(FIG1 / "FIG1.pnml")
    assert transitions_map == {"A": ["t1"], "B": ["t5", "t2", "t3"], "D": ["t6"]}
    assert silent_ids == []


# --- Silent transitions -------------------------------------------------------
#
# Tiny nets written as Sp3llsWizard translates them (one constraint per place):
# start place -> Atmost1(postset), end place -> End(preset),
# other place -> AlternatePrecedence(preset, postset).

SEQUENCE_MAP = {"A": ["tA"], "B": ["tB"]}
MIXED_MAP = {"S": ["tS"], "A": ["t1", "t2"], "E": ["tE"]}


def sequence_constraints():
    # start -> tA -> p1 -> tau -> p2 -> tB -> end
    return [AtMost1(["tA"]), AltPrecedence(["tA"], ["tau"]),
            AltPrecedence(["tau"], ["tB"]), End(["tB"])]


def loop_constraints():
    # start -> tA -> p1 -> tau1 -> p2 -> tB -> end, and a silent loop p2 -> tau2 -> p1
    return [AtMost1(["tA"]), AltPrecedence(["tA", "tau2"], ["tau1"]),
            AltPrecedence(["tau1"], ["tau2", "tB"]), End(["tB"])]


def mixed_constraints():
    # start -> tS -> p1; p1 -> t1 (A) -> p2; p1 -> tau -> p3 -> t2 (A) -> p2; p2 -> tE -> end
    return [AtMost1(["tS"]), AltPrecedence(["tS"], ["t1", "tau"]),
            AltPrecedence(["tau"], ["t2"]), AltPrecedence(["t1", "t2"], ["tE"]), End(["tE"])]


TINY_NETS = [
    ("sequence", SEQUENCE_MAP, ["tau"], sequence_constraints, "AB"),
    ("loop", SEQUENCE_MAP, ["tau1", "tau2"], loop_constraints, "AB"),
    ("mixed", MIXED_MAP, ["tau"], mixed_constraints, "SAE"),
]


def silent_brute_force(trace_labels, transitions_map, silent_ids, constraints, m):
    """Reference: every ID choice with every silent sequence of length 0..m in
    every gap, each replayed separately. Exact for that m, but very slow."""
    fillers = [f for length in range(m + 1) for f in product(silent_ids, repeat=length)]
    results = []
    for ids in brute_force.generate_realizations(trace_labels, transitions_map):
        for gaps in product(fillers, repeat=len(trace_labels) + 1):
            realization = list(gaps[0])
            for transition_id, gap in zip(ids, gaps[1:]):
                realization += [transition_id, *gap]
            cost, details = declare_cost(realization, constraints)
            results.append((cost, tuple(realization), details))
    return keep_best(results)


def revisits_state_in_a_gap(realization, silent_ids, constraints):
    """True if the silent steps of some gap visit a constraint state twice."""
    table = silent.StateTable(constraints)
    key = table.start_key
    seen = {key}
    for transition_id in realization:
        key, _ = table.step(key, transition_id)
        if transition_id in silent_ids:
            if key in seen:
                return True
            seen.add(key)
        else:
            seen = {key}
    return False


@pytest.mark.parametrize("name, transitions_map, silent_ids, make_constraints, alphabet",
                         TINY_NETS, ids=[net[0] for net in TINY_NETS])
def test_silent_matches_brute_force_without_detours(name, transitions_map, silent_ids, make_constraints, alphabet):
    # m = 3 contains every silent path of these nets that does not repeat a state.
    for length in range(3):
        for labels in product(alphabet, repeat=length):
            cost, realizations, details = silent_brute_force(
                list(labels), transitions_map, silent_ids, make_constraints(), 3)
            keep = [i for i, r in enumerate(realizations)
                    if not revisits_state_in_a_gap(r, silent_ids, make_constraints())]
            expected = (cost, [realizations[i] for i in keep], [details[i] for i in keep])

            actual = silent.align_trace(list(labels), transitions_map, silent_ids, make_constraints())
            assert actual == expected, (name, labels)


def test_a_hidden_silent_step_is_found():
    assert brute_force.align_trace(["A", "B"], SEQUENCE_MAP, sequence_constraints())[0] == 1
    assert silent.align_trace(["A", "B"], SEQUENCE_MAP, ["tau"], sequence_constraints()) == (
        0, [("tA", "tau", "tB")], [[]])


def test_a_silent_loop_gives_finitely_many_answers():
    # Going round the loop (tau1 tau2 tau1) costs nothing but revisits a state.
    cost, realizations, _ = silent.align_trace(["A", "B"], SEQUENCE_MAP, ["tau1", "tau2"], loop_constraints())
    assert (cost, realizations) == (0, [("tA", "tau1", "tB")])


def test_silent_steps_can_create_extra_ties():
    # Without silent steps only t1 fits; with them, tau followed by t2 fits too.
    cost, realizations, _ = silent.align_trace(["S", "A", "E"], MIXED_MAP, ["tau"], mixed_constraints())
    assert (cost, realizations) == (0, [("tS", "t1", "tE"), ("tS", "tau", "t2", "tE")])


def test_without_silent_ids_it_equals_brute_force():
    for length in range(5):
        for labels in product("ABDE", repeat=length):
            assert silent.align_trace(list(labels), CONTROLLED_MAP, [], controlled_constraints()) == \
                brute_force.align_trace(list(labels), CONTROLLED_MAP, controlled_constraints())


def test_silent_input_checks():
    with pytest.raises(UnknownLabelError):
        silent.align_trace(["A", "X"], SEQUENCE_MAP, ["tau"], sequence_constraints())
    with pytest.raises(ValueError, match="tA"):
        silent.align_trace(["A"], SEQUENCE_MAP, ["tA"], sequence_constraints())
