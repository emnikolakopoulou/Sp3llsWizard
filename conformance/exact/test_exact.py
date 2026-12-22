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

from . import branch_and_bound, brute_force, incremental, state_merging
from .declare import (
    AltPrecedence, AtMost1, End, UnknownLabelError, build_constraints,
    declare_cost, read_pnml,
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
