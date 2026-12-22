"""Shared parts of every method: the three Declare templates produced by
Sp3llsWizard, the cost of one transition-ID trace, and the input checks."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
import copy

from src.utils import petri_parser


Realization = tuple[str, ...]          # one transition ID per event
TransitionMap = Mapping[str, Sequence[str]]  # label -> transition IDs

SUPPORTED_TEMPLATES = ("End", "Atmost1", "AlternatePrecedence")


class UnknownLabelError(ValueError):
    """A trace contains labels that are not in the transition map."""

    def __init__(self, labels: Sequence[str]) -> None:
        self.labels = tuple(dict.fromkeys(labels))
        rendered = ", ".join(repr(label) for label in self.labels)
        super().__init__(f"Unknown label(s): {rendered}")


def check_labels(trace_labels: Sequence[str], transitions_map: TransitionMap) -> None:
    unknown = [label for label in trace_labels if label not in transitions_map]
    if unknown:
        raise UnknownLabelError(unknown)


# ---------------------------------------------------------------------------
# Templates. Each one reads the trace one transition ID at a time (step) and
# reports its violations at the end (result).

class AltPrecedence:
    """Every activator (postset) needs a target (preset) since the last one."""

    def __init__(self, target: Sequence[str], activator: Sequence[str]) -> None:
        self.X = set(target)
        self.Y = set(activator)
        self.waiting_target = True
        self.msg: list[str] = []
        self.pos = -1

    def step(self, t: str) -> None:
        self.pos += 1
        if self.waiting_target:
            if t in self.Y:
                ids_y = ",".join(sorted(self.Y))
                self.msg.append(f"[pos {self.pos}] AltPrec violated by (id {ids_y})")
            elif t in self.X:
                self.waiting_target = False
        elif t in self.Y:
            self.waiting_target = True

    def result(self) -> tuple[int, list[str]]:
        return len(self.msg), list(self.msg)


class AtMost1:
    """The transitions may occur at most once in total."""

    def __init__(self, alpha: Sequence[str]) -> None:
        self.X = set(alpha)
        self.count = 0
        self.msg: list[str] = []
        self.pos = -1

    def step(self, t: str) -> None:
        self.pos += 1
        if t in self.X:
            self.count += 1
            if self.count > 1:
                ids = ",".join(sorted(self.X))
                self.msg.append(f"[pos {self.pos}] AtMost1 repeated (id {ids})")

    def result(self) -> tuple[int, list[str]]:
        return len(self.msg), self.msg


class End:
    """The trace must end with one of the transitions. Judged only at the end."""

    def __init__(self, alpha: Sequence[str]) -> None:
        self.X = set(alpha)
        self.after_x = False
        self.bad_tail = False
        self.msg: list[str] = []
        self.pos = -1

    def step(self, t: str) -> None:
        self.pos += 1
        if t in self.X:
            self.after_x = True
            self.bad_tail = False
        elif self.after_x:
            self.bad_tail = True

    def result(self) -> tuple[int, list[str]]:
        ids = ",".join(sorted(self.X))
        if not self.after_x:
            self.msg.append(f"[pos END] End missing (id {ids})")
        elif self.bad_tail:
            self.msg.append(f"[pos {self.pos}] End violated (id {ids})")
        return len(self.msg), self.msg


Constraint = End | AtMost1 | AltPrecedence


# ---------------------------------------------------------------------------
# Building the constraints

def names_to_ids(names: Sequence[str], transitions_map: TransitionMap) -> list[str]:
    ids = []
    for name in names:
        ids.extend(transitions_map.get(name, [name]))
    return ids


def check_parameters_are_ids(spec_json) -> None:
    """Reject constraint parameters that are labels instead of transition IDs.

    With "--symbols labels" a repeated label A would stand for {t1, t2}, which
    merges exactly the transitions the check must keep apart. A parameter is
    accepted if it is an ID in the map, or listed in "tasks"/"transitions" and
    not a label itself (this covers silent transitions).
    """
    transitions_map = spec_json["transitionsMap"]
    mapped_ids = {tid for ids in transitions_map.values() for tid in ids}
    listed = set(spec_json.get("tasks", [])) | set(spec_json.get("transitions", []))

    for constraint_data in spec_json["constraints"]:
        for group in constraint_data["parameters"]:
            for name in group:
                is_label = name in transitions_map and name not in mapped_ids
                if name in mapped_ids or (name in listed and not is_label):
                    continue
                raise ValueError(
                    f"Constraint parameter {name!r} is not a transition ID. "
                    "Export Sp3llsWizard constraints with '--symbols ids'."
                )


def build_constraints(spec_json, strict_ids: bool = False) -> list[Constraint]:
    """Constraint objects from a Sp3llsWizard JSON with a "transitionsMap"."""
    transitions_map = spec_json["transitionsMap"]
    if strict_ids:
        check_parameters_are_ids(spec_json)

    constraints = []
    for constraint_data in spec_json["constraints"]:
        template = constraint_data["template"]
        parameters = [names_to_ids(p, transitions_map) for p in constraint_data["parameters"]]

        if template == "End":
            constraints.append(End(parameters[0]))
        elif template == "Atmost1":
            constraints.append(AtMost1(parameters[0]))
        elif template == "AlternatePrecedence":
            constraints.append(AltPrecedence(*parameters))
        else:
            raise ValueError(
                f"Unsupported Declare template {template!r}; "
                f"expected one of {', '.join(SUPPORTED_TEMPLATES)}"
            )
    return constraints


def read_pnml(pnml_path) -> tuple[dict[str, list[str]], list[str]]:
    """(label -> transition IDs, silent transition IDs) of a workflow net.

    Silent transitions are left out of the map: they never appear in a log.
    """
    transitions_map = defaultdict(list)
    silent_ids = []
    for transition in petri_parser.parse_wn_from_pnml(str(pnml_path))["transitions"]:
        if transition["is_tau"]:
            silent_ids.append(transition["id"])
        else:
            transitions_map[transition["name"]].append(transition["id"])
    return dict(transitions_map), silent_ids


# ---------------------------------------------------------------------------
# Cost

def final_cost(constraints: Sequence[Constraint]) -> tuple[int, list[str]]:
    """Total violations and messages of constraints that read a whole trace."""
    total, details = 0, []
    for constraint in constraints:
        violations, messages = constraint.result()
        total += violations
        details.extend(messages)
    return total, details


def declare_cost(realization: Sequence[str], constraints: Sequence[Constraint]) -> tuple[int, list[str]]:
    """Cost of one transition-ID trace, on fresh copies of the constraints."""
    fresh = copy.deepcopy(constraints)
    for transition_id in realization:
        for constraint in fresh:
            constraint.step(transition_id)
    return final_cost(fresh)


def keep_best(results) -> tuple[int | float, list[Realization], list[list[str]]]:
    """From (cost, realization, details) triples keep every minimum-cost one,
    in the given order."""
    best_cost: int | float = float("inf")
    best_realizations: list[Realization] = []
    best_details: list[list[str]] = []
    for cost, realization, details in results:
        if cost < best_cost:
            best_cost, best_realizations, best_details = cost, [realization], [details]
        elif cost == best_cost:
            best_realizations.append(realization)
            best_details.append(details)
    return best_cost, best_realizations, best_details
