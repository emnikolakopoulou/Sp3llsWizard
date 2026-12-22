"""Branch-and-bound: incremental branching, depth first, that stops a world
as soon as it is already worse than the best complete answer found so far.

AltPrecedence and AtMost1 violations can never be undone by later events;
End is only judged at the end. So the violations so far (without End) are a
lower bound on a world's final cost. A world whose bound is *greater* than the
best cost is dropped; equal bounds are kept, so no tie is lost.
Same answers as brute force.
"""

from collections.abc import Sequence
import copy

from .declare import (
    Constraint, End, Realization, TransitionMap, check_labels, final_cost,
)


def irreversible_cost(constraints: Sequence[Constraint]) -> int:
    """Violations already recorded; End is only judged at the end."""
    return sum(0 if isinstance(c, End) else len(c.msg) for c in constraints)


def align_trace(trace_labels: Sequence[str], transitions_map: TransitionMap, constraints: Sequence[Constraint]):
    """(minimum cost, all optimal realizations, their violation messages)."""
    check_labels(trace_labels, transitions_map)

    best_cost: int | float = float("inf")
    best_realizations: list[Realization] = []
    best_details: list[list[str]] = []

    def search(position: int, realization: Realization, states: list[Constraint]) -> None:
        nonlocal best_cost, best_realizations, best_details

        if position == len(trace_labels):
            cost, details = final_cost(states)
            if cost < best_cost:
                best_cost, best_realizations, best_details = cost, [realization], [details]
            elif cost == best_cost:
                best_realizations.append(realization)
                best_details.append(details)
            return

        for transition_id in transitions_map[trace_labels[position]]:
            branch = copy.deepcopy(states)
            for constraint in branch:
                constraint.step(transition_id)
            if irreversible_cost(branch) > best_cost:
                continue  # can never become optimal
            search(position + 1, realization + (transition_id,), branch)

    search(0, (), copy.deepcopy(list(constraints)))
    return best_cost, best_realizations, best_details
