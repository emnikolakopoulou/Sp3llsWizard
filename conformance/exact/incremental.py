"""Incremental branching: read the trace once and split a world only at a
repeated label.

Trace <B, A, E> with A -> {t1, t2}:

    (tB) --A--> (tB, t1) --E--> (tB, t1, tE)
         --A--> (tB, t2) --E--> (tB, t2, tE)

The shared beginning (tB) is replayed once. Each branch gets its own copy of
the constraint states; the last branch reuses the original world.
Same answers as brute force.
"""

from collections.abc import Sequence
import copy

from .declare import (
    Constraint, TransitionMap, check_labels, final_cost, keep_best,
)


def align_trace(trace_labels: Sequence[str], transitions_map: TransitionMap, constraints: Sequence[Constraint]):
    """(minimum cost, all optimal realizations, their violation messages)."""
    check_labels(trace_labels, transitions_map)

    # A world = (transition IDs chosen so far, constraint states after them).
    worlds = [((), copy.deepcopy(list(constraints)))]

    for label in trace_labels:
        transition_ids = transitions_map[label]
        next_worlds = []

        for realization, states in worlds:
            for index, transition_id in enumerate(transition_ids):
                branch = states if index == len(transition_ids) - 1 else copy.deepcopy(states)
                for constraint in branch:
                    constraint.step(transition_id)
                next_worlds.append((realization + (transition_id,), branch))

        worlds = next_worlds

    return keep_best(
        (cost, realization, details)
        for realization, states in worlds
        for cost, details in [final_cost(states)]
    )
