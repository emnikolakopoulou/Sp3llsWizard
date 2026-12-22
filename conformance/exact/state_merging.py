"""State merging: merge worlds that reach the same constraint state.

Example (trace <B, A, E, ...>, A -> {t1, t2}):

    (tB, t1, tE)  state S, cost 0
    (tB, t2, tE)  state S, cost 1

Both react identically to every future event, because each constraint's
future depends only on its state (see `state_key`). The second can never
become better than the first, so only the first continues. Worlds with the
same state and the *same* cost become one node that remembers both histories,
so no tied optimum is lost.

Each step keeps at most one node per distinct state, so the work grows with
the number of reachable constraint states, not with 2^k. At the end all
optimal histories are read back, put in brute-force order and replayed with
`declare_cost` for their messages. Same answers as brute force.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import copy

from .branch_and_bound import irreversible_cost
from .declare import (
    AltPrecedence, AtMost1, Constraint, End, Realization, TransitionMap,
    check_labels, declare_cost,
)


@dataclass
class Node:
    """All worlds of one step that share a state and the best cost so far."""

    cost: int                      # irreversible violations so far
    constraints: list[Constraint]  # one representative state
    # Every (previous node, transition ID) that reaches this state at `cost`.
    predecessors: list[tuple["Node", str]] = field(default_factory=list)


def state_key(constraints: Sequence[Constraint]) -> tuple:
    """Everything that decides the future cost of these constraints.

    - AltPrecedence: only whether it is waiting for a target.
    - AtMost1: only whether it has been seen (more counts are already paid).
    - End: (after_x, bad_tail), which decides the final End message.
    Positions and old messages are left out: they never change future cost.
    """
    key = []
    for constraint in constraints:
        if isinstance(constraint, AltPrecedence):
            key.append(constraint.waiting_target)
        elif isinstance(constraint, AtMost1):
            key.append(constraint.count >= 1)
        elif isinstance(constraint, End):
            key.append((constraint.after_x, constraint.bad_tail))
        else:
            raise TypeError(f"No state key for {type(constraint).__name__}")
    return tuple(key)


def end_cost(constraints: Sequence[Constraint]) -> int:
    """End violations of a finished trace, without calling End.result()
    (which would add messages and so change the state)."""
    return sum(
        1 for c in constraints
        if isinstance(c, End) and (not c.after_x or c.bad_tail)
    )


def optimal_paths(node) -> list[Realization]:
    """All transition-ID histories stored behind a node. Uses a stack, not
    recursion, so traces longer than Python's recursion limit still work."""
    paths: list[Realization] = []
    stack = [(node, ())]
    while stack:
        current, suffix = stack.pop()
        if not current.predecessors:
            paths.append(suffix)
            continue
        for previous, transition_id in current.predecessors:
            stack.append((previous, (transition_id,) + suffix))
    return paths


def replay(realizations, best_cost, constraints) -> list[list[str]]:
    """Messages of each realization, checking that it really costs best_cost."""
    details = []
    for realization in realizations:
        cost, messages = declare_cost(realization, constraints)
        if cost != best_cost:
            raise AssertionError(f"{realization} replays to cost {cost}, expected {best_cost}")
        details.append(messages)
    return details


def align_trace(trace_labels: Sequence[str], transitions_map: TransitionMap, constraints: Sequence[Constraint]):
    """(minimum cost, all optimal realizations, their violation messages)."""
    check_labels(trace_labels, transitions_map)

    start = copy.deepcopy(list(constraints))
    layer = {state_key(start): Node(0, start)}

    for label in trace_labels:
        next_layer: dict[tuple, Node] = {}
        transition_ids = transitions_map[label]

        for node in layer.values():
            for index, transition_id in enumerate(transition_ids):
                # The last branch may reuse the node's state: the node itself
                # is never stepped again, only its predecessor links are kept.
                branch = node.constraints if index == len(transition_ids) - 1 else copy.deepcopy(node.constraints)
                for constraint in branch:
                    constraint.step(transition_id)

                key, cost = state_key(branch), irreversible_cost(branch)
                existing = next_layer.get(key)
                if existing is None:
                    next_layer[key] = Node(cost, branch, [(node, transition_id)])
                elif cost < existing.cost:   # better past, same future: replace
                    existing.cost, existing.constraints = cost, branch
                    existing.predecessors = [(node, transition_id)]
                elif cost == existing.cost:  # tie: keep this history too
                    existing.predecessors.append((node, transition_id))
                # cost > existing.cost: can never be optimal, drop it

        layer = next_layer

    totals = [(node.cost + end_cost(node.constraints), node) for node in layer.values()]
    best_cost = min(total for total, _ in totals)
    realizations = [
        realization
        for total, node in totals if total == best_cost
        for realization in optimal_paths(node)
    ]
    # Brute force lists itertools.product in transition-map order.
    realizations.sort(key=lambda r: tuple(
        transitions_map[label].index(tid) for label, tid in zip(trace_labels, r)
    ))
    return best_cost, realizations, replay(realizations, best_cost, constraints)
