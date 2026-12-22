"""Silent transitions: a log never shows them, so the method also guesses
where they happened. Any number of silent steps may be inserted, at no cost.

    net: tA -> tau -> tB        log: <A, B>
    without silent steps: (tA, tB)       cost 1 (tB needs tau first)
    with silent steps:    (tA, tau, tB)  cost 0

A trace with n events has n + 1 gaps (before, between and after the events).
Inside each gap, a shortest-path search (Dijkstra) over constraint states
finds the cheapest way to reach every state with silent steps. As in
`state_merging.py`, worlds with the same state are merged and every
predecessor that reaches a state at its best cost is kept.

Which answers are returned: every minimum-cost realization in which the
silent steps of one gap never visit the same constraint state twice.
Going from state S back to S with silent steps adds cost >= 0 and leads to
the same future, so leaving such a detour out never makes an answer worse.
Without this rule a silent loop would give infinitely many tied answers.
The minimum cost itself is exact.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import copy
import heapq

from .declare import Constraint, Realization, TransitionMap, check_labels
from .state_merging import end_cost, irreversible_cost, replay, state_key


@dataclass
class KeyNode:
    """Worlds that share a state key and the best cost so far."""

    cost: int
    key: tuple
    predecessors: list = field(default_factory=list)  # (KeyNode, transition ID)


class StateTable:
    """Remembers what each transition does to each state key, so worlds store
    only their key, never a copy of the constraints."""

    def __init__(self, constraints: Sequence[Constraint]) -> None:
        start = copy.deepcopy(list(constraints))
        self.start_key = state_key(start)
        self.representative = {self.start_key: start}
        self.moves: dict[tuple, tuple[tuple, int]] = {}

    def step(self, key: tuple, transition_id: str) -> tuple[tuple, int]:
        """(next key, violations added) for firing transition_id."""
        move = self.moves.get((key, transition_id))
        if move is None:
            before = self.representative[key]
            after = copy.deepcopy(before)
            for constraint in after:
                constraint.step(transition_id)
            next_key = state_key(after)
            self.representative.setdefault(next_key, after)
            move = (next_key, irreversible_cost(after) - irreversible_cost(before))
            self.moves[(key, transition_id)] = move
        return move

    def end_cost(self, key: tuple) -> int:
        return end_cost(self.representative[key])


def _fire_visible(layer: dict, node: KeyNode, transition_id: str, table: StateTable) -> None:
    """Add the world after a visible event to `layer`, merging by state."""
    next_key, added = table.step(node.key, transition_id)
    cost = node.cost + added
    existing = layer.get(next_key)
    if existing is None:
        layer[next_key] = KeyNode(cost, next_key, [(node, transition_id)])
    elif cost < existing.cost:
        existing.cost, existing.predecessors = cost, [(node, transition_id)]
    elif cost == existing.cost:
        existing.predecessors.append((node, transition_id))


def _silent_closure(entry: dict, silent_ids: Sequence[str], table: StateTable) -> list[KeyNode]:
    """Every state reachable with silent steps from the gap's entry worlds,
    at its cheapest cost (Dijkstra)."""
    nodes = dict(entry)
    queue = [(node.cost, index, key) for index, (key, node) in enumerate(nodes.items())]
    heapq.heapify(queue)
    counter = len(queue)
    done = set()

    while queue:
        cost, _, key = heapq.heappop(queue)
        node = nodes[key]
        if key in done or cost != node.cost:
            continue
        done.add(key)

        for silent_id in silent_ids:
            next_key, added = table.step(key, silent_id)
            new_cost = cost + added
            existing = nodes.get(next_key)
            if existing is None:
                nodes[next_key] = KeyNode(new_cost, next_key, [(node, silent_id)])
            elif new_cost < existing.cost:
                existing.cost, existing.predecessors = new_cost, [(node, silent_id)]
            else:
                if new_cost == existing.cost:
                    existing.predecessors.append((node, silent_id))
                continue
            counter += 1
            heapq.heappush(queue, (new_cost, counter, next_key))

    return list(nodes.values())


def _paths_without_detours(final_node: KeyNode, silent: set) -> list[Realization]:
    """Read back the histories, skipping those whose silent steps revisit a
    state inside one gap."""
    paths: list[Realization] = []
    stack = [(final_node, (), frozenset({final_node.key}))]
    while stack:
        node, suffix, seen_in_gap = stack.pop()
        if not node.predecessors:
            paths.append(suffix)
            continue
        for previous, transition_id in node.predecessors:
            if transition_id in silent:
                if previous.key in seen_in_gap:
                    continue  # would revisit a state inside this gap
                seen = seen_in_gap | {previous.key}
            else:
                seen = frozenset({previous.key})  # a new gap starts
            stack.append((previous, (transition_id,) + suffix, seen))
    return paths


def _brute_force_order(realization, trace_labels, transitions_map, silent_ids):
    """Sort key: transition-ID choices first (as in brute force), then the
    silent steps of each gap (fewest first, then in silent_ids order)."""
    silent_index = {tid: i for i, tid in enumerate(silent_ids)}
    id_indices, gaps, gap = [], [], []
    for transition_id in realization:
        if transition_id in silent_index:
            gap.append(silent_index[transition_id])
        else:
            label = trace_labels[len(id_indices)]
            id_indices.append(transitions_map[label].index(transition_id))
            gaps.append((len(gap), tuple(gap)))
            gap = []
    gaps.append((len(gap), tuple(gap)))
    return tuple(id_indices), tuple(gaps)


def align_trace(trace_labels: Sequence[str], transitions_map: TransitionMap,
                silent_ids: Sequence[str], constraints: Sequence[Constraint]):
    """(minimum cost, all optimal realizations without silent detours, their
    violation messages). `silent_ids` are the silent transitions of the net,
    for example from `declare.read_pnml`."""
    check_labels(trace_labels, transitions_map)
    visible_ids = {tid for ids in transitions_map.values() for tid in ids}
    overlap = sorted(set(silent_ids) & visible_ids)
    if overlap:
        raise ValueError(f"Transition(s) {', '.join(overlap)} cannot be both silent and visible")

    table = StateTable(constraints)
    candidates = _silent_closure({table.start_key: KeyNode(0, table.start_key)}, silent_ids, table)

    for label in trace_labels:
        entry: dict[tuple, KeyNode] = {}
        for node in candidates:
            for transition_id in transitions_map[label]:
                _fire_visible(entry, node, transition_id, table)
        candidates = _silent_closure(entry, silent_ids, table)

    totals = [(node.cost + table.end_cost(node.key), node) for node in candidates]
    best_cost = min(total for total, _ in totals)
    silent = set(silent_ids)
    realizations = [
        realization
        for total, node in totals if total == best_cost
        for realization in _paths_without_detours(node, silent)
    ]
    realizations.sort(key=lambda r: _brute_force_order(r, trace_labels, transitions_map, silent_ids))
    return best_cost, realizations, replay(realizations, best_cost, constraints)
