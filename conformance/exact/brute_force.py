"""Brute force: one full replay for every possible transition-ID trace.

The reference for all other methods. Trace <B, A> with A -> {t1, t2}:
checks (tB, t1) and (tB, t2) separately. 2^k replays for k ambiguous events.
"""

from collections.abc import Iterator, Sequence
from itertools import product

from .declare import (
    Constraint, Realization, TransitionMap, check_labels, declare_cost, keep_best,
)


def generate_realizations(trace_labels: Sequence[str], transitions_map: TransitionMap) -> Iterator[Realization]:
    check_labels(trace_labels, transitions_map)
    return product(*(transitions_map[label] for label in trace_labels))


def align_trace(trace_labels: Sequence[str], transitions_map: TransitionMap, constraints: Sequence[Constraint]):
    """(minimum cost, all optimal realizations, their violation messages)."""
    results = []
    for realization in generate_realizations(trace_labels, transitions_map):
        cost, details = declare_cost(realization, constraints)
        results.append((cost, realization, details))
    return keep_best(results)
