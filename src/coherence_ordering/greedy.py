"""Small helpers for first-sentence-given greedy ordering."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any


SCORING_RULES = {
    "conditional_total_nll": False,
    "conditional_mean_nll": False,
    "total_pmi_context_score": True,
    "mean_pmi_context_score": True,
}


def choose_best(
    rows: Sequence[dict[str, Any]],
    score_key: str,
    *,
    higher_is_better: bool = False,
) -> dict[str, Any]:
    """Choose one candidate, breaking exact ties by unit index."""
    if not rows:
        raise ValueError("at least one candidate row is required")

    direction = -1 if higher_is_better else 1
    return min(
        rows,
        key=lambda row: (
            direction * row[score_key],
            row["candidate_unit_index"],
        ),
    )


def greedy_order(
    unit_indices: Sequence[int],
    first_unit_index: int,
    score_candidates: Callable[[list[int], list[int]], list[dict[str, Any]]],
    score_key: str,
    *,
    higher_is_better: bool = False,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Build an order from a supplied first unit and greedy local choices."""
    if first_unit_index not in unit_indices:
        raise ValueError("the supplied first unit is not in the document")
    if len(set(unit_indices)) != len(unit_indices):
        raise ValueError("unit indices must be unique")

    order = [first_unit_index]
    remaining = [index for index in unit_indices if index != first_unit_index]
    decisions = []

    while len(remaining) > 1:
        rows = score_candidates(order.copy(), remaining.copy())
        if {row["candidate_unit_index"] for row in rows} != set(remaining):
            raise ValueError("candidate rows do not match the remaining units")

        winner = choose_best(
            rows,
            score_key,
            higher_is_better=higher_is_better,
        )
        chosen = winner["candidate_unit_index"]
        decisions.append(
            {
                "context_unit_indices": order.copy(),
                "candidate_rows": rows,
                "chosen_unit_index": chosen,
            }
        )
        order.append(chosen)
        remaining.remove(chosen)

    if remaining:
        order.append(remaining[0])
    return order, decisions
