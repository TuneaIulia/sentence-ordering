"""Beam search with a given first sentence."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple


_ScoreCandidates = Callable[[list[int], list[int]], list[dict[str, Any]]]


class _Beam(NamedTuple):
    order: list[int]
    total_nll: float
    rank_score: float


def _expand_beams(
    active_beams: list[_Beam],
    unit_indices: Sequence[int],
    score_candidates: _ScoreCandidates,
    score_key: str,
    pruning_score_key: str | None,
) -> list[_Beam]:
    """Extend each beam by one unused unit."""
    candidates = []
    for beam in active_beams:
        remaining = [unit for unit in unit_indices if unit not in beam.order]
        rows = score_candidates(beam.order.copy(), remaining.copy())
        candidate_ids = {row["candidate_unit_index"] for row in rows}
        if len(rows) != len(remaining) or candidate_ids != set(remaining):
            raise ValueError("candidate rows do not match the remaining units")

        for row in rows:
            total_nll = beam.total_nll + row[score_key]
            rank_score = total_nll
            if pruning_score_key is not None:
                rank_score = beam.rank_score + row[pruning_score_key]
            order = beam.order + [row["candidate_unit_index"]]
            candidates.append(_Beam(order, total_nll, rank_score))

    return candidates


def beam_order(
    unit_indices: Sequence[int],
    first_unit_index: int,
    score_candidates: _ScoreCandidates,
    score_key: str,
    beam_width: int,
    *,
    pruning_score_key: str | None = None,
) -> tuple[list[int], float]:
    """Return the lowest-NLL order found and its total NLL excluding the opener.

    If given, minimize the accumulated pruning score for incomplete orders.
    """
    if first_unit_index not in unit_indices:
        raise ValueError("the supplied first unit is not in the document")
    if len(set(unit_indices)) != len(unit_indices):
        raise ValueError("unit indices must be unique")
    if type(beam_width) is not int or beam_width < 1:
        raise ValueError("beam width must be an integer of at least 1")

    active_beams = [_Beam([first_unit_index], total_nll=0.0, rank_score=0.0)]
    num_steps = len(unit_indices) - 1
    for step in range(num_steps):
        # Complete orders are always ranked by NLL.
        partial_score_key = pruning_score_key if step < num_steps - 1 else None
        candidates = _expand_beams(
            active_beams, unit_indices, score_candidates, score_key, partial_score_key
        )

        # Keep the best extensions across all parents.
        # On equal ranking scores, prefer the smaller index at the first difference.
        candidates.sort(key=lambda beam: (beam.rank_score, beam.order))
        active_beams = candidates[:beam_width]

    best = active_beams[0]
    return best.order, best.total_nll
