"""Standard sentence-ordering metrics, as used in prior supervised work
(Cui et al. 2018; Basu Roy Chowdhury et al. 2021; Bin et al. 2023) — useful
for comparing the likelihood-based approach against those baselines later.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Hashable, Sequence, TypeVar


OrderItem = TypeVar("OrderItem", bound=Hashable)


def exact_match(
    pred_order: Sequence[OrderItem],
    gold_order: Sequence[OrderItem],
) -> bool:
    """Perfect Match: True iff the whole predicted order equals the gold order.
    Averaging this over a dataset gives the Perfect Match Ratio (PMR)."""
    return list(pred_order) == list(gold_order)


def kendall_tau(
    pred_order: Sequence[OrderItem],
    gold_order: Sequence[OrderItem],
) -> float:
    """Kendall's tau between predicted and gold rank order of the same items.
    +1 = identical order, -1 = fully reversed order, 0 = no correlation.
    Assumes all items in pred_order/gold_order are unique strings.
    """
    n = len(gold_order)
    gold_rank = {sent: i for i, sent in enumerate(gold_order)}
    pred_ranks = [gold_rank[s] for s in pred_order]
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (pred_ranks[i] - pred_ranks[j]) * (i - j) > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 1.0


def position_accuracy(
    pred_order: Sequence[OrderItem],
    gold_order: Sequence[OrderItem],
) -> float:
    """Fraction of sentences placed in their correct absolute position."""
    n = len(gold_order)
    correct = sum(1 for p, g in zip(pred_order, gold_order) if p == g)
    return correct / n if n else 1.0


def competition_rank(score: float, candidate_scores: Iterable[float]) -> int:
    """Return 1 plus the number of strictly lower scores. Exact ties share a rank."""
    return 1 + sum(candidate < score for candidate in candidate_scores)


def add_competition_ranks(records: list[dict], score_key: str, rank_key: str) -> None:
    """Add one-based ranks to a list of dicts, in place.

    Uses "competition ranking": exact score ties receive the same rank, and
    the next distinct score skips ahead accordingly (e.g. two ties for best
    both get rank 1, and the next distinct score is rank 3, not 2). Assumes
    lower score_key values are better (e.g. NLL), which is how gold rank is
    computed for the exhaustive permutation search.
    """
    scores = [record[score_key] for record in records]
    for record in records:
        record[rank_key] = competition_rank(record[score_key], scores)
