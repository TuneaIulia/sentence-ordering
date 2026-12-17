"""Run the three searches on caller-provided sentences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from time import perf_counter
from typing import TYPE_CHECKING, Any

from .beam import beam_order
from .greedy import greedy_order
from .metrics import competition_rank
from .pmi import check_matching_tokens, mean_pmi_context_score, pmi_context_score

if TYPE_CHECKING:
    from .scoring import LikelihoodScorer, ScoredSequence

METHOD_SCORES = {
    "exhaustive": ("total-nll", "mean-nll"),
    "greedy": ("total-nll", "mean-nll", "total-pmi", "mean-pmi"),
    "beam": ("total-nll", "total-pmi"),
}
SCORES = tuple(dict.fromkeys(score for scores in METHOD_SCORES.values() for score in scores))
EXHAUSTIVE_LIMIT = 7
DEFAULT_BEAM_WIDTH = 4
TOTAL_NLL = "total-nll"
PRUNING_SCORE = "negative-pmi"


@dataclass(frozen=True)
class GoldRanks:
    """The reference order's ranks within one exhaustive candidate pool."""

    first_index: int | None
    candidate_count: int
    total_nll_rank: int | None
    mean_nll_rank: int | None


@dataclass(frozen=True)
class OrderingResult:
    """Prediction, whole-order NLL, and model calls for one document."""

    order: list[int]
    total_nll: float
    mean_nll: float
    scored_tokens: int
    continuation_calls: int
    boundary_calls: int
    complete_order_calls: int
    final_rescore_calls: int
    search_seconds: float
    gold_ranks: dict[str, GoldRanks] | None = None


def validate_options(method: str, score: str, beam_width: int | None) -> int | None:
    """Check the method and score combination and fill in the default width."""
    if method not in METHOD_SCORES:
        raise ValueError(f"unknown method {method!r}")
    if score not in METHOD_SCORES[method]:
        choices = ", ".join(METHOD_SCORES[method])
        raise ValueError(f"{method} supports these scores: {choices}")
    if method == "beam":
        if beam_width is None:
            return DEFAULT_BEAM_WIDTH
        if type(beam_width) is not int or beam_width < 1:
            raise ValueError("beam_width must be a positive integer")
    elif beam_width is not None:
        raise ValueError("beam_width applies only to beam search")
    return beam_width


def validate_document(sentences: Sequence[str], method: str, first_index: int | None) -> None:
    """Check sentence strings, the opener, and the exhaustive length limit."""
    if (not isinstance(sentences, Sequence) or isinstance(sentences, (str, bytes))
            or len(sentences) < 2
            or any(not isinstance(s, str) or not s.strip() for s in sentences)):
        raise ValueError("sentences must contain at least two non-blank strings")
    if first_index is None and method != "exhaustive":
        raise ValueError(f"{method} requires an explicit first_index")
    if first_index is not None and (type(first_index) is not int or not 0 <= first_index < len(sentences)):
        raise ValueError("first_index must be a zero-based sentence index")
    if method == "exhaustive" and len(sentences) > EXHAUSTIVE_LIMIT:
        raise ValueError(f"exhaustive search is limited to {EXHAUSTIVE_LIMIT} sentences; use beam or greedy")


def validate_gold_order(gold_order: Sequence[int], sentence_count: int) -> None:
    """Require the reference to contain every original sentence index once."""
    if (not isinstance(gold_order, Sequence) or isinstance(gold_order, (str, bytes))
            or any(type(i) is not int for i in gold_order)
            or sorted(gold_order) != list(range(sentence_count))):
        raise ValueError("gold_order must be a permutation of the zero-based sentence indices")


def _exhaustive(scorer, sentences, first_index, score, gold_order) -> OrderingResult:
    opener = () if first_index is None else (first_index,)
    remaining = [i for i in range(len(sentences)) if i != first_index]
    can_rank = gold_order is not None and (first_index is None or first_index == gold_order[0])
    candidates = []
    gold_scores = None
    calls = 0
    best = float("inf")
    start = perf_counter()
    for rest in permutations(remaining):
        order = opener + rest
        full = scorer.score_sequence([sentences[i] for i in order])
        calls += 1
        value = full.total_nll if score == TOTAL_NLL else full.mean_nll
        if value < best:
            best, winner, winner_score = value, list(order), full
        if can_rank:
            candidates.append((order[0], full.total_nll, full.mean_nll))
            if order == gold_order:
                gold_scores = (full.total_nll, full.mean_nll)
    elapsed = perf_counter() - start
    ranks = None
    if gold_order is not None:
        def rank_pool(first: int | None) -> GoldRanks:
            if gold_scores is None:
                return GoldRanks(first, calls, None, None)
            pool = candidates if first is None else [row for row in candidates if row[0] == first]
            return GoldRanks(first, len(pool), competition_rank(gold_scores[0], (row[1] for row in pool)),
                             competition_rank(gold_scores[1], (row[2] for row in pool)))

        if first_index is None:
            ranks = {"blind": rank_pool(None), "known_first": rank_pool(gold_order[0])}
        else:
            ranks = {"known_first": rank_pool(first_index)}
    return OrderingResult(winner, winner_score.total_nll, winner_score.mean_nll, winner_score.num_tokens,
                          0, 0, calls, 0, elapsed, ranks)


def _boundary_scores(scorer: LikelihoodScorer, sentences: Sequence[str], first: int) -> dict[int, tuple[Any, list[int]]]:
    """Score each non-opener once, immediately after Qwen's EOS token."""
    tokenizer = scorer.tokenizer
    boundary, token_id = tokenizer.eos_token, tokenizer.eos_token_id
    if (boundary is None or token_id is None
            or tokenizer.encode(boundary, add_special_tokens=False) != [token_id]):
        raise ValueError("PMI requires a one-token Qwen document boundary")
    return {
        i: (scorer.score_continuation(boundary, sentence), scorer.continuation_token_ids(boundary, sentence))
        for i, sentence in enumerate(sentences) if i != first
    }


def order_sentences(
    sentences: Sequence[str],
    scorer: LikelihoodScorer,
    *,
    method: str = "beam",
    first_index: int | None = None,
    score: str = TOTAL_NLL,
    beam_width: int | None = None,
    gold_order: Sequence[int] | None = None,
) -> OrderingResult:
    """Return a prediction and its score; a reference adds exhaustive ranks only."""
    width = validate_options(method, score, beam_width)
    validate_document(sentences, method, first_index)
    if gold_order is not None:
        validate_gold_order(gold_order, len(sentences))
    if method == "exhaustive":
        return _exhaustive(scorer, sentences, first_index, score, None if gold_order is None else tuple(gold_order))

    assert first_index is not None
    start = perf_counter()
    baseline = _boundary_scores(scorer, sentences, first_index) if score.endswith("-pmi") else {}
    continuation_calls = 0

    def score_candidates(context_indices: list[int], remaining: list[int]) -> list[dict[str, Any]]:
        nonlocal continuation_calls
        context = scorer.separator.join(sentences[i] for i in context_indices)
        rows = []
        for i in remaining:
            candidate = sentences[i]
            conditional = scorer.score_continuation(context, candidate)
            continuation_calls += 1
            row = {"candidate_unit_index": i, TOTAL_NLL: conditional.total_nll}
            if score == "mean-nll":
                row[score] = conditional.mean_nll
            if baseline:
                standalone, tokens = baseline[i]
                check_matching_tokens(scorer.continuation_token_ids(context, candidate), tokens)
                pmi = (
                    mean_pmi_context_score(standalone.mean_nll, conditional.mean_nll)
                    if score == "mean-pmi"
                    else pmi_context_score(standalone.total_nll, conditional.total_nll)
                )
                row[score] = pmi
                row[PRUNING_SCORE] = -pmi
            rows.append(row)
        return rows

    units = range(len(sentences))
    if method == "greedy":
        order, _ = greedy_order(units, first_index, score_candidates, score, higher_is_better=bool(baseline))
    else:
        assert width is not None
        order, _ = beam_order(units, first_index, score_candidates, TOTAL_NLL, width,
                              pruning_score_key=PRUNING_SCORE if baseline else None)
    elapsed = perf_counter() - start
    full = scorer.score_sequence([sentences[i] for i in order])
    return OrderingResult(order, full.total_nll, full.mean_nll, full.num_tokens,
                          continuation_calls, len(baseline), 0, 1, elapsed)
