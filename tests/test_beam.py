"""Model-free tests for first-sentence-given beam ordering."""
from __future__ import annotations

import random
import unittest
from itertools import permutations

from coherence_ordering.beam import beam_order
from coherence_ordering.greedy import greedy_order


SCORE_KEY = "conditional_total_nll"
PRUNING_KEY = "pruning_score"


def make_scorer(candidate_nll, pruning_score=None):
    def score_candidates(context, remaining):
        rows = []
        for unit in remaining:
            nll = candidate_nll(context, unit)
            row = {"candidate_unit_index": unit, SCORE_KEY: nll}
            if pruning_score is not None:
                row[PRUNING_KEY] = pruning_score(unit, nll)
            rows.append(row)
        return rows

    return score_candidates


def toy_nll(context, candidate):
    """Return the same made-up NLL for the same context and candidate."""
    return random.Random(f"{context}-{candidate}").uniform(1, 10)


TOY_BOUNDARY = {unit: random.Random(f"boundary-{unit}").uniform(5, 15) for unit in range(6)}


def toy_pmi_nll(context, candidate):
    """Return a made-up NLL that depends on each unit's boundary NLL."""
    return toy_nll(context, candidate) + 0.5 * TOY_BOUNDARY[candidate]


def make_pmi_scorer():
    """Score rows with NLL, negative PMI for pruning and PMI for greedy."""
    scorer = make_scorer(toy_pmi_nll, lambda unit, nll: nll - TOY_BOUNDARY[unit])

    def score_candidates(context, remaining):
        rows = scorer(context, remaining)
        for row in rows:
            row["pmi"] = -row[PRUNING_KEY]
        return rows

    return score_candidates


class BeamOrderingTests(unittest.TestCase):
    def test_width_one_matches_greedy_order(self):
        scorer = make_scorer(toy_nll)
        beam, _ = beam_order(range(6), 2, scorer, SCORE_KEY, 1)
        greedy, _ = greedy_order(range(6), 2, scorer, SCORE_KEY)
        self.assertEqual(beam, greedy)

    def test_wider_beam_recovers_from_a_bad_first_choice(self):
        nlls = {((0,), 1): 1, ((0,), 2): 2, ((0, 1), 2): 10, ((0, 2), 1): 1}
        scorer = make_scorer(lambda context, unit: nlls[tuple(context), unit])

        self.assertEqual(beam_order(range(3), 0, scorer, SCORE_KEY, 1), ([0, 1, 2], 11))
        self.assertEqual(beam_order(range(3), 0, scorer, SCORE_KEY, 2), ([0, 2, 1], 3))

    def test_unpruned_beam_matches_brute_force(self):
        def total_nll(order):
            return sum(toy_nll(order[:i], order[i]) for i in range(1, len(order)))

        orders = [[0, *remaining] for remaining in permutations(range(1, 5))]
        expected = min(orders, key=lambda order: (total_nll(order), order))
        order, nll = beam_order(range(5), 0, make_scorer(toy_nll), SCORE_KEY, 24)

        self.assertEqual(order, expected)
        self.assertAlmostEqual(nll, total_nll(expected))

    def test_pmi_width_one_matches_pmi_greedy_order(self):
        scorer = make_pmi_scorer()
        beam, _ = beam_order(
            range(6), 2, scorer, SCORE_KEY, 1, pruning_score_key=PRUNING_KEY
        )
        pmi_greedy, _ = greedy_order(range(6), 2, scorer, "pmi", higher_is_better=True)
        nll_greedy, _ = greedy_order(range(6), 2, scorer, SCORE_KEY)

        self.assertEqual(beam, pmi_greedy)
        # The toy only tests PMI if the two greedy rules disagree.
        self.assertNotEqual(pmi_greedy, nll_greedy)

    def test_unpruned_pmi_beam_matches_brute_force(self):
        def total_nll(order):
            return sum(toy_pmi_nll(order[:i], order[i]) for i in range(1, len(order)))

        orders = [[0, *remaining] for remaining in permutations(range(1, 5))]
        expected = min(orders, key=lambda order: (total_nll(order), order))
        order, nll = beam_order(
            range(5), 0, make_pmi_scorer(), SCORE_KEY, 24, pruning_score_key=PRUNING_KEY
        )

        self.assertEqual(order, expected)
        self.assertAlmostEqual(nll, total_nll(expected))

    def test_negative_pmi_keeps_the_candidate_with_higher_pmi(self):
        nlls = {((0,), 1): 1, ((0,), 2): 2, ((0, 1), 2): 1, ((0, 2), 1): 8}
        boundary = {1: 4, 2: 8}
        scorer = make_scorer(
            lambda context, unit: nlls[tuple(context), unit],
            lambda unit, nll: nll - boundary[unit],
        )

        self.assertEqual(beam_order(range(3), 0, scorer, SCORE_KEY, 1), ([0, 1, 2], 2))
        self.assertEqual(
            beam_order(range(3), 0, scorer, SCORE_KEY, 1, pruning_score_key=PRUNING_KEY),
            ([0, 2, 1], 10),
        )

    def test_pruning_uses_the_accumulated_score(self):
        nlls = {
            (0,): {1: 2, 2: 8, 3: 10},
            (0, 1): {2: 8, 3: 9},
            (0, 2): {1: 4, 3: 5},
        }
        last_prefixes = []

        def candidate_nll(context, unit):
            if len(context) == 3:
                last_prefixes.append(context)
                return 1
            return nlls[tuple(context)][unit]

        scorer = make_scorer(
            candidate_nll,
            lambda unit, nll: nll - 10,
        )

        # The single best extension comes from [0, 2], but both best
        # accumulated scores come from [0, 1].
        self.assertEqual(
            beam_order(range(4), 0, scorer, SCORE_KEY, 2, pruning_score_key=PRUNING_KEY),
            ([0, 1, 2, 3], 11),
        )
        self.assertEqual(last_prefixes, [[0, 1, 2], [0, 1, 3]])

    def test_complete_orders_are_ranked_by_nll_not_pruning_score(self):
        nlls = {((0,), 1): 1, ((0,), 2): 2, ((0, 1), 2): 1, ((0, 2), 1): 8}
        # Artificial pruning scores favor higher NLL to expose the final ranking.
        scorer = make_scorer(
            lambda context, unit: nlls[tuple(context), unit],
            lambda unit, nll: -nll,
        )

        self.assertEqual(
            beam_order(range(3), 0, scorer, SCORE_KEY, 2, pruning_score_key=PRUNING_KEY),
            ([0, 1, 2], 2),
        )

    def test_width_is_shared_across_parents(self):
        seen_prefixes = []
        constant_scorer = make_scorer(lambda context, unit: 1.0)

        def score_candidates(context, remaining):
            seen_prefixes.append(context)
            return constant_scorer(context, remaining)

        beam_order(range(4), 0, score_candidates, SCORE_KEY, 2)
        self.assertEqual(seen_prefixes, [[0], [0, 1], [0, 2], [0, 1, 2], [0, 1, 3]])

    def test_ties_use_unit_indices_even_when_input_is_not_sorted(self):
        scorer = make_scorer(lambda context, unit: 1.0)

        self.assertEqual(
            beam_order([3, 2, 1, 0], 2, scorer, SCORE_KEY, 3),
            ([2, 0, 1, 3], 3.0),
        )

    def test_pruning_ties_use_unit_indices_not_nll(self):
        scorer = make_scorer(lambda context, unit: 3 - unit, lambda unit, nll: 0.0)

        self.assertEqual(
            beam_order([0, 2, 1], 0, scorer, SCORE_KEY, 1, pruning_score_key=PRUNING_KEY),
            ([0, 1, 2], 3.0),
        )

    def test_opener_alone_does_not_call_the_scorer(self):
        def score_candidates(context, remaining):
            self.fail("there are no continuation sentences to score")

        self.assertEqual(beam_order([2], 2, score_candidates, SCORE_KEY, 1), ([2], 0.0))

    def test_invalid_ordering_inputs_raise(self):
        scorer = make_scorer(toy_nll)
        examples = [
            ([0, 1], 3, 1, "supplied first unit"),
            ([0, 1, 1], 0, 1, "unit indices must be unique"),
            ([0, 1], 0, 0, "beam width"),
            ([0, 1], 0, 1.5, "beam width"),
        ]
        for units, opener, width, message in examples:
            with self.subTest(units=units, opener=opener, width=width):
                with self.assertRaisesRegex(ValueError, message):
                    beam_order(units, opener, scorer, SCORE_KEY, width)

    def test_duplicate_candidate_rows_raise(self):
        def score_candidates(context, remaining):
            rows = make_scorer(toy_nll)(context, remaining)
            return rows + rows[:1]

        with self.assertRaisesRegex(ValueError, "candidate rows"):
            beam_order(range(3), 0, score_candidates, SCORE_KEY, 2)


if __name__ == "__main__":
    unittest.main()
