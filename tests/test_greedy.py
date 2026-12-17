"""Tests for first-sentence-given greedy ordering."""
from __future__ import annotations

import unittest

from coherence_ordering.greedy import choose_best, greedy_order


class GreedyOrderingTests(unittest.TestCase):
    def test_lower_score_wins_and_ties_use_unit_index(self) -> None:
        rows = [
            {"candidate_unit_index": 2, "score": 1.0},
            {"candidate_unit_index": 1, "score": 1.0},
            {"candidate_unit_index": 3, "score": 2.0},
        ]
        self.assertEqual(choose_best(rows, "score")["candidate_unit_index"], 1)

    def test_higher_score_can_win(self) -> None:
        rows = [
            {"candidate_unit_index": 1, "score": 1.0},
            {"candidate_unit_index": 2, "score": 3.0},
        ]
        winner = choose_best(rows, "score", higher_is_better=True)
        self.assertEqual(winner["candidate_unit_index"], 2)

    def test_greedy_uses_its_own_previous_choice_as_context(self) -> None:
        seen_contexts = []

        def score_candidates(context, remaining):
            seen_contexts.append(context)
            preferred = 2 if context == [0] else 1
            return [
                {
                    "candidate_unit_index": index,
                    "score": 0.0 if index == preferred else 1.0,
                }
                for index in remaining
            ]

        order, decisions = greedy_order(
            [0, 1, 2, 3],
            first_unit_index=0,
            score_candidates=score_candidates,
            score_key="score",
        )

        self.assertEqual(order, [0, 2, 1, 3])
        self.assertEqual(seen_contexts, [[0], [0, 2]])
        self.assertEqual(len(decisions), 2)

    def test_first_unit_must_belong_to_document(self) -> None:
        with self.assertRaisesRegex(ValueError, "not in the document"):
            greedy_order([0, 1], 4, lambda context, remaining: [], "score")


if __name__ == "__main__":
    unittest.main()
