"""Tests for the sentence-ordering evaluation metrics."""
from __future__ import annotations

import unittest

from coherence_ordering.metrics import (
    add_competition_ranks,
    exact_match,
    kendall_tau,
    position_accuracy,
)


class OrderingMetricTests(unittest.TestCase):
    def test_exact_match(self) -> None:
        self.assertTrue(exact_match([0, 1, 2], [0, 1, 2]))
        self.assertFalse(exact_match([0, 2, 1], [0, 1, 2]))

    def test_position_accuracy(self) -> None:
        self.assertEqual(position_accuracy([0, 1, 2], [0, 1, 2]), 1.0)
        self.assertAlmostEqual(
            position_accuracy([0, 2, 1], [0, 1, 2]),
            1 / 3,
        )

    def test_kendall_tau_identity_and_reversal(self) -> None:
        gold = [0, 1, 2, 3]
        self.assertEqual(kendall_tau(gold, gold), 1.0)
        self.assertEqual(kendall_tau(list(reversed(gold)), gold), -1.0)

    def test_kendall_tau_one_adjacent_swap(self) -> None:
        gold = [0, 1, 2, 3]
        predicted = [0, 2, 1, 3]
        pair_count = 6
        expected = 1 - 2 / pair_count
        self.assertAlmostEqual(kendall_tau(predicted, gold), expected)

    def test_kendall_tau_matches_hand_counted_inversions(self) -> None:
        gold = [0, 1, 2, 3]
        predicted = [2, 0, 3, 1]
        inversions = 3
        pair_count = 6
        expected = 1 - 2 * inversions / pair_count
        self.assertAlmostEqual(kendall_tau(predicted, gold), expected)

    def test_competition_ranks_include_ties(self) -> None:
        records = [
            {"score": 1.0},
            {"score": 0.5},
            {"score": 1.0},
            {"score": 2.0},
        ]
        add_competition_ranks(records, "score", "rank")
        self.assertEqual([record["rank"] for record in records], [2, 1, 2, 4])


if __name__ == "__main__":
    unittest.main()
