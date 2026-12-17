"""Tests for PMI-style context scores."""
from __future__ import annotations

import unittest

from coherence_ordering.pmi import (
    check_matching_tokens,
    mean_pmi_context_score,
    pmi_context_score,
    require_supported_pmi_model,
)


class PmiTests(unittest.TestCase):
    def test_context_score_is_boundary_nll_minus_contextual_nll(self) -> None:
        self.assertEqual(pmi_context_score(12.0, 9.0), 3.0)
        self.assertEqual(mean_pmi_context_score(2.0, 1.5), 0.5)

    def test_matching_candidate_tokens_are_required(self) -> None:
        check_matching_tokens([1, 2], [1, 2])
        with self.assertRaisesRegex(ValueError, "same candidate tokens"):
            check_matching_tokens([1, 2], [1, 3])

    def test_greedy_pmi_is_restricted_to_validated_model(self) -> None:
        require_supported_pmi_model("qwen3-1.7b-base")
        with self.assertRaises(ValueError):
            require_supported_pmi_model("olmo-1b")


if __name__ == "__main__":
    unittest.main()
