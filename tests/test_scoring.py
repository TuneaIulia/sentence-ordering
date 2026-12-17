"""Test continuation scoring without loading model weights."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from coherence_ordering.scoring import LikelihoodScorer, continuation_token_ids


class ContinuationScoringTests(unittest.TestCase):
    def tokenize(self, text, *, return_offsets_mapping, add_special_tokens, return_tensors=None):
        self.assertEqual(text, "A. 3 cats")
        self.assertTrue(return_offsets_mapping)
        self.assertFalse(add_special_tokens)
        data = {
            "input_ids": [1, 2, 3, 4],
            "offset_mapping": [(0, 2), (2, 3), (3, 4), (4, 9)],
        }
        if return_tensors == "pt":
            data["attention_mask"] = [1, 1, 1, 1]
            return {name: torch.tensor([values]) for name, values in data.items()}
        return data

    def test_token_ids_include_a_separate_space(self):
        ids = continuation_token_ids(self.tokenize, " ", "A.", "3 cats")
        self.assertEqual(ids, [2, 3, 4])

    def test_loss_scores_the_space_but_not_the_context(self):
        scorer = LikelihoodScorer.__new__(LikelihoodScorer)
        scorer.device = torch.device("cpu")
        scorer.separator = " "
        scorer.tokenizer = self.tokenize
        scorer.model = Mock(return_value=SimpleNamespace(loss=torch.tensor(2.0)))

        result = scorer.score_continuation("A.", "3 cats")

        model_inputs = scorer.model.call_args.kwargs
        self.assertEqual(model_inputs["input_ids"].tolist(), [[1, 2, 3, 4]])
        self.assertEqual(model_inputs["labels"].tolist(), [[-100, 2, 3, 4]])
        self.assertEqual(result.num_tokens, 3)
        self.assertEqual(result.total_nll, 6.0)

    def test_empty_context_still_skips_the_first_token(self):
        ids = continuation_token_ids(self.tokenize, " ", "", "A. 3 cats")
        self.assertEqual(ids, [2, 3, 4])


if __name__ == "__main__":
    unittest.main()
