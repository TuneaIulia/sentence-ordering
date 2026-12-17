import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from coherence_ordering import order_sentences
from coherence_ordering.cli import main, read_documents


class ToyScorer:
    separator = " "
    metadata = {"model_name": "toy", "device": "cpu"}
    tokenizer = SimpleNamespace(eos_token="<eos>", eos_token_id=0, encode=lambda *a, **k: [0])

    def score_sequence(self, sentences):
        value, count = {
            ("B", "A", "C"): (11, 16),
            ("B", "C", "A"): (3, 3),
        }.get(tuple(sentences), (20, 6))
        return SimpleNamespace(total_nll=value, mean_nll=value / count, num_tokens=count)

    def score_continuation(self, context, sentence):
        value, count = {
            ("B", "A"): (1, 1),
            ("B", "C"): (2, 8),
            ("B A", "C"): (10, 8),
            ("B C", "A"): (1, 1),
            ("<eos>", "A"): (3, 1),
            ("<eos>", "C"): (8, 8),
        }[context, sentence]
        return SimpleNamespace(total_nll=value, mean_nll=value / count, num_tokens=count)

    def continuation_token_ids(self, context, sentence):
        return [ord(sentence)]


class PackageSearchTests(unittest.TestCase):
    def setUp(self):
        self.scorer = ToyScorer()
        self.sentences = ["A", "B", "C"]

    def test_exhaustive_blind_and_fixed(self):
        blind = order_sentences(self.sentences, self.scorer, method="exhaustive")
        fixed = order_sentences(self.sentences, self.scorer, method="exhaustive", first_index=1)
        self.assertEqual(blind.order, fixed.order)
        self.assertEqual(blind.order, [1, 2, 0])
        self.assertEqual((blind.complete_order_calls, fixed.complete_order_calls), (6, 2))
        self.assertEqual(fixed.final_rescore_calls, 0)

    def test_exhaustive_mean_can_change_the_objective(self):
        result = order_sentences(self.sentences, self.scorer, method="exhaustive",
                                 first_index=1, score="mean-nll")
        self.assertEqual(result.order, [1, 0, 2])
        self.assertEqual(result.mean_nll, 11 / 16)

    def test_blind_exhaustive_reports_both_gold_rank_pools_without_rescoring(self):
        without_gold = order_sentences(self.sentences, self.scorer, method="exhaustive")
        with patch.object(self.scorer, "score_sequence", wraps=self.scorer.score_sequence) as calls:
            result = order_sentences(self.sentences, self.scorer, method="exhaustive", gold_order=[1, 2, 0])
        self.assertEqual(result.order, without_gold.order)
        self.assertEqual(calls.call_count, 6)
        self.assertIsNone(without_gold.gold_ranks)
        blind = result.gold_ranks["blind"]
        known = result.gold_ranks["known_first"]
        self.assertEqual((blind.first_index, blind.candidate_count), (None, 6))
        self.assertEqual((known.first_index, known.candidate_count), (1, 2))
        self.assertEqual((blind.total_nll_rank, blind.mean_nll_rank), (1, 2))
        self.assertEqual((known.total_nll_rank, known.mean_nll_rank), (1, 2))

    def test_known_first_exhaustive_ranks_reference_inside_its_pool(self):
        result = order_sentences(self.sentences, self.scorer, method="exhaustive",
                                 first_index=1, gold_order=(1, 0, 2))
        self.assertEqual(list(result.gold_ranks), ["known_first"])
        self.assertEqual(result.complete_order_calls, 2)
        known = result.gold_ranks["known_first"]
        self.assertEqual((known.total_nll_rank, known.mean_nll_rank), (2, 1))

    def test_known_first_exhaustive_marks_reference_outside_its_pool(self):
        result = order_sentences(self.sentences, self.scorer, method="exhaustive",
                                 first_index=1, gold_order=[0, 1, 2])
        known = result.gold_ranks["known_first"]
        self.assertEqual((known.first_index, known.candidate_count), (1, 2))
        self.assertEqual((known.total_nll_rank, known.mean_nll_rank), (None, None))
        self.assertEqual(result.order, [1, 2, 0])

    def test_gold_can_tie_for_best_without_being_selected(self):
        result = order_sentences(self.sentences, self.scorer, method="exhaustive",
                                 first_index=0, gold_order=[0, 2, 1])
        self.assertEqual(result.order, [0, 1, 2])
        known = result.gold_ranks["known_first"]
        self.assertEqual((known.total_nll_rank, known.mean_nll_rank), (1, 1))

    def test_greedy_supports_the_four_scoring_rules(self):
        expected = {"total-nll": 0, "mean-nll": 2, "total-pmi": 2, "mean-pmi": 0}
        for score, next_index in expected.items():
            with self.subTest(score=score):
                result = order_sentences(self.sentences, self.scorer, method="greedy",
                                         first_index=1, score=score)
                self.assertEqual(result.order[1], next_index)
                self.assertEqual(result.continuation_calls, 2)
                self.assertEqual(result.boundary_calls, 2 if score.endswith("pmi") else 0)
                self.assertEqual(result.final_rescore_calls, 1)

    def test_beam_width_one_agrees_with_greedy(self):
        for score in ("total-nll", "total-pmi"):
            greedy = order_sentences(self.sentences, self.scorer, method="greedy", first_index=1, score=score)
            beam = order_sentences(self.sentences, self.scorer, method="beam",
                                   first_index=1, beam_width=1, score=score)
            self.assertEqual(beam.order, greedy.order)
            self.assertEqual(beam.continuation_calls, 3)

    def test_wider_beam_finds_the_exhaustive_winner(self):
        result = order_sentences(self.sentences, self.scorer, method="beam", first_index=1, beam_width=2)
        self.assertEqual(result.order, [1, 2, 0])
        self.assertEqual(result.total_nll, 3)

    def test_pmi_rejects_token_boundary_mismatches(self):
        self.scorer.continuation_token_ids = lambda context, sentence: [1] if context == "<eos>" else [2]
        with self.assertRaisesRegex(ValueError, "token"):
            order_sentences(self.sentences, self.scorer, first_index=1, score="total-pmi")

    def test_exhaustive_limit_applies_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "limited to 7"):
            order_sentences([str(i) for i in range(8)], self.scorer, method="exhaustive")


class PackageCLITests(unittest.TestCase):
    def test_gold_does_not_supply_the_opener(self):
        data = b'{"sentences":["A", "B"],"gold_order":[1,0]}'
        self.assertIsNone(read_documents(data, "exhaustive")[0]["first_index"])
        with self.assertRaisesRegex(ValueError, "line 1: greedy requires an explicit first_index"):
            read_documents(data, "greedy")

    def test_invalid_fields_are_rejected(self):
        for data, field in [
            (b'{"sentences":["A", " "]}', "sentences"),
            (b'{"sentences":["A", "B"],"first_index":true}', "first_index"),
            (b'{"sentences":["A", "B"],"gold_order":[1,1]}', "gold_order"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"line 1: {field}"):
                read_documents(data, "exhaustive")

    def test_cli_saves_gold_rank_alongside_human_order_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_file = root / "input.jsonl"
            output = root / "output"
            input_file.write_text('{"sentences":["A","B","C"],"gold_order":[1,0,2]}\n', encoding="utf-8")
            argv = ["--input", str(input_file), "--output-dir", str(output), "--method", "exhaustive"]
            with patch("coherence_ordering.cli.load_qwen", return_value=ToyScorer()), redirect_stdout(io.StringIO()):
                main(argv)
            row = json.loads((output / "predictions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["complete_order_calls"], 6)
            self.assertFalse(row["metrics"]["exact_match"])
            self.assertEqual(row["gold_ranks"]["blind"]["total_nll_rank"], 2)
            self.assertEqual(row["gold_ranks"]["known_first"]["mean_nll_rank"], 1)

    def test_cli_loads_once_and_writes_metrics_only_when_available(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            input_file = root / "input.jsonl"
            output = root / "output"
            input_file.write_text(
                '{"document_id":"with-gold","sentences":["A","B","C"],"first_index":1,"gold_order":[1,2,0]}\n'
                '{"sentences":["A","B","C"],"first_index":1}\n',
                encoding="utf-8",
            )
            argv = ["--input", str(input_file), "--output-dir", str(output), "--method", "beam"]
            with patch("coherence_ordering.cli.load_qwen", return_value=ToyScorer()) as load, redirect_stdout(io.StringIO()):
                main(argv)
                load.assert_called_once()
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as stderr:
                    main(argv)
                self.assertIn("output already exists", stderr.getvalue())
                load.assert_called_once()
            rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["order"], [1, 2, 0])
            self.assertTrue(rows[0]["metrics"]["exact_match"])
            self.assertNotIn("metrics", rows[1])
            self.assertNotIn("sentences", rows[0])
            self.assertNotIn("gold_ranks", rows[0])
            settings = json.loads((output / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(settings["beam_width"], 4)
            self.assertEqual(settings["documents"], 2)


if __name__ == "__main__":
    unittest.main()
