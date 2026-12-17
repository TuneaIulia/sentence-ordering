# Sentence Ordering with Qwen

Recover an order for shuffled sentences using likelihood from
[Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base). This package is
the reusable counterpart to the [experiment repository](https://github.com/TuneaIulia/coherence-experiments),
which contains the benchmark setup, analysis, and reported results. This repo
ships only code, tests, and original synthetic examples. Qwen is the only model
supported by this package and the only model evaluated in the final benchmark.

## Install

Use Python 3.11 or newer. Open a terminal in the cloned package repository:

```text
python -m venv .venv
```

Activate it with `source .venv/bin/activate` in Bash or
`.\.venv\Scripts\Activate.ps1` in PowerShell, then run:

```text
python -m pip install .
coherence-order --help
```

You can also use `python -m coherence_ordering --help` if the console script is
not on your path.

The first inference run downloads the pinned model if it is not cached. A GPU
is optional, but scoring on CPU defaults to float32 and requires enough free
RAM to load the weights. For CUDA, use a CUDA-enabled
[PyTorch installation](https://pytorch.org/get-started/locally/).

## Quickstart: beam search

```text
coherence-order --input examples/stories.jsonl --output-dir out/beam --method beam --beam-width 2 --score total-nll
```

The [example file](examples/stories.jsonl) contains two short stories. In the
first one, `library`, the sentences are listed in this order:

| Input index | Sentence |
| --- | --- |
| `0` | She handed the books to the librarian. |
| `1` | Mara packed her overdue books. |
| `2` | She walked to the library. |

The input's `first_index: 1` tells beam to start with “Mara packed her overdue
books.” With width 2, both possible orders of the remaining sentences stay in
the search. Qwen scores the continuations, and beam picks the completed order
with the lower accumulated NLL (negative log-likelihood).

### Read the output

- **`out/beam/predictions.jsonl`** has one prediction per story. Start with
  `order`, which lists indices into the original `sentences` array. For example,
  if the `library` prediction has `"order": [1, 2, 0]`, read sentence `1`
  first (Mara packs her books), then `2` (she walks to the library), then `0`
  (she hands over the books). That is how to read the order, not a guarantee of
  what the model will return. The example supplies a `gold_order` so you can also
  see whether the prediction matched the reference.
- **`out/beam/run.json`** records how you ran it. Look for `method: "beam"`,
  `score: "total-nll"`, and `beam_width: 2`. The `model` section records the
  Qwen revision, device, and dtype.

Open either file in your editor. To run the example again, choose a new
`--output-dir`; existing result files are not overwritten.

## Use your own sentences

Pass one JSON object per line in a UTF-8 JSONL file:

```json
{"sentences":["She opened the envelope.","Priya found a letter on her desk."],"first_index":1,"gold_order":[1,0]}
```

- `sentences`: two or more non-blank strings, in input order.
- `first_index`: the **zero-based** index of the supplied opener. Required for
  greedy and beam; optional for exhaustive.
- `gold_order`: optional reference order, also zero-based. It is **only** used
  for evaluation. The package never takes the first sentence for a prediction
  from the reference order.
- `document_id`: optional unique string. If omitted, the input line number is used.

Replace `examples/stories.jsonl` in the quickstart command with the path to your
own file. You don't need a `gold_order` to get a prediction.

## Other methods and scoring options

```text
coherence-order --input examples/blind.jsonl --output-dir out/exhaustive --method exhaustive
coherence-order --input examples/stories.jsonl --output-dir out/greedy --method greedy --score mean-nll
coherence-order --input examples/stories.jsonl --output-dir out/beam-pmi --method beam --beam-width 4 --score total-pmi
```

| Method | Starting sentence | Scores |
| --- | --- | --- |
| Exhaustive | Optional; omit it to search all orders. Limited to 7 sentences. | `total-nll`, `mean-nll` |
| Greedy | Required | `total-nll`, `mean-nll`, `total-pmi`, `mean-pmi` |
| Beam | Required; default width is 4 | `total-nll`, `total-pmi` |

Greedy extends one partial order; beam keeps up to `K`. Beam's `total-pmi`
option uses the drop in NLL from the document boundary to the current context
for pruning. It still chooses the complete order by total NLL. PMI compares
the same continuation tokens in both contexts. If the tokenizer splits them
differently, the command reports an error; try `--score total-nll` instead.

## Evaluation and run details

Each prediction also records full-order total and mean NLL, search time, and
separate counts for continuation, boundary, exhaustive, and final rescore calls.
When a reference is provided it also includes exact match, Kendall's τ, and
position accuracy.

With `--method exhaustive` and a `gold_order`, the prediction also includes
`gold_ranks`: the reference order's **total-NLL and mean-NLL ranks**. Rank is
`1 + the number of strictly better scores`, so exact ties share a rank.
Blind search reports both the `blind` pool (all orders) and the `known_first`
pool (the already-scored orders that start with the reference opener), just as
in the experiment. If you supply `first_index`, only that fixed-opener pool is
searched. Its ranks are `null` if the reference starts with a different sentence.
These are diagnostics: they do not change the selected order or add model calls.

**Reproducing the benchmark:** the archived runs used an RTX 2080 Ti and
explicit `float16`. Pass `--device cuda --dtype float16` to match that
precision and check `model.dtype` in `run.json`. The default `auto` can
choose a different dtype, even on the same GPU.

**Package parity check:** On Glados, package commit `60d3042` matched **480/480
archived predictions** using Qwen3-1.7B-Base in float16 on an RTX 2080 Ti.
All 120 documents matched in each of four settings: greedy total NLL,
beam width 4 with total NLL, beam width 4 with total PMI, and known-first
exhaustive total NLL. This is agreement with the archived predictions, not
with the human reference orders.

## Python API

For Python, load the model once and reuse it:

```python
from coherence_ordering import load_qwen, order_sentences

model = load_qwen()
result = order_sentences(
    ["She opened the envelope.", "Priya found a letter on her desk."],
    model,
    method="beam",
    first_index=1,
)
print(result.order)
```

## Tests and license

Run `python -m unittest discover -s tests` after installation. The tests use
synthetic input and do not download model weights.

This work was carried out as a programming project at the Department of
Computational Linguistics, University of Zurich. I grant the University of
Zurich a free, unlimited, non-exclusive right to use the original project code.
The code is [MIT-licensed](LICENSE); the separate model has its own license.
