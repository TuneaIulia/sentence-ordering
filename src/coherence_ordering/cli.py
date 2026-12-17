"""Read JSONL documents and save sentence-order predictions."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .metrics import exact_match, kendall_tau, position_accuracy
from .model import load_qwen
from .ordering import METHOD_SCORES, SCORES, order_sentences, validate_document, validate_gold_order, validate_options


def read_documents(content: bytes, method: str) -> list[dict]:
    """Validate the input before loading Qwen."""
    documents = []
    seen = set()
    for number, line in enumerate(content.decode("utf-8-sig").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            document_id = record.get("document_id", f"line-{number}")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError("document_id must be a non-blank string")
            if document_id in seen:
                raise ValueError(f"duplicate document_id: {document_id!r}")
            sentences = record.get("sentences")
            first = record.get("first_index")
            validate_document(sentences, method, first)
            gold = record.get("gold_order")
            if "gold_order" in record:
                validate_gold_order(gold, len(sentences))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from error
        seen.add(document_id)
        documents.append({"document_id": document_id, "sentences": sentences,
                          "first_index": first, "gold_order": gold})
    if not documents:
        raise ValueError("input does not contain any documents")
    return documents


def package_version() -> str:
    try:
        return version("sentence-ordering")
    except PackageNotFoundError:
        return "development"


def run(args: argparse.Namespace) -> None:
    width = validate_options(args.method, args.score, args.beam_width)
    content = args.input.read_bytes()
    documents = read_documents(content, args.method)
    prediction_path = args.output_dir / "predictions.jsonl"
    run_path = args.output_dir / "run.json"
    for path in (prediction_path, run_path):
        if path.exists():
            raise FileExistsError(f"output already exists; choose a new output directory: {path}")

    scorer = load_qwen(device=args.device, dtype=args.dtype)
    predictions = []
    for document in documents:
        document_id = document["document_id"]
        gold = document["gold_order"]
        try:
            result = order_sentences(document["sentences"], scorer, method=args.method,
                                     first_index=document["first_index"], score=args.score,
                                     beam_width=width, gold_order=gold)
        except (ValueError, RuntimeError, FloatingPointError) as error:
            raise ValueError(f"document {document_id!r}: {error}") from error
        prediction = {"document_id": document_id, "first_index": document["first_index"],
                      **asdict(result)}
        if result.gold_ranks is None:
            del prediction["gold_ranks"]
        if gold is not None:
            prediction["metrics"] = {
                "exact_match": exact_match(result.order, gold),
                "kendall_tau": kendall_tau(result.order, gold),
                "position_accuracy": position_accuracy(result.order, gold),
            }
        predictions.append(prediction)

    run_metadata = {
        "package_version": package_version(),
        "model": scorer.metadata,
        "method": args.method,
        "score": args.score,
        "beam_width": width,
        "input_sha256": sha256(content).hexdigest(),
        "documents": len(predictions),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with prediction_path.open("x", encoding="utf-8", newline="\n") as output:
        for prediction in predictions:
            output.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
    with run_path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(run_metadata, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(predictions)} predictions to {prediction_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="UTF-8 JSONL file")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the prediction and run files")
    parser.add_argument("--method", choices=tuple(METHOD_SCORES), default="beam")
    parser.add_argument("--score", choices=SCORES, default="total-nll")
    parser.add_argument("--beam-width", type=int, help="Beam width (default: 4 for beam)")
    parser.add_argument("--device", help="PyTorch device, e.g. cpu or cuda; automatic by default")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--version", action="version", version=package_version())
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
        parser.exit(1, f"coherence-order: {error}\n")


if __name__ == "__main__":
    main()
