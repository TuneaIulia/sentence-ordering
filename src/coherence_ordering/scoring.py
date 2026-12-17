"""Score complete orders and candidate continuations with a causal language model.

The scorer supports two measurements:

1. complete-sequence NLL for comparing full sentence orders; and
2. continuation-only NLL for diagnostics and greedy next-unit selection.

Lower NLL means that the model assigns higher probability to the text.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import transformers
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoTokenizer


DTYPE_NAMES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass(frozen=True)
class ScoredSequence:
    """Likelihood measurements for one complete sentence sequence."""

    text: str
    total_nll: float
    mean_nll: float
    num_tokens: int


@dataclass(frozen=True)
class ScoredContinuation:
    """Likelihood measurements restricted to a continuation region."""

    text: str
    total_nll: float
    mean_nll: float
    num_tokens: int


def continuation_token_ids(
    tokenizer: object,
    separator: str,
    context: str,
    continuation: str,
) -> list[int]:
    """Return the scored token IDs for the separator and continuation."""
    if not isinstance(context, str):
        raise TypeError("context must be a string")
    if not isinstance(continuation, str) or not continuation.strip():
        raise ValueError("continuation must be a non-empty string")

    prefix = context + separator if context else ""
    encoded = tokenizer(
        prefix + continuation,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    # The separator can be a token of its own, so start just after the context.
    continuation_start = len(context)
    scored_tokens = zip(
        encoded["input_ids"][1:],
        encoded["offset_mapping"][1:],
    )
    return [
        token_id
        for token_id, (_, token_end) in scored_tokens
        if token_end > continuation_start
    ]


class LikelihoodScorer:
    """Score complete sequences and continuation regions under a causal LM."""

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        revision: Optional[str] = None,
        separator: str = " ",
        dtype: Optional[str] = None,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be provided explicitly")

        self.model_name = model_name
        self.revision = revision
        self.separator = separator
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype_policy = dtype or "auto"
        self.dtype = self._resolve_dtype(dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            use_fast=True,
        )
        if not self.tokenizer.is_fast:
            raise ValueError(
                "A fast tokenizer is required to identify continuation-token "
                "boundaries reliably."
            )

        dtype_argument = (
            {"dtype": self.dtype}
            if Version(transformers.__version__) >= Version("5.0.0")
            else {"torch_dtype": self.dtype}
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            **dtype_argument,
        ).to(self.device)
        self.model.eval()

    def _resolve_dtype(self, dtype: Optional[str]) -> torch.dtype:
        """Choose a safe default dtype while allowing an explicit override."""

        if dtype is not None and dtype != "auto":
            try:
                resolved = DTYPE_NAMES[dtype]
            except KeyError as error:
                choices = ", ".join(["auto", *DTYPE_NAMES])
                raise ValueError(
                    f"unknown dtype {dtype!r}; choose one of: {choices}"
                ) from error
            if self.device.type == "cpu" and resolved != torch.float32:
                raise ValueError("CPU scoring currently requires dtype='float32'")
            return resolved

        if self.device.type != "cuda":
            return torch.float32
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16

    @property
    def metadata(self) -> dict[str, str | bool | None]:
        """Return model settings that should be saved with experiment results."""

        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "device": str(self.device),
            "dtype": str(next(self.model.parameters()).dtype),
            "dtype_policy": self.dtype_policy,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": (
                torch.cuda.get_device_name(self.device)
                if self.device.type == "cuda"
                else None
            ),
            "cuda_bf16_supported": (
                torch.cuda.is_bf16_supported()
                if self.device.type == "cuda"
                else None
            ),
            "separator": self.separator,
        }

    @torch.no_grad()
    def score_sequence(
        self,
        sentences: Sequence[str],
        sep: Optional[str] = None,
    ) -> ScoredSequence:
        """Score a complete sentence ordering.

        The first token is not scored because a causal model has no preceding
        token from which to predict it. Special tokens are disabled so that the
        exact text and token-count policy remain explicit.
        """

        if not sentences:
            raise ValueError("sentences must contain at least one sentence")
        if any(not isinstance(sentence, str) or not sentence.strip() for sentence in sentences):
            raise ValueError("every sentence must be a non-empty string")

        separator = self.separator if sep is None else sep
        text = separator.join(sentences)
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        num_scored_tokens = input_ids.shape[1] - 1
        if num_scored_tokens < 1:
            raise ValueError("the sequence must contain at least two model tokens")

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
        )
        mean_nll = float(output.loss.item())
        if not math.isfinite(mean_nll):
            raise FloatingPointError("model returned a non-finite sequence NLL")

        return ScoredSequence(
            text=text,
            total_nll=mean_nll * num_scored_tokens,
            mean_nll=mean_nll,
            num_tokens=num_scored_tokens,
        )

    @torch.no_grad()
    def score_continuation(
        self,
        context: str,
        continuation: str,
    ) -> ScoredContinuation:
        """Score the separator and continuation, without scoring the context."""

        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if not isinstance(continuation, str) or not continuation.strip():
            raise ValueError("continuation must be a non-empty string")

        prefix = context + self.separator if context else ""
        text = prefix + continuation
        continuation_start = len(context)

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=False,
        )
        offsets = encoded.pop("offset_mapping")[0].tolist()
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        labels = input_ids.clone()
        for token_index, (_, token_end) in enumerate(offsets):
            if token_end <= continuation_start:
                labels[:, token_index] = -100

        # Hugging Face shifts labels internally, so label position zero is
        # never predicted even when the continuation begins at the document
        # start. Count only non-masked labels after that causal shift.
        num_scored_tokens = int((labels[:, 1:] != -100).sum().item())
        if num_scored_tokens < 1:
            raise ValueError(
                "the continuation must contain at least one token that can be scored"
            )

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        mean_nll = float(output.loss.item())
        if not math.isfinite(mean_nll):
            raise FloatingPointError("model returned a non-finite continuation NLL")

        return ScoredContinuation(
            text=text,
            total_nll=mean_nll * num_scored_tokens,
            mean_nll=mean_nll,
            num_tokens=num_scored_tokens,
        )

    def continuation_logprob(
        self,
        context: str,
        continuation: str,
        length_normalize: bool = True,
    ) -> float:
        """Return a higher-is-better continuation score for existing callers."""

        scored = self.score_continuation(context, continuation)
        nll = scored.mean_nll if length_normalize else scored.total_nll
        return -nll

    def continuation_token_ids(
        self,
        context: str,
        continuation: str,
    ) -> list[int]:
        """Return the continuation token IDs that receive an NLL score.

        This follows the same offset and causal-shift policy as
        :meth:`score_continuation`, but does not run the model.
        """
        return continuation_token_ids(
            self.tokenizer,
            self.separator,
            context,
            continuation,
        )
