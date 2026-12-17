"""Select the Qwen model and revision used in the experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .scoring import LikelihoodScorer

MODEL_NAME = "Qwen/Qwen3-1.7B-Base"
MODEL_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"


def load_qwen(*, device: str | None = None, dtype: str = "auto") -> LikelihoodScorer:
    """Load the pinned Qwen model once so it can score multiple documents."""
    from .scoring import LikelihoodScorer

    return LikelihoodScorer(MODEL_NAME, revision=MODEL_REVISION, device=device, dtype=dtype)
