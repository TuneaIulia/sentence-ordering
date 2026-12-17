"""PMI-style context scores for first-sentence-given ordering.

For each remaining candidate sentence, compare:

1. its NLL after a document boundary; and
2. its NLL after the sentences already in the partial order.

The PMI-style score is:

    context score = boundary NLL - contextual NLL

A positive score means that the selected context makes the candidate more
likely than it is at the start of a new document. Higher scores indicate
stronger support from the current context.
"""
from __future__ import annotations


SUPPORTED_PMI_MODEL_KEYS = ("qwen3-1.7b-base",)


def require_supported_pmi_model(model_key: str) -> None:
    """Reject models whose document-boundary policy was not validated."""
    if model_key not in SUPPORTED_PMI_MODEL_KEYS:
        choices = ", ".join(SUPPORTED_PMI_MODEL_KEYS)
        raise ValueError(
            "first-sentence-given PMI scoring is currently validated "
            f"only for: {choices}"
        )


def check_matching_tokens(
    contextual_token_ids: list[int],
    boundary_token_ids: list[int],
) -> None:
    """Check that both NLL values cover exactly the same candidate tokens."""
    if contextual_token_ids != boundary_token_ids:
        raise ValueError(
            "PMI requires contextual and boundary scores to cover "
            "the same candidate tokens"
        )


def pmi_context_score(
    boundary_total_nll: float,
    contextual_total_nll: float,
) -> float:
    """Compare total candidate NLL with and without the selected context."""
    return boundary_total_nll - contextual_total_nll


def mean_pmi_context_score(
    boundary_mean_nll: float,
    contextual_mean_nll: float,
) -> float:
    """Make the same comparison using NLL per candidate token."""
    return boundary_mean_nll - contextual_mean_nll
