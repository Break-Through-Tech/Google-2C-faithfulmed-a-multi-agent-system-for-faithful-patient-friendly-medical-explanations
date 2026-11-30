"""Drug and procedure hallucination evaluation for FaithfulMed."""

from .metrics import score_challenge_results, score_natural_annotations

__all__ = ["score_challenge_results", "score_natural_annotations"]
