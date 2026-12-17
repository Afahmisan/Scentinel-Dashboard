"""Inference half of the pipeline's BalancedXGB (pipeline/stage2_train_compare.py).

It was pickled as __main__.BalancedXGB, which no other process can import, so
research/import_pipeline.py re-homes the fitted object onto this class and
asserts its probabilities are unchanged. Fitting stays in the pipeline."""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin


class BalancedXGB(BaseEstimator, ClassifierMixin):
    """Wrapper around a fitted XGBClassifier (attribute model_)."""

    def fit(self, X, y):  # sklearn requires the method; training is offline
        raise NotImplementedError("train in the pipeline (stage2_train_compare.py)")

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "model_")

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)
