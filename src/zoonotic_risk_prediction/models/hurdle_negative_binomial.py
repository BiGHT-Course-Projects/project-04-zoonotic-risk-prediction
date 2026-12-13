"""Hurdle model with logistic occurrence and zero-truncated NB2 counts."""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.discrete.truncated_model import TruncatedLFNegativeBinomialP


class HurdleNegativeBinomialRegressor:
    """Predict expected counts using separate occurrence and positive-count models."""

    def __init__(self, max_iter=1000, optimizer="bfgs", occurrence_c=1.0):
        self.max_iter = max_iter
        self.optimizer = optimizer
        self.occurrence_c = occurrence_c
        self.scaler_ = None
        self.occurrence_model_ = None
        self.positive_model_ = None
        self.n_features_ = None

    @staticmethod
    def _validate_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("X must be a non-empty 2D feature matrix.")
        if not np.isfinite(X).all():
            raise ValueError("X contains missing or infinite values.")
        return X

    @staticmethod
    def _add_bias(X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def fit(self, X, y):
        """Fit occurrence on all rows and truncated counts on positive rows."""
        self.scaler_ = None
        self.occurrence_model_ = None
        self.positive_model_ = None
        self.n_features_ = None
        X = self._validate_X(X)
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one count per row of X.")
        if not np.isfinite(y).all() or np.any(y < 0) or np.any(y != np.floor(y)):
            raise ValueError("y must contain finite nonnegative integer counts.")
        positive = y > 0
        if not positive.any() or positive.all():
            raise ValueError("Hurdle training requires both zero and positive counts.")
        if (
            self.max_iter < 1
            or not np.isfinite(self.occurrence_c)
            or self.occurrence_c <= 0
        ):
            raise ValueError("max_iter and occurrence_c must be positive.")

        scaler = StandardScaler()
        scaled = scaler.fit_transform(X)
        occurrence = LogisticRegression(C=self.occurrence_c, max_iter=self.max_iter)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=ConvergenceWarning)
            try:
                occurrence.fit(scaled, positive.astype(int))
            except ConvergenceWarning as error:
                raise RuntimeError(
                    "Hurdle occurrence model did not converge."
                ) from error

        count_model = TruncatedLFNegativeBinomialP(
            endog=y[positive], exog=self._add_bias(scaled[positive]), truncation=0, p=2
        )
        result = count_model.fit(
            method=self.optimizer, maxiter=self.max_iter, disp=False
        )
        if not result.mle_retvals.get("converged", False):
            raise RuntimeError("Hurdle positive-count model did not converge.")
        if not np.isfinite(result.params).all() or result.params[-1] <= 0:
            raise RuntimeError(
                "Hurdle positive-count parameters or dispersion are invalid."
            )

        self.scaler_ = scaler
        self.occurrence_model_ = occurrence
        self.positive_model_ = result
        self.n_features_ = X.shape[1]
        return self

    def _scaled(self, X):
        if (
            self.scaler_ is None
            or self.occurrence_model_ is None
            or self.positive_model_ is None
        ):
            raise RuntimeError("Fit the model before predicting.")
        X = self._validate_X(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("Prediction features must match training features.")
        return self.scaler_.transform(X)

    def predict_occurrence(self, X):
        """Return the probability of at least one case."""
        scaled = self._scaled(X)
        assert self.occurrence_model_ is not None
        return self.occurrence_model_.predict_proba(scaled)[:, 1]

    def predict_positive_mean(self, X):
        """Return the zero-truncated expected count given at least one case."""
        scaled = self._scaled(X)
        assert self.positive_model_ is not None
        mean = np.asarray(
            self.positive_model_.predict(exog=self._add_bias(scaled), which="mean")
        )
        if not np.isfinite(mean).all() or np.any(mean < 1 - 1e-8):
            raise RuntimeError("Hurdle positive-count predictions are invalid.")
        return mean

    def predict(self, X):
        """Return the unconditional expected count."""
        return self.predict_occurrence(X) * self.predict_positive_mean(X)
