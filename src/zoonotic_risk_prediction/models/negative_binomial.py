import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.discrete.discrete_model import NegativeBinomial


class NegativeBinomialRegressor:
    """NB2 regression with optional L1 regularization on standardized features."""

    def __init__(
        self,
        max_iter=1000,
        optimizer="bfgs",
        regularization_strength=0.0,
        log1p_features=None,
    ):
        self.max_iter = max_iter
        self.optimizer = optimizer
        self.regularization_strength = regularization_strength
        self.log1p_features = list(log1p_features or [])
        self.log1p_indices_ = None
        self.result_ = None
        self.n_features_ = None
        self.scaler_ = None

    @staticmethod
    def _validate_X(X):
        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a 2D numeric feature matrix.")
        if not np.isfinite(X).all():
            raise ValueError("X contains missing or infinite values.")

        return X

    @staticmethod
    def _add_bias(X):
        return np.column_stack([np.ones(X.shape[0]), X])

    def set_feature_names(self, feature_names):
        """Resolve configured transformations using the training feature order."""
        missing = set(self.log1p_features) - set(feature_names)
        if missing:
            raise ValueError(
                f"Features requested for log1p are missing: {sorted(missing)}"
            )
        self.log1p_indices_ = [
            feature_names.index(name) for name in self.log1p_features
        ]

    def _transform_features(self, X):
        """Apply stored count transformations without modifying the input."""
        indices = getattr(self, "log1p_indices_", None)
        if indices is None:
            if getattr(self, "log1p_features", []):
                raise ValueError(
                    "Call set_feature_names before fitting with log1p features."
                )
            return X
        if not indices:
            return X
        X = X.copy()
        if np.any(X[:, indices] < 0):
            raise ValueError("Features selected for log1p must be non-negative.")
        X[:, indices] = np.log1p(X[:, indices])
        return X

    def fit(self, X, y):
        self.result_ = None
        self.scaler_ = None
        if (
            not np.isfinite(self.regularization_strength)
            or self.regularization_strength < 0
        ):
            raise ValueError("regularization_strength must be finite and non-negative.")

        X = self._transform_features(self._validate_X(X))
        y = np.asarray(y, dtype=float)

        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must contain one count per row of X.")
        if not np.isfinite(y).all():
            raise ValueError("y contains missing or infinite values.")
        if np.any(y < 0) or np.any(y != np.floor(y)):
            raise ValueError("y must contain nonnegative integer counts.")
        if not np.any(y > 0):
            raise ValueError("Training requires at least one positive count.")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = NegativeBinomial(
            endog=y,
            exog=self._add_bias(X_scaled),
            loglike_method="nb2",
            missing="raise",
        )

        start_params = np.r_[np.log(y.mean()), np.zeros(X_scaled.shape[1]), 1.0]

        if self.regularization_strength == 0:
            result = model.fit(
                start_params=start_params,
                method=self.optimizer,
                maxiter=self.max_iter,
                disp=False,
            )
        else:
            # statsmodels penalizes the summed likelihood; scale by sample size
            # to express strength relative to the mean negative log-likelihood.
            penalty = np.r_[
                0.0,
                np.full(X_scaled.shape[1], self.regularization_strength * len(y)),
                0.0,
            ]
            result = model.fit_regularized(
                start_params=start_params,
                method="l1",
                alpha=penalty,
                maxiter=self.max_iter,  # pyright: ignore[reportArgumentType]
                disp=False,
            )

        if not result.mle_retvals["converged"]:
            raise RuntimeError("Negative-binomial model did not converge.")
        if not np.isfinite(result.params).all():
            raise RuntimeError("Fitted parameters are not finite.")
        if result.params[-1] <= 0:
            raise RuntimeError("Estimated dispersion must be positive.")

        self.n_features_ = X.shape[1]
        self.result_ = result
        self.scaler_ = scaler
        return self

    def predict(self, X):
        """Expected count, including the possibility of zero."""
        if self.result_ is None or self.scaler_ is None:
            raise RuntimeError("Fit the model before predicting.")

        X = self._validate_X(X)
        if X.shape[1] != self.n_features_:
            raise ValueError("Prediction features must match training features.")

        X_scaled = self.scaler_.transform(self._transform_features(X))
        return self.result_.predict(exog=self._add_bias(X_scaled))

    def predict_occurrence(self, X):
        """P(Y > 0), derived from the fitted NB2 distribution."""
        result = self.result_
        if result is None:
            raise RuntimeError("Fit the model before predicting.")

        mu = self.predict(X)
        alpha = result.params[-1]
        log_p_zero = -np.log1p(alpha * mu) / alpha

        return -np.expm1(log_p_zero)

    def predict_positive_mean(self, X):
        """E[Y | Y > 0], derived from the fitted NB2 distribution."""
        mu = self.predict(X)
        p_positive = self.predict_occurrence(X)

        return np.divide(mu, p_positive, out=np.ones_like(mu), where=p_positive > 0)

    def describe(self, feature_names=None):
        """Return the fitted model summary, optionally labeling coefficients with feature names."""
        if self.result_ is None:
            raise RuntimeError("Fit the model before describing it.")

        names = None
        if feature_names is not None:
            names = ["intercept", *feature_names, "alpha"]

        return str(self.result_.summary(xname=names))
