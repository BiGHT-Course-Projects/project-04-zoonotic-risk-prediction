import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.discrete.discrete_model import NegativeBinomial


class NegativeBinomialRegressor:
    """Ordinary NB2 regression for prepared numeric features."""

    def __init__(self, max_iter=1000, optimizer="bfgs"):
        self.max_iter = max_iter
        self.optimizer = optimizer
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

    def fit(self, X, y):
        self.result_ = None
        self.scaler_ = None

        X = self._validate_X(X)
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

        result = model.fit(
            start_params=start_params,
            method=self.optimizer,
            maxiter=self.max_iter,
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

        X_scaled = self.scaler_.transform(X)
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
