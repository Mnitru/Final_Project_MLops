"""Classical models built from conf/model/*.yaml."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB


def build_classifier(model_cfg, seed: int):
    """Create the scikit-learn estimator described by a model config."""
    if model_cfg.estimator == "logistic_regression":
        # The config keeps the usual inverse regularisation strength C (as in the original
        # script); scikit-learn >= 1.10 deprecates C in favour of alpha = 1 / C (same model).
        return LogisticRegression(
            alpha=1.0 / float(model_cfg.C),
            max_iter=int(model_cfg.max_iter),
            solver=model_cfg.solver,
            random_state=seed,
        )
    if model_cfg.estimator == "multinomial_nb":
        return MultinomialNB(alpha=float(model_cfg.alpha), fit_prior=bool(model_cfg.fit_prior))
    raise ValueError(f"Unknown estimator '{model_cfg.estimator}'")
