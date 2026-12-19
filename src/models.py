"""Model factory, default parameters and (deliberately small) search spaces."""
from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src import config

DEFAULT_PARAMS = {
    "logistic_regression": {"C": 1.0},
    "decision_tree": {"max_depth": 8, "min_samples_leaf": 5},
    "random_forest": {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 2,
                      "max_features": "sqrt"},
    "xgboost": {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1},
    "lightgbm": {"n_estimators": 200, "num_leaves": 31, "learning_rate": 0.1,
                 "subsample": 0.8, "colsample_bytree": 0.8, "min_child_samples": 20},
}

# Smaller models for --quick runs (smoke tests, CI).
QUICK_OVERRIDES = {
    "random_forest": {"n_estimators": 30, "max_depth": 8},
    "xgboost": {"n_estimators": 60},
    "lightgbm": {"n_estimators": 60},
}

# Random search is sampled from these grids (kept modest: reasonable compute,
# and RF size is capped so the saved model stays deployable).
SEARCH_SPACES = {
    "logistic_regression": {"C": [0.001, 0.01, 0.1, 1, 10, 100]},
    "decision_tree": {"max_depth": [3, 5, 8, 12, 16], "min_samples_leaf": [1, 5, 20]},
    "random_forest": {"n_estimators": [50, 100, 150], "max_depth": [8, 10, 12],
                      "min_samples_leaf": [2, 5], "max_features": ["sqrt", "log2"]},
    "xgboost": {"n_estimators": [100, 200, 400], "max_depth": [3, 5, 7],
                "learning_rate": [0.03, 0.1, 0.2], "subsample": [0.7, 1.0],
                "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 5]},
    "lightgbm": {"n_estimators": [100, 200, 400], "num_leaves": [15, 31, 63],
                 "learning_rate": [0.03, 0.1, 0.2], "subsample": [0.7, 1.0],
                 "colsample_bytree": [0.6, 0.8, 1.0], "min_child_samples": [10, 20, 50]},
}


def effective_params(name: str, params: dict | None = None, quick: bool = False) -> dict:
    merged = dict(DEFAULT_PARAMS[name])
    if quick:
        merged.update(QUICK_OVERRIDES.get(name, {}))
    merged.update(params or {})
    return merged


def make_estimator(name: str, params: dict | None = None, *, balanced: bool = False,
                   pos_weight: float = 1.0, seed: int = config.RANDOM_SEED,
                   n_jobs: int = -1, quick: bool = False):
    """Build an unfitted classifier.

    ``balanced`` turns on the model's native class weighting; ``pos_weight``
    (negatives / positives in TRAIN) is used by XGBoost's scale_pos_weight.
    """
    if name not in DEFAULT_PARAMS:
        raise ValueError(f"Unknown model '{name}'. Options: {list(DEFAULT_PARAMS)}")
    p = effective_params(name, params, quick)
    cw = "balanced" if balanced else None
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed, **p)
    if name == "decision_tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=seed, **p)
    if name == "random_forest":
        return RandomForestClassifier(class_weight="balanced_subsample" if balanced else None,
                                      n_jobs=n_jobs, random_state=seed, **p)
    if name == "xgboost":
        return XGBClassifier(scale_pos_weight=pos_weight if balanced else 1.0,
                             tree_method="hist", eval_metric="aucpr", n_jobs=n_jobs,
                             random_state=seed, verbosity=0, **p)
    return LGBMClassifier(class_weight=cw, subsample_freq=1, n_jobs=n_jobs,
                          random_state=seed, verbose=-1, **p)
