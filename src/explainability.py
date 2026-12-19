"""Model explainability: global importance and per-transaction contributions.

* Tree models: TreeSHAP values (XGBoost/LightGBM via their native
  ``pred_contribs``; Random Forest / Decision Tree via the ``shap`` library).
* Logistic regression: coefficient x scaled value (log-odds contribution).

IMPORTANT: V1..V28 are anonymised PCA components. A large contribution means
"this component pushed the model's score", NOT that the component has a
real-world meaning, and it is a statistical association rather than a cause.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

CAVEAT = ("Contributions describe how the model's score was influenced. Features "
          "V1-V28 are anonymised PCA components with no disclosed real-world meaning, "
          "and these are statistical associations, not causal reasons.")


def split_pipeline(pipe):
    """Return (fitted preprocessing pipeline, fitted classifier).

    The preprocessing steps are re-wrapped in a sklearn Pipeline (fitted objects
    are reused, not cloned); samplers are excluded because they only act in fit.
    """
    from sklearn.pipeline import Pipeline
    from src.preprocessing import PREPROCESS_STEP_NAMES
    pre = Pipeline([(n, pipe.named_steps[n]) for n in PREPROCESS_STEP_NAMES])
    return pre, pipe.named_steps["clf"]


def native_importance(clf, feature_names: list[str]) -> tuple[np.ndarray, str]:
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_, dtype=float), "Model feature importance (impurity / split gain)"
    if hasattr(clf, "coef_"):
        return np.abs(np.asarray(clf.coef_).ravel()), "|Coefficient| on scaled features"
    raise ValueError("Model exposes no native importance")


def contributions(clf, Xp: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Per-row, per-feature contribution towards the FRAUD score. Shape (n, f)."""
    name = type(clf).__name__
    if name == "LogisticRegression":
        return Xp.to_numpy() * np.asarray(clf.coef_).ravel(), "coefficient x value (log-odds)"
    if name == "XGBClassifier":
        import xgboost as xgb
        c = clf.get_booster().predict(xgb.DMatrix(Xp), pred_contribs=True)
        return np.asarray(c)[:, :-1], "TreeSHAP (XGBoost, log-odds)"
    if name == "LGBMClassifier":
        c = clf.predict(Xp, pred_contrib=True)
        return np.asarray(c)[:, :-1], "TreeSHAP (LightGBM, log-odds)"
    import shap
    values = shap.TreeExplainer(clf).shap_values(Xp)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, 1]
    return values, "TreeSHAP (probability units)"


def global_importance(pipe, X_ref: pd.DataFrame, y_ref: pd.Series,
                      n_legit: int = 1500, seed: int = config.RANDOM_SEED) -> dict:
    """Native importance + mean |contribution| on all fraud rows plus a legit sample."""
    pre, clf = split_pipeline(pipe)
    names = list(pre.get_feature_names_out())
    imp, method = native_importance(clf, names)
    out = {"native": sorted(({"feature": f, "importance": float(v)} for f, v in zip(names, imp)),
                            key=lambda d: -d["importance"]),
           "native_method": method, "contribution": None, "contribution_method": None,
           "contribution_note": None}
    try:
        fraud_idx = np.flatnonzero(y_ref.to_numpy() == 1)
        legit_idx = np.flatnonzero(y_ref.to_numpy() == 0)
        rng = np.random.default_rng(seed)
        legit_idx = rng.choice(legit_idx, size=min(n_legit, len(legit_idx)), replace=False)
        idx = np.concatenate([fraud_idx[:400], legit_idx])
        Xp = pre.transform(X_ref.iloc[idx])
        contrib, cmethod = contributions(clf, Xp)
        mean_abs = np.abs(contrib).mean(axis=0)
        out["contribution"] = sorted(({"feature": f, "importance": float(v)}
                                      for f, v in zip(names, mean_abs)), key=lambda d: -d["importance"])
        out["contribution_method"] = "Mean |" + cmethod + "|"
        out["contribution_note"] = (f"Computed on {len(fraud_idx[:400])} fraud rows plus "
                                    f"{len(legit_idx)} random legitimate rows from validation data.")
    except Exception as exc:  # SHAP can fail on some version combinations
        out["contribution_note"] = f"Contribution analysis unavailable ({type(exc).__name__}); showing model-native importance only."
    return out


def explain_rows(pipe, X: pd.DataFrame, top_k: int = 6) -> list[dict | None]:
    """Top contributing features for each row of already-validated raw features."""
    pre, clf = split_pipeline(pipe)
    try:
        Xp = pre.transform(X)
        contrib, method = contributions(clf, Xp)
    except Exception as exc:
        note = f"Explanation unavailable for this model ({type(exc).__name__})."
        return [{"method": None, "top_features": [], "note": note} for _ in range(len(X))]
    names = list(Xp.columns)
    results = []
    for i in range(len(Xp)):
        order = np.argsort(-np.abs(contrib[i]))[:top_k]
        results.append({
            "method": method,
            "top_features": [{
                "feature": names[j],
                "processed_value": float(Xp.iloc[i, j]),
                "contribution": float(contrib[i, j]),
                "direction": "raises fraud score" if contrib[i, j] > 0 else "lowers fraud score",
            } for j in order],
            "note": CAVEAT,
        })
    return results
