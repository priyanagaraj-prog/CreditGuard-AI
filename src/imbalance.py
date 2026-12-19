"""Imbalanced-data strategies.

All samplers live INSIDE an imbalanced-learn Pipeline, which applies them only
while ``fit`` is running on training data. ``predict``/``predict_proba`` skip
them, so validation/test/real inputs are never resampled.
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from src import config

STRATEGIES = {
    "none": {
        "label": "Original (imbalanced)",
        "advantages": "Simplest; probabilities stay closest to real-world frequencies.",
        "limitations": "Models can ignore the rare class; recall is often poor at default thresholds.",
    },
    "class_weight": {
        "label": "Class weighting",
        "advantages": "No data is added or removed; cheap; works for every model here.",
        "limitations": "Very large weights can make training unstable and distort probabilities.",
    },
    "undersample": {
        "label": "Random undersampling",
        "advantages": "Fast training on a much smaller set.",
        "limitations": "Throws away most legitimate data (information loss) and inflates false positives.",
    },
    "smote": {
        "label": "SMOTE",
        "advantages": "Adds synthetic minority examples, giving models more fraud variety.",
        "limitations": "Synthetic points can be unrealistic or overlap legitimate data; slower; distorts probabilities.",
    },
    "smote_under": {
        "label": "SMOTE + undersampling",
        "advantages": "Balances both sides moderately; smaller than full SMOTE.",
        "limitations": "Combines the weaknesses of both; extra hyper-parameters to justify.",
    },
}


def uses_class_weight(strategy: str) -> bool:
    return strategy == "class_weight"


def build_samplers(strategy: str, seed: int = config.RANDOM_SEED,
                   n_minority: int | None = None) -> list[tuple[str, object]]:
    """Return pipeline steps (name, sampler) for a strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy '{strategy}'. Options: {list(STRATEGIES)}")
    # SMOTE needs k_neighbors < number of minority samples.
    k = 5 if n_minority is None else max(1, min(5, n_minority - 1))
    if strategy in ("none", "class_weight"):
        return []
    if strategy == "undersample":
        return [("undersample", RandomUnderSampler(
            sampling_strategy=config.UNDERSAMPLE_RATIO, random_state=seed))]
    smote = ("smote", SMOTE(sampling_strategy=config.SMOTE_RATIO, k_neighbors=k, random_state=seed))
    if strategy == "smote":
        return [smote]
    return [smote, ("undersample", RandomUnderSampler(
        sampling_strategy=config.SMOTE_UNDER_RATIO, random_state=seed))]
