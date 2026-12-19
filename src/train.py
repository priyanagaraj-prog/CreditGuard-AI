"""End-to-end training experiment.

Stages
  1. Load + validate data, remove exact duplicates, stratified 60/20/20 split.
  2. Compare every model x imbalance strategy with default parameters
     (validation AUPRC).
  3. For each model: random hyper-parameter search with its best strategy
     (validation AUPRC).
  4. Choose the final model on VALIDATION AUPRC; tune its threshold on
     validation. Only then touch the test set.
  5. Evaluate all tuned models on the test set; robustness check on a
     chronological split; explainability; save everything.

The test set is never used for tuning, thresholds or model selection.
"""
from __future__ import annotations

import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterGrid, ParameterSampler

from src import config, evaluate, explainability, imbalance
from src import models as zoo
from src.data_loader import load_dataset
from src.preprocessing import clean_training_frame, preprocessing_steps
from src.splitting import (DataSplit, assert_enough_fraud, check_fraud_counts,
                           chronological_split, stratified_split)
from src.utils import save_json, utc_now_iso


def build_pipeline(model_name: str, strategy: str, params: dict | None, *, n_minority: int,
                   pos_weight: float, seed: int, n_jobs: int, quick: bool) -> ImbPipeline:
    """preprocess -> [sampler(s)] -> classifier. Samplers act only during fit."""
    steps = preprocessing_steps()
    steps += imbalance.build_samplers(strategy, seed=seed, n_minority=n_minority)
    steps.append(("clf", zoo.make_estimator(
        model_name, params, balanced=imbalance.uses_class_weight(strategy),
        pos_weight=pos_weight, seed=seed, n_jobs=n_jobs, quick=quick)))
    return ImbPipeline(steps)


def _fit_score(model_name, strategy, params, split: DataSplit, *, seed, n_jobs, quick):
    n_pos = int(split.y_train.sum())
    n_neg = int(len(split.y_train) - n_pos)
    pipe = build_pipeline(model_name, strategy, params, n_minority=n_pos,
                          pos_weight=n_neg / max(n_pos, 1), seed=seed, n_jobs=n_jobs, quick=quick)
    t0 = time.time()
    pipe.fit(split.X_train, split.y_train)
    seconds = time.time() - t0
    return pipe, pipe.predict_proba(split.X_val)[:, 1], seconds


def _rationale(final: dict, ranking: list[tuple[str, float]], n_val_fraud: int) -> str:
    text = (f"Chosen by the highest validation Average Precision (AUPRC = {final['validation']['auprc']:.4f}) "
            f"among {len(ranking)} tuned candidates, because AUPRC is threshold-independent and "
            f"focuses on the rare fraud class. The decision threshold {final['threshold']:.4f} maximises "
            f"F{config.THRESHOLD_BETA:g} on validation data (validation precision "
            f"{final['validation']['precision']:.3f}, recall {final['validation']['recall']:.3f}).")
    if len(ranking) > 1:
        gap = ranking[0][1] - ranking[1][1]
        text += (f" Runner-up: {config.DISPLAY_NAMES[ranking[1][0]]} (AUPRC {ranking[1][1]:.4f}, gap {gap:.4f}).")
        if gap < 0.01:
            text += (f" The gap is small and validation contains only {n_val_fraud} fraud cases, "
                     "so the ranking between these two should be treated as uncertain.")
    return text


def _robustness(df: pd.DataFrame, cfg: dict, *, seed, n_jobs, quick, log) -> dict:
    split = chronological_split(df)
    problems = check_fraud_counts(split)
    info = {"split": split.summary()}
    if problems:
        return {**info, "status": "skipped", "reason": "; ".join(problems)}
    log("Robustness: retraining the selected configuration on a chronological split ...")
    pipe, val_proba, _ = _fit_score(cfg["model"], cfg["strategy"], cfg["params"], split,
                                    seed=seed, n_jobs=n_jobs, quick=quick)
    thr, _ = evaluate.best_threshold(split.y_val, val_proba)
    test_proba = pipe.predict_proba(split.X_test)[:, 1]
    return {**info, "status": "ok", "threshold": thr,
            "validation": evaluate.compute_metrics(split.y_val, val_proba, thr),
            "test": evaluate.compute_metrics(split.y_test, test_proba, thr)}


def run_training(dataset_path=None, *, quick: bool = False,
                 n_iter: int = config.DEFAULT_TUNING_ITERATIONS, models: list[str] | None = None,
                 strategies: list[str] | None = None, seed: int = config.RANDOM_SEED,
                 n_jobs: int = -1, log=print) -> dict:
    t_start = time.time()
    model_names = models or list(config.MODEL_NAMES)
    strategy_names = strategies or list(imbalance.STRATEGIES)
    for m in model_names:
        if m not in zoo.DEFAULT_PARAMS:
            raise ValueError(f"Unknown model '{m}'")
    if quick:
        n_iter = min(n_iter, 2)

    # ---- 1. data
    df_raw, report = load_dataset(dataset_path)
    log(report.summary())
    df, cleaning = clean_training_frame(df_raw)
    log(f"Cleaning: {cleaning}")
    split = stratified_split(df, seed)
    assert_enough_fraud(split)
    log("Split summary: " + str(split.summary()))

    # ---- 2. strategy comparison (default params)
    stage1, best = [], {}
    for m in model_names:
        for s in strategy_names:
            pipe, proba, secs = _fit_score(m, s, {}, split, seed=seed, n_jobs=n_jobs, quick=quick)
            ap = float(average_precision_score(split.y_val, proba))
            thr, f = evaluate.best_threshold(split.y_val, proba)
            stage1.append({"model": m, "strategy": s, "val_auprc": ap,
                           "val_best_f1": f, "fit_seconds": secs})
            log(f"[stage 1] {m:<20} {s:<12} val AUPRC={ap:.4f}  ({secs:.1f}s)")
            if m not in best or ap > best[m]["val_auprc"]:
                best[m] = {"strategy": s, "params": {}, "val_auprc": ap, "pipe": pipe,
                           "val_proba": proba, "fit_seconds": secs}

    # ---- 3. hyper-parameter search (validation only)
    trials = []
    for m in model_names:
        b = best[m]
        space = zoo.SEARCH_SPACES[m]
        k = min(n_iter, len(ParameterGrid(space)))
        for params in ParameterSampler(space, n_iter=k, random_state=seed):
            pipe, proba, secs = _fit_score(m, b["strategy"], params, split, seed=seed, n_jobs=n_jobs, quick=quick)
            ap = float(average_precision_score(split.y_val, proba))
            trials.append({"model": m, "strategy": b["strategy"], "params": str(params),
                           "val_auprc": ap, "fit_seconds": secs})
            log(f"[stage 2] {m:<20} {params}  val AUPRC={ap:.4f}")
            if ap > b["val_auprc"]:
                b.update({"params": dict(params), "val_auprc": ap, "pipe": pipe,
                          "val_proba": proba, "fit_seconds": secs})
        b["effective_params"] = zoo.effective_params(m, b["params"], quick)
        b["threshold"], b["val_best_f"] = evaluate.best_threshold(split.y_val, b["val_proba"])

    # ---- 4. choose the final model using VALIDATION only
    ranking = sorted(((m, best[m]["val_auprc"]) for m in model_names), key=lambda x: -x[1])
    final_name = ranking[0][0]

    # ---- 5. test-set evaluation (first time the test set is used)
    per_model, test_results, rows = {}, {}, []
    for m in model_names:
        b = best[m]
        test_proba = b["pipe"].predict_proba(split.X_test)[:, 1]
        train_proba = b["pipe"].predict_proba(split.X_train)[:, 1]
        val_m = evaluate.compute_metrics(split.y_val, b["val_proba"], b["threshold"])
        test_m = evaluate.compute_metrics(split.y_test, test_proba, b["threshold"])
        train_ap = float(average_precision_score(split.y_train, train_proba))
        per_model[m] = {"display_name": config.DISPLAY_NAMES[m], "strategy": b["strategy"],
                        "params": b["effective_params"], "threshold": b["threshold"],
                        "train_auprc": train_ap, "validation": val_m, "test": test_m,
                        "fit_seconds": b["fit_seconds"]}
        test_results[m] = {"y_true": split.y_test.to_numpy(), "proba": test_proba,
                           "metrics": test_m, "label": config.DISPLAY_NAMES[m]}
        cm = test_m["confusion_matrix"]
        rows.append({"model": config.DISPLAY_NAMES[m], "strategy": imbalance.STRATEGIES[b["strategy"]]["label"],
                     "threshold": b["threshold"], "val_auprc": val_m["auprc"],
                     "test_accuracy": test_m["accuracy"], "test_precision": test_m["precision"],
                     "test_recall": test_m["recall"], "test_f1": test_m["f1"],
                     "test_roc_auc": test_m["roc_auc"], "test_auprc": test_m["auprc"],
                     "TN": cm["tn"], "FP": cm["fp"], "FN": cm["fn"], "TP": cm["tp"],
                     "train_auprc": train_ap, "selected": m == final_name})
    comparison = pd.DataFrame(rows).sort_values("val_auprc", ascending=False).reset_index(drop=True)

    final = per_model[final_name]
    final_block = {"model": final_name, "display_name": final["display_name"],
                   "strategy": final["strategy"],
                   "strategy_label": imbalance.STRATEGIES[final["strategy"]]["label"],
                   "params": final["params"], "threshold": final["threshold"],
                   "validation": final["validation"], "test": final["test"]}
    prevalence = float(split.y_test.mean())

    # ---- robustness (chronological)
    robustness = _robustness(df, {"model": final_name, "strategy": final["strategy"],
                                  "params": best[final_name]["params"]},
                             seed=seed, n_jobs=n_jobs, quick=quick, log=log)

    # ---- explainability on the final model (validation data)
    importance = explainability.global_importance(best[final_name]["pipe"], split.X_val, split.y_val)
    importance["model"] = final_name

    # ---- persist
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (config.MODELS_DIR / "candidates").mkdir(parents=True, exist_ok=True)
    for m in model_names:
        joblib.dump(best[m]["pipe"], config.model_path(f"candidates/{m}.joblib"), compress=3)
    joblib.dump(best[final_name]["pipe"], config.model_path(), compress=3)

    metadata = {
        "model_name": final_name, "display_name": final["display_name"],
        "strategy": final["strategy"], "strategy_label": final_block["strategy_label"],
        "params": final["params"], "threshold": final["threshold"],
        "threshold_rule": f"maximise F{config.THRESHOLD_BETA:g} on validation data",
        "risk_medium_fraction": config.RISK_MEDIUM_FRACTION,
        "feature_columns": config.FEATURE_COLUMNS, "trained_at": utc_now_iso(),
        "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
        "split": split.summary(), "cleaning": cleaning, "quick_mode": quick, "seed": seed,
        "disclaimer": config.DISCLAIMER,
    }
    metrics = {
        "generated_at": utc_now_iso(), "primary_split": "stratified_random (60/20/20)",
        "primary_split_reason": ("Stratified random splitting gives each part enough fraud cases for "
                                 "stable model selection; the chronological split is run as a robustness check."),
        "selection_rule": "Highest validation AUPRC; threshold tuned on validation; test set used once.",
        "selection_rationale": _rationale(final_block, ranking, int(split.y_val.sum())),
        "final": final_block, "models": per_model,
        "naive_baseline": {"accuracy_always_legit": 1 - prevalence, "recall_always_legit": 0.0},
        "robustness_chronological": robustness, "split_summary": split.summary(),
        "cleaning": cleaning, "confusion_explanations": evaluate.CONFUSION_EXPLANATIONS,
        "quick_mode": quick, "training_seconds": time.time() - t_start,
    }
    strat_df = pd.DataFrame(stage1)
    strat_pivot = strat_df.pivot(index="model", columns="strategy", values="val_auprc").reset_index()
    strat_pivot["model"] = strat_pivot["model"].map(config.DISPLAY_NAMES)

    save_json(config.metadata_path(), metadata)
    save_json(config.artifact_path("metrics.json"), metrics)
    comparison.to_csv(config.artifact_path("model_comparison.csv"), index=False)
    strat_df.to_csv(config.artifact_path("strategy_comparison.csv"), index=False)
    pd.DataFrame(trials).to_csv(config.artifact_path("tuning_trials.csv"), index=False)
    save_json(config.artifact_path("curves.json"), {
        m: {"label": config.DISPLAY_NAMES[m], **evaluate.curve_points(r["y_true"], r["proba"])}
        for m, r in test_results.items()})
    save_json(config.artifact_path("feature_importance.json"), importance)

    # Decision-tree depth sweep: training vs validation AUPRC (overfitting view).
    if "decision_tree" in model_names:
        sweep = []
        for d in [2, 3, 4, 6, 8, 12, 16, 24, None]:
            p, vp, _ = _fit_score("decision_tree", best["decision_tree"]["strategy"],
                                  {"max_depth": d}, split, seed=seed, n_jobs=n_jobs, quick=quick)
            sweep.append({"max_depth": "None" if d is None else d,
                          "train_auprc": float(average_precision_score(split.y_train, p.predict_proba(split.X_train)[:, 1])),
                          "val_auprc": float(average_precision_score(split.y_val, vp))})
        pd.DataFrame(sweep).to_csv(config.artifact_path("decision_tree_depth_sweep.csv"), index=False)

    # Real, anonymised test-set rows for the "Load sample transaction" button.
    rng = np.random.default_rng(seed)
    test_df = split.X_test.copy()
    test_df["Class"] = split.y_test.to_numpy()
    fr = test_df[test_df["Class"] == 1]
    lg = test_df[test_df["Class"] == 0]
    sample = pd.concat([fr.iloc[rng.permutation(len(fr))[:4]], lg.iloc[rng.permutation(len(lg))[:4]]])
    sample.to_csv(config.artifact_path("sample_transactions.csv"), index=False)

    evaluate.save_evaluation_figures(test_results, config.REPORTS_DIR / "figures")
    evaluate.write_model_report(config.REPORTS_DIR / "model_report.md", metrics, comparison, strat_pivot)
    (config.REPORTS_DIR / "classification_report.txt").write_text(
        evaluate.classification_report_text(split.y_test, test_results[final_name]["proba"],
                                            final["threshold"]), encoding="utf-8")
    log(f"Done in {time.time() - t_start:.0f}s. Selected: {final['display_name']} "
        f"({final_block['strategy_label']}), threshold {final['threshold']:.4f}")
    return metrics
