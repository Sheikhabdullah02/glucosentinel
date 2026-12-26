"""Run the whole analysis:  python main.py data.xlsx outdir

Steps: clean -> EDA figures -> 80/20 split -> tune random forest and XGBoost
(RandomizedSearchCV, 30 candidates, repeated stratified 5-fold, balanced
accuracy) -> evaluate both on the untouched test set -> write figures + tables.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import evaluate as ev
import models
from cleaning import FEATURES, TARGET, load_clean


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("data", type=Path, help="input .xlsx (sheet 'Data', header on row 2)")
    p.add_argument("outdir", type=Path, help="folder for figures and tables")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--strategy", choices=models.STRATEGIES, default="weights",
                   help="class-imbalance handling for both models")
    p.add_argument("--n-iter", type=int, default=models.N_ITER,
                   help="RandomizedSearchCV candidates per model")
    p.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--n-perm", type=int, default=5000, help="permutation-test swaps")
    p.add_argument("--n-jobs", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. clean ---------------------------------------------------------------
    df = load_clean(args.data)
    df.to_csv(out / "cleaned_data.csv", index=False)
    print(f"cleaned: {df.shape[0]} rows, {int(df[TARGET].sum())} positives")

    # 2. EDA figures ---------------------------------------------------------
    ev.plot_class_balance(df, out / "class_balance.png")
    ev.plot_feature_distributions(df, out / "feature_distributions.png")
    ev.plot_correlation(df, out / "correlation_heatmap.png")

    # 3. split + tune ----------------------------------------------------------
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )
    print(f"split: train={len(X_tr)} test={len(X_te)} (strategy={args.strategy})")

    fitted, best_params = {}, {}
    for model in ("random_forest", "xgboost"):
        search = models.tune(model, args.strategy, X_tr, y_tr, args.seed,
                             args.n_jobs, args.n_iter)
        fitted[model] = search.best_estimator_
        best_params[model] = {k: (v.item() if hasattr(v, "item") else v)
                              for k, v in search.best_params_.items()}
        print(f"tuned {model}: cv balanced accuracy = {search.best_score_:.3f}")

    # 4. held-out predictions --------------------------------------------------
    preds = {}
    for model, est in fitted.items():
        preds[model] = (est.predict(X_te), est.predict_proba(X_te)[:, 1])

    # 5. metrics with bootstrap CIs, paired permutation test -------------------
    ci = ev.bootstrap_ci(y_te, preds, n_boot=args.n_boot, seed=args.seed)
    ci.to_csv(out / "results_table.csv", index=False)
    wide = ev.wide_results_table(ci)
    (out / "results_table.md").write_text(
        f"Held-out test set, n = {len(y_te)}; estimate [95% bootstrap CI, "
        f"{args.n_boot} resamples]\n\n" + wide.to_markdown() + "\n")

    perm = ev.paired_permutation_test(
        y_te, preds["random_forest"], preds["xgboost"],
        n_perm=args.n_perm, seed=args.seed)
    perm = perm.rename(columns={"model_a": "random_forest", "model_b": "xgboost",
                                "diff_a_minus_b": "rf_minus_xgb"})
    perm.to_csv(out / "permutation_test.csv", index=False)

    # 6. figures ----------------------------------------------------------------
    ev.plot_confusion_matrices(y_te, preds, out / "confusion_matrices.png")
    ev.plot_pr_curves(y_te, preds, out / "precision_recall_curves.png")
    history = ev.boosting_rounds(best_params["xgboost"], X_tr, y_tr, seed=args.seed)
    history.to_csv(out / "xgboost_boosting_rounds.csv", index=False)
    ev.plot_boosting_rounds(history, out / "xgboost_boosting_rounds.png")

    (out / "run_info.json").write_text(json.dumps({
        "data": str(args.data), "seed": args.seed, "strategy": args.strategy,
        "n_train": len(X_tr), "n_test": len(X_te), "n_iter": args.n_iter,
        "cv": f"repeated stratified {models.CV_SPLITS}-fold x{models.CV_REPEATS}",
        "scoring": models.SCORING, "best_params": best_params,
        "seconds": round(time.time() - t0, 1)}, indent=2))

    pd.set_option("display.width", 160)
    print("\n" + wide.to_string())
    print("\npaired permutation test (RF - XGBoost):")
    print(perm.round(4).to_string(index=False))
    print(f"\nwrote results to {out}/  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
