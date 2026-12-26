"""Pipelines, tuning and evaluation for the diabetes data.

Models (one scikit-learn / imbalanced-learn pipeline each):
  random_forest      StandardScaler -> KNNImputer -> [SMOTE] -> RandomForest
  xgboost            XGBoost on data that still contains NaN (native handling)
  xgboost_monotone   same, with monotone-increasing constraints on glucose, BMI, age

Imbalance strategies (compared for every model):
  none      do nothing
  weights   RandomForest class_weight="balanced" / XGBoost scale_pos_weight=neg/pos
  smote     SMOTE inside the pipeline, so it is fitted on each training fold only

SMOTE cannot take NaN, so the "smote" XGBoost pipelines need an imputer in front
of it (scaler + KNNImputer, same as the forest). Those two variants therefore
differ from the other XGBoost runs in two ways at once: SMOTE and imputation.

Run:  python models.py            (writes everything to ./results)
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    learning_curve,
    train_test_split,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

from cleaning import FEATURES, TARGET, load_clean

MODELS = ["random_forest", "xgboost", "xgboost_monotone"]
STRATEGIES = ["none", "weights", "smote"]
SPLITS = {"80/20": 0.20, "50/50": 0.50}  # label -> test fraction
MONOTONE_UP = ["glucose", "bmi", "age"]

N_ITER = 30  # candidates per RandomizedSearchCV
CV_SPLITS = 5
CV_REPEATS = 2
SCORING = "balanced_accuracy"

DATA_PATH = Path(__file__).parents[1] / "data" / "patients.xlsx"
OUT_DIR = Path(__file__).parents[1] / "results"


# ---------------------------------------------------------------- pipelines
def monotone_constraints():
    """Tuple aligned with FEATURES: +1 for glucose/bmi/age, 0 elsewhere."""
    return tuple(1 if f in MONOTONE_UP else 0 for f in FEATURES)


def build_pipeline(model, strategy, y_train=None, seed=0, n_jobs=1):
    """Return an (unfitted) pipeline for one model x imbalance strategy.

    y_train is only used to set XGBoost's scale_pos_weight (neg/pos) when
    strategy == "weights".
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")

    steps = []
    needs_imputer = model == "random_forest" or strategy == "smote"
    if needs_imputer:
        # Scale first so KNN distances are not dominated by insulin; trees are
        # indifferent to the scaling. StandardScaler ignores NaN when fitting.
        steps.append(("scaler", StandardScaler()))
        steps.append(("imputer", KNNImputer(n_neighbors=5)))
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=seed)))

    if model == "random_forest":
        clf = RandomForestClassifier(
            class_weight="balanced" if strategy == "weights" else None,
            random_state=seed,
            n_jobs=n_jobs,
        )
    else:
        kwargs = dict(
            tree_method="hist",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=n_jobs,
            verbosity=0,
        )
        if strategy == "weights":
            if y_train is None:
                raise ValueError("y_train is required for scale_pos_weight")
            y = np.asarray(y_train)
            kwargs["scale_pos_weight"] = float((y == 0).sum() / (y == 1).sum())
        if model == "xgboost_monotone":
            kwargs["monotone_constraints"] = monotone_constraints()
        clf = XGBClassifier(**kwargs)
    steps.append(("clf", clf))
    return Pipeline(steps)


def param_distributions(model):
    """Search space. Identical for the two XGBoost variants, so with the same
    random_state they see the same 30 candidates (a paired comparison)."""
    if model == "random_forest":
        return {
            "clf__n_estimators": randint(100, 500),
            "clf__max_depth": [None, 3, 5, 8, 12],
            "clf__min_samples_leaf": randint(1, 15),
            "clf__min_samples_split": randint(2, 20),
            "clf__max_features": ["sqrt", "log2", 0.5],
        }
    return {
        "clf__n_estimators": randint(100, 500),
        "clf__learning_rate": loguniform(0.01, 0.3),
        "clf__max_depth": randint(2, 7),
        "clf__min_child_weight": randint(1, 10),
        "clf__subsample": uniform(0.6, 0.4),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__reg_lambda": loguniform(0.1, 10),
        "clf__gamma": uniform(0, 2),
    }


def make_cv(seed):
    return RepeatedStratifiedKFold(
        n_splits=CV_SPLITS, n_repeats=CV_REPEATS, random_state=seed
    )


# --------------------------------------------------------------- evaluation
def tune(model, strategy, X_train, y_train, seed, n_jobs=2, n_iter=N_ITER):
    pipe = build_pipeline(model, strategy, y_train=y_train, seed=seed)
    search = RandomizedSearchCV(
        pipe,
        param_distributions(model),
        n_iter=n_iter,
        scoring=SCORING,
        cv=make_cv(seed),
        random_state=seed,
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def test_metrics(estimator, X_test, y_test):
    pred = estimator.predict(X_test)
    proba = estimator.predict_proba(X_test)[:, 1]
    return {
        "test_balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "test_accuracy": accuracy_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, proba),
        "test_recall_pos": recall_score(y_test, pred, pos_label=1),
        "test_recall_neg": recall_score(y_test, pred, pos_label=0),
        "test_f1_pos": f1_score(y_test, pred, pos_label=1),
    }


def run_grid(df, seeds, n_iter=N_ITER, n_jobs=2, log=print):
    """Every split x seed x model x strategy. Returns (results_df, best_params)."""
    X, y = df[FEATURES], df[TARGET]
    rows, best_params = [], {}
    for split_label, test_size in SPLITS.items():
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=test_size, stratify=y, random_state=seed
            )
            for model in MODELS:
                for strategy in STRATEGIES:
                    t0 = time.time()
                    search = tune(model, strategy, X_tr, y_tr, seed, n_jobs, n_iter)
                    row = {
                        "split": split_label,
                        "seed": seed,
                        "model": model,
                        "strategy": strategy,
                        "n_train": len(X_tr),
                        "n_test": len(X_te),
                        "cv_balanced_accuracy": search.best_score_,
                        "fit_seconds": time.time() - t0,
                    }
                    row.update(test_metrics(search.best_estimator_, X_te, y_te))
                    rows.append(row)
                    best_params[f"{split_label}|{seed}|{model}|{strategy}"] = {
                        k: (v.item() if hasattr(v, "item") else v)
                        for k, v in search.best_params_.items()
                    }
                    log(
                        f"[{split_label} seed={seed}] {model:17s} {strategy:8s} "
                        f"cv={row['cv_balanced_accuracy']:.3f} "
                        f"test_bacc={row['test_balanced_accuracy']:.3f} "
                        f"({row['fit_seconds']:.0f}s)"
                    )
    return pd.DataFrame(rows), best_params


def summarise(results):
    metrics = [
        "cv_balanced_accuracy",
        "test_balanced_accuracy",
        "test_accuracy",
        "test_roc_auc",
        "test_recall_pos",
        "test_recall_neg",
    ]
    grouped = results.groupby(["split", "model", "strategy"])[metrics]
    return grouped.agg(["mean", "std"])


def monotone_cost(results):
    """Paired difference monotone - unconstrained XGBoost, per split/strategy.

    Pairs share the seed (same split, same 30 candidates, same CV folds).
    Negative delta means the constraints cost performance.
    """
    metrics = ["cv_balanced_accuracy", "test_balanced_accuracy", "test_accuracy"]
    base = results[results.model == "xgboost"].set_index(["split", "seed", "strategy"])
    mono = results[results.model == "xgboost_monotone"].set_index(
        ["split", "seed", "strategy"]
    )
    delta = (mono[metrics] - base[metrics]).reset_index()
    out = []
    for (split, strategy), g in delta.groupby(["split", "strategy"]):
        row = {"split": split, "strategy": strategy, "n_pairs": len(g)}
        for m in metrics:
            row[f"{m}_delta_mean"] = g[m].mean()
            row[f"{m}_delta_se"] = g[m].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


# ------------------------------------------------------------ learning curve
# Validated categorical slots 1-3 (blue, orange, aqua), light surface.
STRATEGY_COLOURS = {"none": "#257de0", "weights": "#f47230", "smote": "#00b894"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def learning_curves(df, best_params, seed, outfile, n_jobs=2):
    """One panel per model, one line per imbalance strategy, on the 80% training
    portion of the 80/20 split, using the parameters tuned on that same portion."""
    X, y = df[FEATURES], df[TARGET]
    X_tr, _, y_tr, _ = train_test_split(
        X, y, test_size=SPLITS["80/20"], stratify=y, random_state=seed
    )
    sizes = np.linspace(0.2, 1.0, 5)
    records = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, model in zip(axes, MODELS):
        for strategy in STRATEGIES:
            params = best_params[f"80/20|{seed}|{model}|{strategy}"]
            pipe = build_pipeline(model, strategy, y_train=y_tr, seed=seed)
            pipe.set_params(**params)
            n_abs, train_sc, val_sc = learning_curve(
                pipe,
                X_tr,
                y_tr,
                train_sizes=sizes,
                cv=make_cv(seed),
                scoring=SCORING,
                n_jobs=n_jobs,
            )
            colour = STRATEGY_COLOURS[strategy]
            v_mu, v_sd = val_sc.mean(1), val_sc.std(1)
            t_mu = train_sc.mean(1)
            ax.fill_between(n_abs, v_mu - v_sd, v_mu + v_sd, color=colour, alpha=0.12, lw=0)
            ax.plot(n_abs, t_mu, color=colour, lw=1.2, ls=(0, (4, 3)), alpha=0.8)
            ax.plot(n_abs, v_mu, color=colour, lw=2, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1.5, label=strategy)
            for n, t, v, s in zip(n_abs, t_mu, v_mu, v_sd):
                records.append(
                    dict(model=model, strategy=strategy, n_train=int(n),
                         train_balanced_accuracy=t, cv_balanced_accuracy=v, cv_sd=s)
                )
        ax.set_title(model.replace("_", " "), color=INK, fontsize=12, loc="left")
        ax.set_xlabel("training examples", color=INK_2)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
    axes[0].set_ylabel("balanced accuracy", color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False,
               labelcolor=INK_2, title=None)
    fig.suptitle(
        "Learning curves: solid = cross-validated, dashed = training, band = +/-1 sd",
        color=INK, fontsize=12, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(outfile, dpi=150, facecolor="white")
    plt.close(fig)
    return pd.DataFrame(records)


# --------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--n-iter", type=int, default=N_ITER)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    args.out.mkdir(exist_ok=True, parents=True)
    df = load_clean(DATA_PATH)
    print(f"cleaned data: {df.shape}, positives={int(df[TARGET].sum())}")

    results, best_params = run_grid(df, args.seeds, args.n_iter, args.n_jobs)
    results.to_csv(args.out / "results_long.csv", index=False)
    (args.out / "best_params.json").write_text(json.dumps(best_params, indent=2))

    summary = summarise(results)
    summary.to_csv(args.out / "summary.csv")
    cost = monotone_cost(results)
    cost.to_csv(args.out / "monotone_cost.csv", index=False)

    lc = learning_curves(df, best_params, args.seeds[0],
                         args.out / "learning_curves.png", args.n_jobs)
    lc.to_csv(args.out / "learning_curves.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n== summary (mean over seeds) ==")
    print(summary.xs("mean", axis=1, level=1).round(3))
    print("\n== monotone minus unconstrained XGBoost (paired) ==")
    print(cost.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
