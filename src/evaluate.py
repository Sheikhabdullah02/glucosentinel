"""Evaluation and plotting for the diabetes models.

Everything here works on held-out predictions, so none of it influences model
selection. Functions return data frames / matplotlib figures; main.py decides
where they are saved.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from cleaning import FEATURES, TARGET
from models import build_pipeline

# Palette: validated categorical slots 1-2 (blue, orange) on a white surface.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
MODEL_COLOURS = {"random_forest": BLUE, "xgboost": ORANGE}
CLASS_COLOURS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "No diabetes (0)", 1: "Diabetes (1)"}
MODEL_LABELS = {"random_forest": "Random forest", "xgboost": "XGBoost"}


def _style(ax, grid_axis="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _save(fig, path):
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ metrics
def _precision(y, p, s):
    return precision_score(y, p, zero_division=0)


def _specificity(y, p, s):
    return recall_score(y, p, pos_label=0, zero_division=0)


METRICS = {
    "accuracy": lambda y, p, s: accuracy_score(y, p),
    "balanced_accuracy": lambda y, p, s: balanced_accuracy_score(y, p),
    "precision": _precision,
    "recall": lambda y, p, s: recall_score(y, p, zero_division=0),
    "specificity": _specificity,
    "f1": lambda y, p, s: f1_score(y, p, zero_division=0),
    "roc_auc": lambda y, p, s: roc_auc_score(y, s),
    "pr_auc": lambda y, p, s: average_precision_score(y, s),
}


def point_metrics(y, pred, proba):
    return {name: fn(y, pred, proba) for name, fn in METRICS.items()}


def bootstrap_ci(y, predictions, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for every metric and every model.

    predictions: {model: (pred, proba)}. All models share the same resamples of
    the test rows, so their intervals are directly comparable.
    Returns a long data frame: model, metric, estimate, ci_low, ci_high.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    draws = {m: {k: [] for k in METRICS} for m in predictions}
    done = 0
    while done < n_boot:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:  # AUC undefined; redraw
            continue
        for model, (pred, proba) in predictions.items():
            vals = point_metrics(y[idx], pred[idx], proba[idx])
            for k, v in vals.items():
                draws[model][k].append(v)
        done += 1

    rows = []
    for model, (pred, proba) in predictions.items():
        est = point_metrics(y, pred, proba)
        for k in METRICS:
            lo, hi = np.percentile(draws[model][k], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            rows.append(dict(model=model, metric=k, estimate=est[k],
                             ci_low=lo, ci_high=hi, n_test=n, n_boot=n_boot))
    return pd.DataFrame(rows)


# --------------------------------------------------------- permutation test
def _threshold_stats(y, P):
    """Vectorised threshold metrics for a matrix of predictions P (n_perm, n)."""
    pos, neg = y == 1, y == 0
    tp = ((P == 1) & pos).sum(1)
    fp = ((P == 1) & neg).sum(1)
    fn = ((P == 0) & pos).sum(1)
    tn = ((P == 0) & neg).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = tp / (tp + fn)
        spec = tn / (tn + fp)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (recall + spec) / 2,
        "f1": f1,
    }


def paired_permutation_test(y, a, b, n_perm=5000, seed=0):
    """Paired (sign-flip) permutation test between model a and model b.

    a, b: (pred, proba) on the SAME test rows. Under the null the two models
    are exchangeable, so for each row we swap their outputs with probability
    1/2 and recompute (metric_a - metric_b). Two-sided p-value with the +1
    correction. Reports accuracy, balanced accuracy, F1 (hard predictions) and
    ROC AUC / PR AUC (probabilities).
    """
    y = np.asarray(y)
    pred_a, proba_a = a
    pred_b, proba_b = b
    rng = np.random.default_rng(seed)
    swap = rng.random((n_perm, len(y))) < 0.5

    obs_a = point_metrics(y, pred_a, proba_a)
    obs_b = point_metrics(y, pred_b, proba_b)

    perm_a = _threshold_stats(y, np.where(swap, pred_b, pred_a))
    perm_b = _threshold_stats(y, np.where(swap, pred_a, pred_b))
    null = {k: perm_a[k] - perm_b[k] for k in perm_a}

    for name, fn in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score)]:
        diff = np.empty(n_perm)
        for i in range(n_perm):
            sa = np.where(swap[i], proba_b, proba_a)
            sb = np.where(swap[i], proba_a, proba_b)
            diff[i] = fn(y, sa) - fn(y, sb)
        null[name] = diff

    rows = []
    for k, d_null in null.items():
        d_obs = obs_a[k] - obs_b[k]
        p = (1 + np.sum(np.abs(d_null) >= abs(d_obs) - 1e-12)) / (1 + n_perm)
        rows.append(dict(metric=k, model_a=obs_a[k], model_b=obs_b[k],
                         diff_a_minus_b=d_obs, p_value=p, n_perm=n_perm))
    return pd.DataFrame(rows)


# ------------------------------------------------------ boosting per round
def boosting_rounds(best_params, X_train, y_train, seed=0, val_size=0.2):
    """Refit XGBoost (tuned params) on 80% of the TRAINING data and record the
    metric after every boosting round on that part and on the held-out 20%.
    The test set is never used. Returns a data frame: round, split, metric, value.
    """
    X_a, X_v, y_a, y_v = train_test_split(
        X_train, y_train, test_size=val_size, stratify=y_train, random_state=seed
    )
    pipe = build_pipeline("xgboost", "weights", y_train=y_a, seed=seed)
    if [name for name, _ in pipe.steps] != ["clf"]:
        raise RuntimeError("eval_set bypasses preprocessing; expected a bare classifier")
    pipe.set_params(**best_params, clf__eval_metric=["logloss", "error"])
    pipe.fit(X_a, y_a, clf__eval_set=[(X_a, y_a), (X_v, y_v)], clf__verbose=False)
    history = pipe.named_steps["clf"].evals_result()
    rows = []
    for key, split in [("validation_0", "train"), ("validation_1", "validation")]:
        for metric, values in history[key].items():
            for i, v in enumerate(values, start=1):
                rows.append(dict(round=i, split=split, metric=metric, value=v))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- figures
def plot_class_balance(df, path):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar([CLASS_NAMES[k] for k in counts.index], counts.values,
                  color=[CLASS_COLOURS[k] for k in counts.index], width=0.55)
    for bar, c in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 16,
                f"{c}  ({c / counts.sum():.1%})", ha="center", color=INK, fontsize=10)
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_ylabel("patients", color=INK_2)
    ax.set_title(f"Class balance (n = {counts.sum()})", loc="left", color=INK)
    _style(ax)
    _save(fig, path)


def plot_feature_distributions(df, path):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    for ax, feat in zip(axes.ravel(), FEATURES):
        col = df[feat].dropna()
        if feat == "pregnancies":  # integer counts: one bin per value, no empty gaps
            bins = np.arange(col.min() - 0.5, col.max() + 1.5, 1.0)
        else:
            bins = np.histogram_bin_edges(col, bins=24)
        for k in (0, 1):
            vals = df.loc[df[TARGET] == k, feat].dropna()
            ax.hist(vals, bins=bins, density=True, histtype="stepfilled",
                    color=CLASS_COLOURS[k], alpha=0.35, lw=0)
            ax.hist(vals, bins=bins, density=True, histtype="step",
                    color=CLASS_COLOURS[k], lw=1.8)
        miss = int(df[feat].isna().sum())
        ax.set_title(f"{feat}   (missing: {miss})", loc="left", color=INK, fontsize=10)
        ax.set_yticks([])
        _style(ax, grid_axis=None)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOURS[k], alpha=0.6)
               for k in (0, 1)]
    fig.legend(handles, [CLASS_NAMES[k] for k in (0, 1)], loc="upper right",
               ncol=2, frameon=False, labelcolor=INK_2)
    fig.suptitle("Feature distributions by outcome (density, cleaned data)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, path)


def plot_correlation(df, path):
    cols = FEATURES + [TARGET]
    corr = df[cols].corr(method="spearman")  # pairwise-complete observations
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f0f0f0", ORANGE])
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right", color=INK_2)
    ax.set_yticks(range(len(cols)), cols, color=INK_2)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK_2, length=0)
    ax.set_title("Spearman correlation (pairwise-complete, cleaned data)",
                 loc="left", color=INK)
    _save(fig, path)


def plot_confusion_matrices(y, predictions, path):
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#174f99"])
    fig, axes = plt.subplots(1, len(predictions), figsize=(4.6 * len(predictions), 4.4))
    axes = np.atleast_1d(axes)
    for ax, (model, (pred, _)) in zip(axes, predictions.items()):
        cm = confusion_matrix(y, pred, labels=[0, 1])
        rowpct = cm / cm.sum(1, keepdims=True)
        ax.imshow(rowpct, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{rowpct[i, j]:.0%} of row", ha="center",
                        va="center", fontsize=11,
                        color="white" if rowpct[i, j] > 0.5 else INK)
        ax.set_xticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]], color=INK_2)
        ax.set_yticks([0, 1], [CLASS_NAMES[0], CLASS_NAMES[1]], color=INK_2,
                      rotation=90, va="center")
        ax.set_xlabel("predicted", color=INK_2)
        ax.set_ylabel("actual", color=INK_2)
        ax.set_title(MODEL_LABELS.get(model, model), loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Confusion matrices on the held-out test set (threshold 0.5)",
                 x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, path)


def plot_pr_curves(y, predictions, path):
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    prevalence = y.mean()
    ax.axhline(prevalence, color=INK_2, lw=1, ls=(0, (4, 3)))
    ax.text(0.99, prevalence - 0.04, f"no-skill = prevalence {prevalence:.2f}",
            color=INK_2, fontsize=9, ha="right")
    for model, (pred, proba) in predictions.items():
        prec, rec, _ = precision_recall_curve(y, proba)
        ap = average_precision_score(y, proba)
        colour = MODEL_COLOURS[model]
        ax.plot(rec, prec, color=colour, lw=2,
                label=f"{MODEL_LABELS.get(model, model)}  (AP = {ap:.3f})")
        r5 = recall_score(y, pred)
        p5 = precision_score(y, pred, zero_division=0)
        ax.plot([r5], [p5], marker="o", ms=8, color=colour,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall", color=INK_2)
    ax.set_ylabel("precision", color=INK_2)
    ax.set_title("Precision-recall (dots = operating point at threshold 0.5)",
                 loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper right")
    _style(ax, grid_axis="both")
    _save(fig, path)


def plot_boosting_rounds(history, path):
    metrics = list(history["metric"].unique())
    titles = {"logloss": "log loss", "error": "error rate (1 - accuracy)"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.2 * len(metrics), 4.3))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        for split, colour in [("train", BLUE), ("validation", ORANGE)]:
            g = history[(history.metric == metric) & (history.split == split)]
            ax.plot(g["round"], g["value"], color=colour, lw=2, label=split)
            if split == "validation" and metric == "logloss":
                best = g.loc[g["value"].idxmin()]
                ax.plot([best["round"]], [best["value"]], marker="o", ms=8,
                        color=colour, markeredgecolor="white", markeredgewidth=1.5)
                ax.annotate(f"validation minimum: round {int(best['round'])}",
                            (best["round"], best["value"]), xytext=(-10, -22),
                            textcoords="offset points", ha="right",
                            color=INK_2, fontsize=9)
        ax.set_xlabel("boosting round", color=INK_2)
        ax.set_ylabel(titles.get(metric, metric), color=INK_2)
        ax.set_title(titles.get(metric, metric), loc="left", color=INK)
        ax.legend(frameon=False, labelcolor=INK_2)
        _style(ax)
    fig.suptitle("XGBoost per boosting round (tuned parameters; validation = 20% of "
                 "the training data, test set untouched)", x=0.01, ha="left",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, path)


# -------------------------------------------------------------- table utils
def wide_results_table(ci):
    """Metrics as rows, 'estimate [lo, hi]' per model as columns (markdown-ready)."""
    cells = ci.assign(text=lambda d: d.apply(
        lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]", axis=1))
    wide = cells.pivot(index="metric", columns="model", values="text")
    return wide.loc[list(METRICS)]
