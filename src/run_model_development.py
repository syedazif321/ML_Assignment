"""
Stage 5: train and compare seven traditional ML algorithms with grouped,
stratified 5-fold cross-validation on train + validation (250 slides).

The test set is NOT loaded. Run from the project root:

    .venv/bin/python src/run_model_development.py

Outputs:
    reports/model_comparison.csv                      one row per algorithm
    reports/model_development/cv_fold_results.csv     every metric, every fold, train + validation
    reports/model_development/cv_summary.csv          mean and std per model / set
    reports/model_development/confusion_matrices.csv  out-of-fold confusion counts
    reports/model_development/oof_predictions.csv     out-of-fold prediction per slide
    reports/model_development/cv_folds.csv            slide_id -> fold
    reports/model_development/figures/*.png
    reports/model_development/model_development_report.txt
"""

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from reporting import RunLog  # noqa: E402
from config import (CV_N_SPLITS, GROUP_COLUMN, MODEL_COMPARISON_PATH, MODEL_DEV_DIR,  # noqa: E402
                    RANDOM_SEED)
from data_loading import load_development_data, load_split_assignments  # noqa: E402
from model_development import (BASELINE_NAME, METRICS, confusion_counts,  # noqa: E402
                               cross_validate_model, get_baseline, get_models,
                               make_cv_folds, uses_class_weight)
from plot_style import INK, INK_SECONDARY, SINGLE_SERIES, apply_style  # noqa: E402

FIG_DIR = MODEL_DEV_DIR / "figures"
OVERFIT_GAP = 0.10   # train - validation balanced accuracy above this = clear overfitting
_RUN = RunLog()
out, section, check = _RUN.out, _RUN.section, _RUN.check


# ----------------------------------------------------------------- figures
def plot_confusion_matrices(cms: dict) -> None:
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#1757ac"])
    names = list(cms)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4))
    for ax, name in zip(axes.ravel(), names):
        m = cms[name]
        ax.imshow(m, cmap=cmap, vmin=0, vmax=m.sum(axis=1).max())
        for i in range(2):
            for j in range(2):
                row_pct = m[i, j] / m[i].sum() * 100
                ax.text(j, i, f"{m[i, j]}\n({row_pct:.0f}%)", ha="center", va="center",
                        fontsize=11, color="white" if m[i, j] > m.sum(axis=1).max() * 0.55 else INK)
        ax.set_xticks([0, 1], ["ADENO", "SQUAMOUS"])
        ax.set_yticks([0, 1], ["ADENO", "SQUAMOUS"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(name, fontsize=10.5)
        ax.spines[:].set_visible(False)
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.suptitle("Out-of-fold confusion matrices (250 slides, each predicted once; "
                 "% = share of the actual class)", x=0.01, ha="left", fontsize=12,
                 fontweight="bold", color=INK, y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_train_vs_validation(comparison: pd.DataFrame) -> None:
    """Dumbbell: hollow grey = training mean, solid blue = validation mean."""
    order = comparison.sort_values("val_balanced_accuracy_mean").index
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    for i, name in enumerate(order):
        tr = comparison.loc[name, "train_balanced_accuracy_mean"]
        va = comparison.loc[name, "val_balanced_accuracy_mean"]
        ax.plot([va, tr], [i, i], color="#c2c2c2", lw=2, zorder=1)
        ax.scatter(tr, i, s=70, facecolor="white", edgecolor="#666666", lw=2, zorder=2,
                   label="training folds" if i == 0 else None)
        ax.scatter(va, i, s=70, color=SINGLE_SERIES, edgecolor="white", lw=2, zorder=3,
                   label="validation folds" if i == 0 else None)
        ax.text(max(tr, va) + 0.012, i, f"gap {tr - va:+.2f}", va="center", fontsize=9,
                color=INK_SECONDARY)
    ax.axvline(0.5, color="#999999", lw=1, ls="--")
    ax.text(0.505, -0.9, "0.50 = chance", fontsize=8.5, color=INK_SECONDARY)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0.4, 1.1)
    ax.set_ylim(-1.2, len(order) - 0.4)
    ax.set_xlabel("balanced accuracy (mean of 5 folds)")
    ax.set_title("Training vs validation balanced accuracy: a big gap means overfitting")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_train_vs_validation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fold_spread(folds_df: pd.DataFrame, comparison: pd.DataFrame) -> None:
    """Each dot = one validation fold; bar = mean. Shows how much scores move by fold."""
    order = comparison.sort_values("val_balanced_accuracy_mean").index
    val = folds_df[folds_df["set"] == "validation"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, metric, label in zip(axes, ["balanced_accuracy", "squamous_recall"],
                                 ["balanced accuracy", "SQUAMOUS recall"]):
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        for i, name in enumerate(order):
            v = val.loc[val["model"] == name, metric].values
            ax.scatter(v, np.full(len(v), i), s=36, color=SINGLE_SERIES, alpha=0.55,
                       edgecolor="white", lw=1, zorder=2)
            ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2.2, zorder=3)
            ax.text(1.03, i, f"{v.mean():.2f} ± {v.std(ddof=1):.2f}", va="center",
                    fontsize=9, color=INK_SECONDARY)
        ax.set_xlim(-0.02, 1.2)
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel(f"{label} per validation fold")
        ax.set_title(label.capitalize())
    axes[0].set_yticks(range(len(order)), order)
    fig.suptitle("Fold-to-fold spread (dot = one fold, bar = mean, text = mean ± std)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_fold_spread.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    section("1. DEVELOPMENT DATA (train + validation; test set locked)")
    X, y, groups = load_development_data()
    assignments = load_split_assignments()
    test_ids = set(assignments.index[assignments == "test"])
    out(f"X {X.shape}   ADENO {int((y == 0).sum())}   SQUAMOUS {int((y == 1).sum())}   "
        f"cases {groups.nunique()}")
    check(len(X) == 250, "250 development slides (200 train + 50 validation)")
    check(not (set(X.index) & test_ids), "none of the 61 test slides is in the development data")
    check(X.index.is_unique, "no slide duplicated")

    section("2. CROSS-VALIDATION FOLDS (computed once, shared by every algorithm)")
    folds = make_cv_folds(y, groups, CV_N_SPLITS, RANDOM_SEED)
    fold_table = []
    fold_of = pd.Series(0, index=X.index, name="fold")
    for k, (tr, va) in enumerate(folds, start=1):
        fold_of.iloc[va] = k
        fold_table.append({"fold": k, "train slides": len(tr), "validation slides": len(va),
                           "val SQUAMOUS": int(y.iloc[va].sum()),
                           "val % SQUAMOUS": round(y.iloc[va].mean() * 100, 1)})
        check(not set(groups.iloc[tr]) & set(groups.iloc[va]),
              f"fold {k}: no case_id in both its training and validation part")
    out(pd.DataFrame(fold_table).set_index("fold"))
    check((fold_of > 0).all(), "every slide is in exactly one validation fold")

    section("3. TRAINING  (pipeline = Stage 3 preprocessing + model, re-fitted inside every fold)")
    models = get_models(RANDOM_SEED)
    all_models = {**models, BASELINE_NAME: get_baseline()}
    out(pd.DataFrame({"class_weight='balanced'": {n: uses_class_weight(m)
                                                  for n, m in all_models.items()}}))
    fold_rows, oof = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # any convergence or other warning stops the run
        for name, model in all_models.items():
            rows, preds = cross_validate_model(name, model, X, y, folds)
            fold_rows += rows
            oof.append(preds)
            out(f"  trained 5 folds: {name}")
    folds_df = pd.DataFrame(fold_rows)
    oof_df = pd.concat(oof)

    section("4. RESULTS PER FOLD (validation folds)")
    val = folds_df[folds_df["set"] == "validation"]
    out(val.pivot(index="model", columns="fold", values="balanced_accuracy").round(3)
        .rename(columns=lambda c: f"BA fold {c}"))
    out("")
    out(val.pivot(index="model", columns="fold", values="squamous_recall").round(3)
        .rename(columns=lambda c: f"SQ recall fold {c}"))

    section("5. MEAN ± STD ACROSS THE 5 FOLDS")
    summary = folds_df.groupby(["model", "set"])[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    tidy = pd.DataFrame({m: summary[f"{m}_mean"].round(3).astype(str) + " ± "
                         + summary[f"{m}_std"].round(3).astype(str) for m in METRICS})
    out(tidy.xs("validation", level="set").sort_values("balanced_accuracy", ascending=False))

    section("6. COMPARISON TABLE (sorted by validation balanced accuracy)")
    rows = {}
    for name, model in all_models.items():
        v = summary.loc[(name, "validation")]
        t = summary.loc[(name, "train")]
        row = {"class_weight_balanced": uses_class_weight(model)}
        for m in METRICS:
            row[f"val_{m}_mean"] = v[f"{m}_mean"]
            row[f"val_{m}_std"] = v[f"{m}_std"]
        row["train_balanced_accuracy_mean"] = t["balanced_accuracy_mean"]
        row["train_roc_auc_mean"] = t["roc_auc_mean"]
        row["overfit_gap_balanced_accuracy"] = t["balanced_accuracy_mean"] - v["balanced_accuracy_mean"]
        rows[name] = row
    comparison = (pd.DataFrame(rows).T.infer_objects()
                  .sort_values("val_balanced_accuracy_mean", ascending=False))
    comparison.index.name = "model"
    short = comparison[["val_balanced_accuracy_mean", "val_balanced_accuracy_std",
                        "val_squamous_recall_mean", "val_adeno_recall_mean",
                        "val_precision_mean", "val_f1_mean", "val_roc_auc_mean",
                        "val_accuracy_mean", "train_balanced_accuracy_mean",
                        "overfit_gap_balanced_accuracy"]].round(3)
    short.columns = ["BA", "BA std", "SQ recall", "AD recall", "precision", "F1", "ROC-AUC",
                     "accuracy", "train BA", "gap"]
    out(short)
    best = comparison.drop(BASELINE_NAME).iloc[0]
    out(f"\nStd of the top model's validation BA: {best['val_balanced_accuracy_std']:.3f}. "
        "Differences smaller than about one std are within fold-to-fold noise.")
    overfit = comparison.index[comparison["overfit_gap_balanced_accuracy"] > OVERFIT_GAP]
    out(f"Train-validation BA gap > {OVERFIT_GAP}: {list(overfit)}")

    section("7. OUT-OF-FOLD CONFUSION MATRICES (rows = actual, columns = predicted)")
    cms, cm_rows = {}, []
    for name in comparison.index:
        p = oof_df[oof_df["model"] == name]
        counts = confusion_counts(p["y_true"], p["y_pred"])
        cm_rows.append({"model": name, **counts})
        cms[name] = np.array([[counts["ADENO->ADENO"], counts["ADENO->SQUAMOUS"]],
                              [counts["SQUAMOUS->ADENO"], counts["SQUAMOUS->SQUAMOUS"]]])
        check(cms[name].sum() == 250, f"{name}: 250 out-of-fold predictions")
    cm_df = pd.DataFrame(cm_rows).set_index("model")
    out(cm_df)

    section("8. SAVING")
    MODEL_DEV_DIR.mkdir(parents=True, exist_ok=True)
    comparison.round(4).to_csv(MODEL_COMPARISON_PATH)
    folds_df.round(4).to_csv(MODEL_DEV_DIR / "cv_fold_results.csv", index=False)
    summary.round(4).to_csv(MODEL_DEV_DIR / "cv_summary.csv")
    cm_df.to_csv(MODEL_DEV_DIR / "confusion_matrices.csv")
    oof_df.round(4).to_csv(MODEL_DEV_DIR / "oof_predictions.csv")
    pd.DataFrame({GROUP_COLUMN: groups, "fold": fold_of}).to_csv(MODEL_DEV_DIR / "cv_folds.csv")
    plot_confusion_matrices(cms)
    plot_train_vs_validation(comparison)
    plot_fold_spread(folds_df, comparison)
    out("Saved reports/model_comparison.csv and reports/model_development/ (CSVs + 3 figures)")
    _RUN.save(MODEL_DEV_DIR / "model_development_report.txt")


if __name__ == "__main__":
    main()
