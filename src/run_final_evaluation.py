"""
Stage 7: final training and the ONE evaluation on the locked test set.

Order (enforced):
  1. train the pre-selected models on the 250 development slides
  2. save them to models/ and record file hashes
  3. only then open the test set, reload the models FROM DISK, predict, score
No hyperparameter is changed after step 3.

    .venv/bin/python src/run_final_evaluation.py
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve,  # noqa: E402
                             roc_curve)

from reporting import RunLog  # noqa: E402
from config import (BOOTSTRAP_ROUNDS, CSV_ENCODING, FINAL_EVAL_DIR, MODELS_DIR,  # noqa: E402
                    PRIMARY_MODEL, PROCESSED_DIR, RANDOM_SEED, RAW_DATA_PATH,
                    SECONDARY_MODEL, TUNING_DIR)
from data_loading import load_development_data, load_split  # noqa: E402
from final_evaluation import (bootstrap_ci, confusion, error_rate_by, file_sha256,  # noqa: E402
                              model_metadata, model_slug, predict_frame, report_text,
                              test_metrics, train_final_model)
from model_development import METRICS  # noqa: E402
from plot_style import INK, INK_SECONDARY, apply_style  # noqa: E402

FIG_DIR = FINAL_EVAL_DIR / "figures"
MODELS = {PRIMARY_MODEL: "primary", SECONDARY_MODEL: "secondary"}
LINE = {PRIMARY_MODEL: dict(color="#257de0", ls="-"), SECONDARY_MODEL: dict(color="#4d4d4d", ls="--")}
# The settings agreed before the test set was opened (from the Stage 7 instructions).
EXPECTED = {
    PRIMARY_MODEL: {"model__C": 0.03, "model__penalty": "l2"},
    SECONDARY_MODEL: {"model__n_estimators": 300, "model__max_depth": 3, "model__max_features": 0.5,
                      "model__min_samples_split": 10, "model__min_samples_leaf": 1},
}
_RUN = RunLog()
out, section, check = _RUN.out, _RUN.section, _RUN.check


# ----------------------------------------------------------------- figures
def plot_confusion(preds: dict) -> None:
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#1757ac"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, (name, p) in zip(axes, preds.items()):
        m = confusion(p)
        ax.imshow(m, cmap=cmap, vmin=0, vmax=m.sum(axis=1).max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]}\n({m[i, j] / m[i].sum() * 100:.0f}%)", ha="center",
                        va="center", fontsize=12,
                        color="white" if m[i, j] > m.sum(axis=1).max() * 0.55 else INK)
        ax.set_xticks([0, 1], ["ADENO", "SQUAMOUS"])
        ax.set_yticks([0, 1], ["ADENO", "SQUAMOUS"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{name} ({MODELS[name]})", fontsize=11)
        ax.spines[:].set_visible(False)
    fig.suptitle("Test set confusion matrices (61 slides; % = share of the actual class)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_pr(preds: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(p["y_true"], p["p_squamous"])
        auc = test_metrics(p)["roc_auc"]
        ax1.plot(fpr, tpr, lw=2, label=f"{name}  AUC {auc:.3f}", **LINE[name])
        prec, rec, _ = precision_recall_curve(p["y_true"], p["p_squamous"])
        ap = average_precision_score(p["y_true"], p["p_squamous"])
        ax2.plot(rec, prec, lw=2, label=f"{name}  AP {ap:.3f}", drawstyle="steps-post", **LINE[name])
    ax1.plot([0, 1], [0, 1], color="#c2c2c2", lw=1.2, ls=":", label="chance (AUC 0.5)")
    ax1.set_xlabel("false positive rate (adeno wrongly called squamous)")
    ax1.set_ylabel("true positive rate (squamous recall)")
    ax1.set_title("ROC curve")
    prevalence = next(iter(preds.values()))["y_true"].mean()
    ax2.axhline(prevalence, color="#c2c2c2", lw=1.2, ls=":",
                label=f"chance (precision = {prevalence:.2f})")
    ax2.set_xlabel("recall (share of squamous caught)")
    ax2.set_ylabel("precision (share of 'squamous' calls that are right)")
    ax2.set_title("Precision-recall curve")
    for ax in (ax1, ax2):
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right" if ax is ax1 else "lower left", fontsize=9)
    fig.suptitle("Test set (61 slides, 21 squamous); SQUAMOUS = positive class",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_roc_and_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_probabilities(preds: dict) -> None:
    """Each dot = one test slide; x = P(SQUAMOUS); hollow = misclassified."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    colors = {"ADENO": "#257de0", "SQUAMOUS": "#f47230"}
    rng = np.random.default_rng(RANDOM_SEED)
    for ax, (name, p) in zip(axes, preds.items()):
        for row, label in enumerate(["ADENO", "SQUAMOUS"]):
            sub = p[p["true_label"] == label]
            jitter = rng.uniform(-0.18, 0.18, len(sub))
            wrong = (sub["y_true"] != sub["y_pred"]).to_numpy()
            ax.scatter(sub["p_squamous"][~wrong], row + jitter[~wrong], s=34, color=colors[label],
                       edgecolor="white", lw=0.8, label=f"actual {label}, correct")
            ax.scatter(sub["p_squamous"][wrong], row + jitter[wrong], s=46, facecolor="white",
                       edgecolor=colors[label], lw=2, label=f"actual {label}, wrong")
        ax.axvline(0.5, color=INK_SECONDARY, lw=1, ls="--")
        ax.text(0.51, 1.42, "threshold 0.5", fontsize=8.5, color=INK_SECONDARY)
        ax.set_yticks([0, 1], ["actual ADENO", "actual SQUAMOUS"])
        ax.set_ylim(-0.5, 1.55)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("predicted probability of SQUAMOUS")
        ax.set_title(name, fontsize=11)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8.5)
    fig.suptitle("Where each test slide landed (hollow = misclassified)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK, y=1.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_predicted_probabilities.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main() -> None:
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 70)
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ 1-2. train + save
    section("1. FINAL TRAINING on the 250 development slides (test set still locked)")
    X_dev, y_dev, g_dev = load_development_data()
    check(len(X_dev) == 250, "250 development slides")
    hashes = {}
    for name, role in MODELS.items():
        pipeline = train_final_model(name, X_dev, y_dev)
        params = pipeline.get_params()
        check(all(params[k] == v for k, v in EXPECTED[name].items()),
              f"{name}: hyperparameters are exactly the pre-agreed ones {EXPECTED[name]}")
        path = MODELS_DIR / f"final_{model_slug(name)}.joblib"
        joblib.dump(pipeline, path)
        meta = model_metadata(name, role, pipeline, X_dev, y_dev)
        meta["model_file"] = path.name
        meta["model_file_sha256"] = hashes[name] = file_sha256(path)
        (MODELS_DIR / f"final_{model_slug(name)}_metadata.json").write_text(json.dumps(meta, indent=2))
        out(f"  saved models/{path.name}  ({len(meta['encoded_features'])} encoded features, "
            f"sha256 {hashes[name][:12]}...)")

    # ------------------------------------------------------------ 3. the one test evaluation
    section("2. OPENING THE TEST SET (once)")
    X_test, y_test, g_test = load_split("test", final_evaluation=True)
    check(len(X_test) == 61, "61 test slides")
    check(not set(g_test) & set(g_dev), "no test case_id was used in training")
    preds, metrics, cis = {}, {}, {}
    for name in MODELS:
        path = MODELS_DIR / f"final_{model_slug(name)}.joblib"
        check(file_sha256(path) == hashes[name], f"{name}: model file unchanged since training")
        model = joblib.load(path)                       # evaluate exactly what was saved
        preds[name] = predict_frame(model, X_test, y_test)
        metrics[name] = test_metrics(preds[name])
        cis[name] = bootstrap_ci(preds[name], METRICS, BOOTSTRAP_ROUNDS, RANDOM_SEED)
    out(f"Test set: {len(y_test)} slides, ADENO {int((y_test == 0).sum())}, "
        f"SQUAMOUS {int(y_test.sum())}")

    section("3. TEST METRICS with 95% bootstrap intervals (2,000 resamples of the 61 slides)")
    rows = []
    for name in MODELS:
        for m in METRICS:
            rows.append({"model": name, "metric": m, "test": metrics[name][m],
                         "ci_low": cis[name].loc[m, "ci_low"], "ci_high": cis[name].loc[m, "ci_high"]})
    metric_table = pd.DataFrame(rows)
    show = metric_table.copy()
    show["value [95% CI]"] = (show["test"].round(3).astype(str) + "  [" + show["ci_low"].round(3).astype(str)
                              + ", " + show["ci_high"].round(3).astype(str) + "]")
    out(show.pivot(index="metric", columns="model", values="value [95% CI]").loc[METRICS])

    section("4. CONFUSION MATRICES AND CLASSIFICATION REPORTS")
    reports = {}
    for name, p in preds.items():
        m = confusion(p)
        out(f"\n{name} ({MODELS[name]}): rows = actual, columns = predicted")
        out(pd.DataFrame(m, index=["actual ADENO", "actual SQUAMOUS"],
                         columns=["pred ADENO", "pred SQUAMOUS"]))
        reports[name] = report_text(p)
        out("\n" + reports[name])

    section("5. CROSS-VALIDATION ESTIMATES vs TEST RESULT (balanced accuracy etc.)")
    cv = pd.read_csv(TUNING_DIR / "default_vs_tuned.csv").set_index(["model", "version"])
    comp_rows = []
    for name in MODELS:
        for version, label in [("tuned CV (optimistic)", "CV, tuned (optimistic)"),
                               ("tuned nested CV (honest)", "CV, nested (honest)")]:
            r = cv.loc[(name, version)]
            comp_rows.append({"model": name, "estimate": label,
                              **{m: f"{r[f'{m}_mean']:.3f} ± {r[f'{m}_std']:.3f}"
                                 for m in ["balanced_accuracy", "squamous_recall", "adeno_recall",
                                           "precision", "f1", "roc_auc"]}})
        t = metrics[name]
        comp_rows.append({"model": name, "estimate": "TEST (61 slides)",
                          **{m: f"{t[m]:.3f}" for m in ["balanced_accuracy", "squamous_recall",
                                                        "adeno_recall", "precision", "f1", "roc_auc"]}})
    comparison = pd.DataFrame(comp_rows).set_index(["model", "estimate"])
    out(comparison)

    # ------------------------------------------------------------ 4. error analysis
    section("6. ERROR ANALYSIS")
    flags = pd.read_csv(PROCESSED_DIR / "quality_flags.csv", index_col="slide_id")
    flag_cols = [c for c in flags.columns if c.startswith("flag_")]
    raw = pd.read_csv(RAW_DATA_PATH, encoding=CSV_ENCODING).set_index("slide_id")
    marker_cols = ["ttf1_status", "napsin_a_status", "p40_status"]
    base = X_test.copy()
    base["markers_tested"] = (base[marker_cols] != "not_tested").sum(axis=1)
    base["marker_info"] = base["markers_tested"].map(
        lambda n: "none tested" if n == 0 else ("all 3 tested" if n == 3 else "1-2 tested"))
    base["flagged"] = flags.loc[base.index, "n_flags"] > 0
    base["flags"] = flags.loc[base.index, flag_cols].apply(
        lambda r: ", ".join(c.removeprefix("flag_") for c in flag_cols if r[c]), axis=1)
    base["diagnosis_text (audit only, not a feature)"] = (
        raw.loc[base.index, "Diagnosis"].astype(str).str.replace(r"\s+", " ", regex=True).str[:110])

    analysis = {}
    for name, p in preds.items():
        a = base.join(p)
        a["is_error"] = a["y_true"] != a["y_pred"]
        analysis[name] = a
        out(f"\n--- {name} ({MODELS[name]}): {int(a['is_error'].sum())} errors of {len(a)} ---")
        errs = a[a["is_error"]].sort_values(["outcome", "p_squamous"])
        out(errs[["outcome", "p_squamous", "age", "sex", "site_group"] + marker_cols + ["flags"]]
            .round(3))
        for col in ["marker_info", "p40_status", "ttf1_status", "site_group", "sex", "flagged"]:
            out(f"\nErrors by {col}:")
            out(error_rate_by(a, col))

    primary = analysis[PRIMARY_MODEL]
    out(f"\nDiagnosis text of the {PRIMARY_MODEL} errors (for audit; never used by the model):")
    out(primary[primary["is_error"]][["outcome", "diagnosis_text (audit only, not a feature)"]])
    err_sets = {n: set(a.index[a["is_error"]]) for n, a in analysis.items()}
    both = err_sets[PRIMARY_MODEL] & err_sets[SECONDARY_MODEL]
    out(f"\nErrors shared by both models: {len(both)}; only {PRIMARY_MODEL}: "
        f"{len(err_sets[PRIMARY_MODEL] - both)}; only {SECONDARY_MODEL}: "
        f"{len(err_sets[SECONDARY_MODEL] - both)}")
    out("Flagged slides in the test set: "
        + str(base.loc[base['flagged'], 'flags'].to_dict()))

    # ------------------------------------------------------------ 5. save
    section("7. SAVING")
    all_preds = pd.concat([a.assign(model=n, role=MODELS[n]) for n, a in analysis.items()])
    keep = ["model", "role", "true_label", "predicted_label", "p_squamous", "outcome", "is_error",
            "age", "sex", "site_group", "site_laterality", "site_lobe"] + marker_cols + [
            "markers_tested", "flags"]
    all_preds[keep].round(4).to_csv(FINAL_EVAL_DIR / "test_predictions.csv")
    metric_table.round(4).to_csv(FINAL_EVAL_DIR / "test_metrics.csv", index=False)
    comparison.to_csv(FINAL_EVAL_DIR / "cv_vs_test.csv")
    pd.concat({n: pd.DataFrame(confusion(p), index=["actual_ADENO", "actual_SQUAMOUS"],
                               columns=["pred_ADENO", "pred_SQUAMOUS"]) for n, p in preds.items()}
              ).to_csv(FINAL_EVAL_DIR / "confusion_matrices.csv")
    (FINAL_EVAL_DIR / "classification_reports.txt").write_text(
        "\n\n".join(f"{n} ({MODELS[n]})\n{r}" for n, r in reports.items()))
    errors = all_preds[all_preds["is_error"]]
    errors[keep + ["diagnosis_text (audit only, not a feature)"]].round(4).to_csv(
        FINAL_EVAL_DIR / "error_analysis.csv")
    plot_confusion(preds)
    plot_roc_pr(preds)
    plot_probabilities(preds)
    out("Saved models/ and reports/final_evaluation/")
    _RUN.save(FINAL_EVAL_DIR / "final_evaluation_report.txt")


if __name__ == "__main__":
    main()
