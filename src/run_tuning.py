"""
Hyperparameter tuning of Logistic Regression, SVM, Random Forest and
Gradient Boosting, on the 250 train + validation slides only.

    .venv/bin/python src/run_tuning.py

Outputs (reports/tuning/):
    best_hyperparameters.json      chosen settings per model (+ seed): rebuild with
                                   tuning.load_tuned_pipeline()
    default_vs_tuned.csv           default CV, tuned CV and nested CV, mean +/- std
    tuning_fold_results.csv        per-fold scores (train + validation) of default and tuned
    nested_cv_results.csv          per-outer-fold honest scores and the settings each fold chose
    cv_results_<model>.csv         every combination tried
    figures/*.png, tuning_report.txt
"""

import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.base import clone  # noqa: E402

from reporting import RunLog  # noqa: E402
from config import (CV_N_SPLITS, INNER_CV_N_SPLITS, RANDOM_SEED, TUNED_CONFIG_PATH,  # noqa: E402
                    TUNING_DIR)
from data_loading import load_development_data, load_split_labels  # noqa: E402
from model_development import cross_validate_model, get_models, make_cv_folds  # noqa: E402
from plot_style import INK, INK_SECONDARY, SINGLE_SERIES, apply_style  # noqa: E402
from tuning import (TUNED_MODELS, get_tuning_candidates, grid_size,  # noqa: E402
                    load_tuned_pipeline, nested_cv, params_of, run_grid_search,
                    save_configs, select_config, short_params)

FIG_DIR = TUNING_DIR / "figures"
REPORT_METRICS = ["balanced_accuracy", "squamous_recall", "adeno_recall", "precision", "f1",
                  "roc_auc", "accuracy"]
_RUN = RunLog()
out, section, check = _RUN.out, _RUN.section, _RUN.check


def strip_prefix(params: dict) -> dict:
    """Pipeline params ('model__C') -> estimator params ('C')."""
    return {k.removeprefix("model__"): v for k, v in params.items()}


def mean_std(df: pd.DataFrame, metrics) -> dict:
    return {**{f"{m}_mean": df[m].mean() for m in metrics},
            **{f"{m}_std": df[m].std(ddof=1) for m in metrics}}


# ----------------------------------------------------------------- figures
def plot_default_vs_tuned(table: pd.DataFrame) -> None:
    """Three estimates per model on one balanced-accuracy axis."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    styles = {"default CV": dict(s=80, facecolor="white", edgecolor="#666666", lw=2, marker="o"),
              "tuned CV (optimistic)": dict(s=80, color=SINGLE_SERIES, edgecolor="white", lw=1.5,
                                            marker="o"),
              "tuned nested CV (honest)": dict(s=90, color=INK, edgecolor="white", lw=1.5,
                                               marker="D")}
    offsets = {"default CV": 0.2, "tuned CV (optimistic)": 0.0, "tuned nested CV (honest)": -0.2}
    names = TUNED_MODELS[::-1]
    for i, name in enumerate(names):
        for version, style in styles.items():
            mean = table.loc[(name, version), "balanced_accuracy_mean"]
            std = table.loc[(name, version), "balanced_accuracy_std"]
            y = i + offsets[version]
            ax.plot([mean - std, mean + std], [y, y], color="#c2c2c2", lw=1.5, zorder=1)
            ax.scatter(mean, y, zorder=3, label=version if i == 0 else None, **style)
            ax.text(0.955, y, f"{mean:.3f} ± {std:.3f}", va="center", fontsize=8.5,
                    color=INK_SECONDARY)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0.65, 1.04)
    ax.set_xlabel("validation balanced accuracy (mean, line = ± 1 std across 5 folds)")
    ax.set_title("Default vs tuned: tuned CV flatters itself, nested CV is the fair comparison")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_default_vs_tuned.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_overfitting(table: pd.DataFrame) -> None:
    """Train vs validation balanced accuracy, default and tuned, same folds."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    names = TUNED_MODELS[::-1]
    for ax, version in zip(axes, ["default CV", "tuned CV (optimistic)"]):
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        for i, name in enumerate(names):
            tr = table.loc[(name, version), "train_balanced_accuracy_mean"]
            va = table.loc[(name, version), "balanced_accuracy_mean"]
            ax.plot([va, tr], [i, i], color="#c2c2c2", lw=2, zorder=1)
            ax.scatter(tr, i, s=70, facecolor="white", edgecolor="#666666", lw=2, zorder=2,
                       label="training folds" if i == 0 else None)
            ax.scatter(va, i, s=70, color=SINGLE_SERIES, edgecolor="white", lw=2, zorder=3,
                       label="validation folds" if i == 0 else None)
            ax.text(max(tr, va) + 0.01, i, f"gap {tr - va:+.2f}", va="center", fontsize=9,
                    color=INK_SECONDARY)
        ax.set_xlim(0.7, 1.08)
        ax.set_xlabel("balanced accuracy (mean of 5 folds)")
        ax.set_title("Default settings" if version == "default CV" else "Tuned settings")
    axes[0].set_yticks(range(len(names)), names)
    axes[1].legend(loc="lower left", fontsize=9)
    fig.suptitle("Overfitting before and after tuning (gap = train − validation)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_overfitting_before_after.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_heatmaps(cv_results: dict, chosen: dict) -> None:
    """Validation balanced accuracy over the two-parameter grids (LR and SVM)."""
    cmap = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#1757ac"])
    specs = [("Logistic Regression", "param_model__penalty", "param_model__C"),
             ("SVM (RBF kernel)", "param_model__gamma", "param_model__C")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (name, row_p, col_p) in zip(axes, specs):
        r = cv_results[name].copy()
        r[row_p] = r[row_p].astype(str)
        pivot = r.pivot_table(index=row_p, columns=col_p, values="mean_test_balanced_accuracy")
        ax.imshow(pivot.values, cmap=cmap, vmin=0.5, vmax=0.9, aspect="auto")
        sel = chosen[name]
        for i, rv in enumerate(pivot.index):
            for j, cv in enumerate(pivot.columns):
                v = pivot.iloc[i, j]
                is_sel = (str(sel[row_p.removeprefix("param_")]) == rv
                          and sel[col_p.removeprefix("param_")] == cv)
                ax.text(j, i, f"{v:.3f}" + ("\n chosen" if is_sel else ""), ha="center",
                        va="center", fontsize=8.5, fontweight="bold" if is_sel else "normal",
                        color="white" if v > 0.75 else INK)
        ax.set_xticks(range(len(pivot.columns)), pivot.columns)
        ax.set_yticks(range(len(pivot.index)), pivot.index)
        ax.set_xlabel(col_p.removeprefix("param_model__"))
        ax.set_ylabel(row_p.removeprefix("param_model__"))
        ax.set_title(f"{name}: mean validation balanced accuracy")
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_lr_svm_grids.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- main
def main() -> None:
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 120)
    apply_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()

    section("1. DATA AND FOLDS (test set locked)")
    X, y, groups = load_development_data()
    split = load_split_labels()
    check(len(X) == 250, "250 development slides")
    check(not set(X.index) & set(split.index[split == "test"]), "no test slide loaded")
    folds = make_cv_folds(y, groups, CV_N_SPLITS, RANDOM_SEED)
    saved_folds = pd.read_csv(TUNING_DIR.parent / "model_development" / "cv_folds.csv",
                         index_col="slide_id")["fold"]
    fold_now = pd.Series(0, index=X.index)
    for k, (_, va) in enumerate(folds, start=1):
        fold_now.iloc[va] = k
    check(fold_now.equals(saved_folds.loc[X.index]), "folds identical to model development (slide by slide)")

    candidates = get_tuning_candidates(RANDOM_SEED)
    defaults = get_models(RANDOM_SEED)
    out("\nSearch sizes (combinations x 5 folds):")
    for name, (_, grid) in candidates.items():
        out(f"  {name:22s} {grid_size(grid):3d} combinations  -> {grid_size(grid) * 5} fits")

    rows, fold_rows, nested_rows, configs, cv_results = [], [], [], {}, {}
    for name in TUNED_MODELS:
        section(f"2. {name.upper()}")
        estimator, grid = candidates[name]
        out("Grid: " + json.dumps({k.split("__")[-1]: v for k, v in grid.items()}))

        # -- grid search on the shared folds
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = run_grid_search(estimator, grid, X, y, folds)
        cv_results[name] = results
        chosen, pool = select_config(results, CV_N_SPLITS)
        raw_best = results["mean_test_balanced_accuracy"].idxmax()
        params = params_of(results, chosen)
        configs[name] = params
        out(f"Best balanced accuracy among {len(results)} combinations: "
            f"{results.loc[raw_best, 'mean_test_balanced_accuracy']:.3f} "
            f"({short_params(params_of(results, raw_best))})")
        out(f"Within one standard error of it: {len(pool)} combinations")
        out(f"CHOSEN (highest F1 in that pool): {short_params(params)}")

        top = (results.sort_values("mean_test_balanced_accuracy", ascending=False).head(8)
               [["params", "mean_test_balanced_accuracy", "std_test_balanced_accuracy",
                 "mean_test_squamous_recall", "mean_test_f1", "mean_train_balanced_accuracy"]])
        top["params"] = top["params"].map(short_params)
        top.columns = ["params", "BA", "BA std", "SQ recall", "F1", "train BA"]
        out("\nTop 8 by balanced accuracy:")
        out(top.round(3).to_string(index=False))

        if name == "Gradient Boosting":
            out("\nClass weighting effect (best combination of each kind):")
            for cw in [None, "balanced"]:
                sub = results[results["param_model__class_weight"].astype(str) == str(cw)]
                b = sub["mean_test_balanced_accuracy"].idxmax()
                out(f"  class_weight={str(cw):8s}  BA {sub.loc[b, 'mean_test_balanced_accuracy']:.3f}"
                    f"  SQ recall {sub.loc[b, 'mean_test_squamous_recall']:.3f}"
                    f"  AD recall {sub.loc[b, 'mean_test_adeno_recall']:.3f}")

        # -- default and tuned, re-scored with the model-development loop (adds accuracy + OOF checks)
        tuned_est = clone(estimator).set_params(**strip_prefix(params))
        for version, model in [("default CV", defaults[name]), ("tuned CV (optimistic)", tuned_est)]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                fr, _ = cross_validate_model(name, model, X, y, folds)
            fr = pd.DataFrame(fr)
            fr["version"] = version
            fold_rows.append(fr)
            val, tr = fr[fr["set"] == "validation"], fr[fr["set"] == "train"]
            rows.append({"model": name, "version": version, **mean_std(val, REPORT_METRICS),
                         "train_balanced_accuracy_mean": tr["balanced_accuracy"].mean()})
        tuned_ba = fold_rows[-1].query("set == 'validation'")["balanced_accuracy"].mean()
        check(np.isclose(tuned_ba, results.loc[chosen, "mean_test_balanced_accuracy"]),
              "re-scored tuned BA matches the grid search")

        # -- nested CV: honest estimate of tuning + training
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nested = nested_cv(estimator, grid, X, y, groups, folds, INNER_CV_N_SPLITS, RANDOM_SEED)
        nested.insert(0, "model", name)
        nested_rows.append(nested)
        rows.append({"model": name, "version": "tuned nested CV (honest)",
                     **mean_std(nested, REPORT_METRICS),
                     "train_balanced_accuracy_mean": np.nan})
        out(f"\nNested CV ({time.time() - t0:.0f}s): settings chosen inside each outer fold")
        out(nested[["fold", "balanced_accuracy", "squamous_recall", "chosen_params"]]
            .round(3).to_string(index=False))

    section("3. DEFAULT vs TUNED (validation folds, mean ± std)")
    table = pd.DataFrame(rows).set_index(["model", "version"])
    table["overfit_gap"] = table["train_balanced_accuracy_mean"] - table["balanced_accuracy_mean"]
    show = pd.DataFrame({m: table[f"{m}_mean"].round(3).astype(str) + " ± "
                         + table[f"{m}_std"].round(3).astype(str)
                         for m in ["balanced_accuracy", "squamous_recall", "adeno_recall",
                                   "precision", "f1", "roc_auc"]})
    show["gap"] = table["overfit_gap"].round(3)
    out(show)

    section("4. SAVING")
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    save_configs(configs, TUNED_CONFIG_PATH, RANDOM_SEED)
    for name in TUNED_MODELS:   # check that the saved configs rebuild the chosen models
        rebuilt = load_tuned_pipeline(name, TUNED_CONFIG_PATH, RANDOM_SEED)
        check(all(rebuilt.get_params()[k] == v for k, v in configs[name].items()),
              f"{name}: saved configuration rebuilds the chosen pipeline")
    table.round(4).to_csv(TUNING_DIR / "default_vs_tuned.csv")
    pd.concat(fold_rows).round(4).to_csv(TUNING_DIR / "tuning_fold_results.csv", index=False)
    pd.concat(nested_rows).round(4).to_csv(TUNING_DIR / "nested_cv_results.csv", index=False)
    for name, res in cv_results.items():
        slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        keep = ["params"] + [c for c in res.columns
                             if c.startswith(("mean_test", "std_test", "mean_train", "split"))]
        res[keep].round(4).to_csv(TUNING_DIR / f"cv_results_{slug}.csv", index=False)
    plot_default_vs_tuned(table)
    plot_overfitting(table)
    plot_heatmaps(cv_results, configs)
    out(f"Saved reports/tuning/ (total time {time.time() - started:.0f}s)")
    _RUN.save(TUNING_DIR / "tuning_report.txt")


if __name__ == "__main__":
    main()
