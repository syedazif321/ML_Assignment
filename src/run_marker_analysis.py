"""
Follow-up to the final evaluation: why are the test errors concentrated in slides with no markers?

Uses ONLY the development data and the SAVED test predictions
(reports/final_evaluation/test_predictions.csv). It does not load the test
features, refit anything on test data or change any model.

    .venv/bin/python src/run_marker_analysis.py
"""

import pandas as pd

from config import FINAL_EVAL_DIR, PRIMARY_MODEL, RANDOM_SEED, TUNED_CONFIG_PATH
from data_loading import load_development_data
from model_development import compute_metrics, make_cv_folds, positive_scores
from reporting import RunLog
from tuning import load_tuned_pipeline

MARKERS = ["ttf1_status", "napsin_a_status", "p40_status"]


def main() -> None:
    log = RunLog()
    out = log.out

    X, y, groups = load_development_data()
    no_markers = (X[MARKERS] == "not_tested").all(axis=1)
    out(f"Development data: {no_markers.mean() * 100:.1f}% of slides have no marker tested")
    out("\nDevelopment squamous rate among NO-marker slides, by sex:")
    d = X.assign(squamous=y)[no_markers]
    out(d.groupby("sex")["squamous"].agg(slides="size", squamous_share="mean").round(3))

    w_sq, w_ad = len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum()))
    r = d.loc[d["sex"] == "male", "squamous"].mean()
    out(f"\nClass weights: SQUAMOUS {w_sq:.2f}, ADENO {w_ad:.2f}")
    out(f"No-marker males: squamous share {r:.3f}; after class weighting the model effectively "
        f"sees {r * w_sq / (r * w_sq + (1 - r) * w_ad):.3f} -> above 0.5, so it predicts SQUAMOUS")

    out(f"\nCross-validated {PRIMARY_MODEL} (tuned, same 5 folds) by marker availability:")
    folds = make_cv_folds(y, groups, 5, RANDOM_SEED)
    pred, prob = pd.Series(0, index=X.index), pd.Series(0.0, index=X.index)
    for tr, va in folds:
        model = load_tuned_pipeline(PRIMARY_MODEL, TUNED_CONFIG_PATH, RANDOM_SEED)
        model.fit(X.iloc[tr], y.iloc[tr])
        pred.iloc[va] = model.predict(X.iloc[va])
        prob.iloc[va] = positive_scores(model, X.iloc[va])
    rows = []
    for name, mask in [("no markers tested", no_markers), ("1+ markers tested", ~no_markers)]:
        m = compute_metrics(y[mask], pred[mask], prob[mask])
        rows.append({"group": name, "slides": int(mask.sum()),
                     **{k: round(m[k], 3) for k in ["balanced_accuracy", "squamous_recall",
                                                    "adeno_recall"]}})
    out(pd.DataFrame(rows).set_index("group"))

    out("\nTest set (from saved predictions), primary model:")
    p = pd.read_csv(FINAL_EVAL_DIR / "test_predictions.csv", index_col=0)
    p = p[p["model"] == PRIMARY_MODEL]
    p["marker_info"] = (p["markers_tested"] == 0).map({True: "no markers tested",
                                                       False: "1+ markers tested"})
    out(f"Share with no marker tested: {(p['markers_tested'] == 0).mean() * 100:.1f}%")
    out(pd.crosstab([p["marker_info"], p["sex"]], [p["true_label"], p["predicted_label"]]))
    rows = []
    for group, sub in p.groupby("marker_info"):
        y_t = (sub["true_label"] == "SQUAMOUS").astype(int)
        y_p = (sub["predicted_label"] == "SQUAMOUS").astype(int)
        m = compute_metrics(y_t, y_p, sub["p_squamous"])
        rows.append({"group": group, "slides": len(sub), "errors": int(sub["is_error"].sum()),
                     **{k: round(m[k], 3) for k in ["balanced_accuracy", "squamous_recall",
                                                    "adeno_recall"]}})
    out(pd.DataFrame(rows).set_index("group"))
    log.save(FINAL_EVAL_DIR / "marker_availability_analysis.txt")


if __name__ == "__main__":
    main()
