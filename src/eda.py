"""
Stage 2: Exploratory Data Analysis (read-only).

- The raw CSV is never modified, and no row or column is dropped.
- Helper columns (age, sex, ...) are created on an in-memory copy for plotting only.
- No model is trained and no preprocessing decision is made here.

Run from the project root:
    .venv/bin/python src/eda.py

Outputs:
    reports/figures/eda/*.png   one figure per analysis
    reports/eda/eda_report.txt  every table printed below
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import (CLASSES, EDA_REPORT_PATH, MARKER_COLUMNS, RANDOM_SEED,
                    TARGET)
from data_loading import load_raw
from plot_style import (CLASS_COLORS, DIVERGING, GRID, INK, INK_SECONDARY,
                        PRESENT_COLOR, SINGLE_SERIES, STATUS_COLORS, SURFACE,
                        apply_style, save)

# ----------------------------------------------------------------------------
# Report helper: print to the console AND keep a copy for the text report.
# ----------------------------------------------------------------------------
_REPORT: list[str] = []


def out(obj="") -> None:
    text = obj.to_string() if isinstance(obj, (pd.DataFrame, pd.Series)) else str(obj)
    print(text)
    _REPORT.append(text)


def section(title: str) -> None:
    out("\n" + "=" * 88 + f"\n{title}\n" + "=" * 88)


def pct(part, whole) -> pd.Series:
    return (part / whole * 100).round(1)


# Regexes for spotting marker NAMES in the IHC free text (mention only, not
# the result). Typos and spacing variants come from reading the raw text.
MARKER_MENTION = {
    "CK7": r"\bck\s*-?\s*7\b",
    "CK20": r"\bck\s*-?\s*20\b",
    "TTF1": r"\bttf\s*-?\s*1\b",
    "Napsin A": r"\bn(?:apsin|pasin)\b",
    "p40": r"\bp\s*40\b",
}


def add_temporary_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """In-memory helper columns for EDA. Not saved; not the final preprocessing."""
    df = raw.copy()
    parts = df["Age/Sex"].str.extract(r"^\s*(\d+)\s*/?\s*([MFmf])\s*$")
    df["age"] = pd.to_numeric(parts[0])
    df["sex"] = parts[1].str.upper()
    df["site_norm"] = df["SITE/LOCATION"].str.strip().str.lower()
    for m in MARKER_COLUMNS:
        df[f"{m}_status"] = df[m].map({1.0: "positive", 0.0: "negative"}).fillna("missing")
    return df


# ----------------------------------------------------------------------------
# 1. Target distribution
# ----------------------------------------------------------------------------
def target_distribution(df: pd.DataFrame) -> None:
    section("1. TARGET DISTRIBUTION")
    counts = df[TARGET].value_counts().reindex(CLASSES)
    table = pd.DataFrame({"count": counts, "percent": pct(counts, len(df))})
    out(table)
    out(f"\nMajority-class baseline accuracy (always predict ADENO): "
        f"{table.loc['ADENO', 'percent']}%")
    out(f"Imbalance ratio ADENO:SQUAMOUS = {counts['ADENO'] / counts['SQUAMOUS']:.2f} : 1")

    fig, ax = plt.subplots(figsize=(7, 2.4))
    y = np.arange(len(CLASSES))
    ax.barh(y, counts.values, height=0.55, color=[CLASS_COLORS[c] for c in CLASSES])
    for yi, c in zip(y, CLASSES):
        ax.text(counts[c] + 3, yi, f"{counts[c]}  ({table.loc[c, 'percent']}%)",
                va="center", color=INK)
    ax.set_yticks(y, CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.3)
    ax.set_xlabel("Number of slides")
    ax.set_title("Target: two thirds of slides are ADENO")
    out("Figure: " + save(fig, "01_target_distribution.png"))


# ----------------------------------------------------------------------------
# 2. Missing values
# ----------------------------------------------------------------------------
def missing_values(df: pd.DataFrame, raw_cols: list[str]) -> None:
    section("2. MISSING VALUES (raw columns)")
    missing = df[raw_cols].isna().sum()
    table = pd.DataFrame({"missing": missing, "percent": pct(missing, len(df))})
    out(table)

    # 2a. Bar chart of % missing per column
    t = table.sort_values("percent")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(t.index, t["percent"], height=0.6, color=SINGLE_SERIES)
    for i, (_, row) in enumerate(t.iterrows()):
        ax.text(row["percent"] + 1, i, f"{int(row['missing'])}  ({row['percent']}%)",
                va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values: marker columns are mostly empty")
    out("Figure: " + save(fig, "02_missing_values.png"))

    # 2b. Missingness by class: is data missing equally often in both classes?
    # (SITE/LOCATION has a single missing row, so it is left out of this view.)
    cols = [c for c in raw_cols if df[c].isna().sum() > 1]
    by_class = (df[cols].isna().groupby(df[TARGET]).mean().T * 100).round(1)[CLASSES]
    out("\n% missing within each class:")
    out(by_class)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(cols))
    w = 0.38
    for i, cls in enumerate(CLASSES):
        bars = ax.bar(x + (i - 0.5) * w, by_class[cls], width=w, label=cls,
                      color=CLASS_COLORS[cls], edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK_SECONDARY, padding=2)
    ax.set_xticks(x, cols)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% missing within class")
    ax.legend(loc="upper left")
    ax.set_title("Missingness differs by class (IHC, TTF1, Napsin A, p40)")
    out("Figure: " + save(fig, "03_missing_by_class.png"))

    # 2c. Missingness matrix: one row per slide, sorted by class.
    matrix_cols = ["SITE/LOCATION", "IHC", *MARKER_COLUMNS]
    order = df.assign(_n=df[MARKER_COLUMNS].notna().sum(axis=1)) \
              .sort_values([TARGET, "_n"], ascending=[True, False]).index
    present = df.loc[order, matrix_cols].notna().astype(int).values

    fig, (ax_cls, ax) = plt.subplots(1, 2, figsize=(6.5, 7.5),
                                     gridspec_kw={"width_ratios": [0.35, len(matrix_cols)]},
                                     sharey=True)
    cls_codes = (df.loc[order, TARGET] == "SQUAMOUS").astype(int).values[:, None]
    ax_cls.imshow(cls_codes, aspect="auto", interpolation="nearest",
                  cmap=plt.matplotlib.colors.ListedColormap(
                      [CLASS_COLORS["ADENO"], CLASS_COLORS["SQUAMOUS"]]))
    ax_cls.set_xticks([0], ["class"])
    ax_cls.set_yticks([])
    n_adeno = (df[TARGET] == "ADENO").sum()
    ax_cls.text(-0.9, n_adeno / 2, "ADENO", rotation=90, va="center", ha="right", color=INK)
    ax_cls.text(-0.9, n_adeno + (len(df) - n_adeno) / 2, "SQUAMOUS",
                rotation=90, va="center", ha="right", color=INK)
    ax.imshow(present, aspect="auto", interpolation="nearest",
              cmap=plt.matplotlib.colors.ListedColormap([GRID, PRESENT_COLOR]))
    ax.axhline(n_adeno - 0.5, color=SURFACE, linewidth=3)
    ax.set_xticks(range(len(matrix_cols)), matrix_cols, rotation=35, ha="right")
    for spine in (*ax.spines.values(), *ax_cls.spines.values()):
        spine.set_visible(False)
    ax.set_title("Missingness pattern (dark = recorded, light = missing)", fontsize=11)
    out("Figure: " + save(fig, "04_missingness_matrix.png"))

    combos = df[MARKER_COLUMNS].notna().apply(
        lambda r: "+".join(m for m in MARKER_COLUMNS if r[m]) or "(none)", axis=1)
    out("\nWhich markers were recorded together (top combinations):")
    out(pd.crosstab(combos, df[TARGET]).assign(total=lambda t: t.sum(axis=1))
        .sort_values("total", ascending=False).head(10))


# ----------------------------------------------------------------------------
# 3 + 4. Feature distributions, Age/Sex, SITE/LOCATION
# ----------------------------------------------------------------------------
def column_overview(df: pd.DataFrame, raw_cols: list[str]) -> None:
    section("3. FEATURE TYPES AND CARDINALITY (raw columns)")
    out(pd.DataFrame({
        "pandas_dtype": df[raw_cols].dtypes.astype(str),
        "n_unique": df[raw_cols].nunique(),
        "example": df[raw_cols].iloc[0].astype(str).str.replace("\n", " ").str[:40],
    }))
    out("\nNote: the five marker columns are float64 only because they contain NaN;"
        "\ntheir only values are 0 and 1, so they are binary categorical.")


def age_sex_analysis(df: pd.DataFrame) -> None:
    section("4a. AGE/SEX")
    bad = df.loc[~df["Age/Sex"].str.match(r"^\d+/[MF]$"), ["slide_id", "Age/Sex", "age", "sex"]]
    out("Values not in the strict form '<number>/<M|F>' (parsed leniently for EDA):")
    out(bad)
    out(f"\nRows where age or sex could not be parsed: {df[['age', 'sex']].isna().any(axis=1).sum()}")

    out("\nAge summary by class:")
    out(df.groupby(TARGET)["age"].describe().round(1))
    adeno_age = df.loc[df[TARGET] == "ADENO", "age"]
    sq_age = df.loc[df[TARGET] == "SQUAMOUS", "age"]
    u = stats.mannwhitneyu(adeno_age, sq_age)
    out(f"Mann-Whitney U test, age ADENO vs SQUAMOUS: p = {u.pvalue:.4f}")

    sex_tab = pd.crosstab(df["sex"], df[TARGET])[CLASSES]
    out("\nSex vs class (counts):")
    out(sex_tab)
    out("\nSex vs class (% of each sex):")
    out((sex_tab.div(sex_tab.sum(axis=1), axis=0) * 100).round(1))
    chi2 = stats.chi2_contingency(sex_tab)
    out(f"Chi-square test, sex vs class: p = {chi2.pvalue:.6f}")

    # Age histograms: small multiples, shared x axis, 5-year bins.
    bins = np.arange(25, 91, 5)
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.8), sharex=True, sharey=True)
    for ax, cls in zip(axes, CLASSES):
        ages = df.loc[df[TARGET] == cls, "age"]
        ax.hist(ages, bins=bins, color=CLASS_COLORS[cls], edgecolor=SURFACE, linewidth=2)
        ax.axvline(ages.median(), color=INK, linewidth=1.2)
        ax.text(ages.median() + 0.8, ax.get_ylim()[1] * 0.85,
                f"median {ages.median():.0f}", color=INK, fontsize=9)
        ax.set_ylabel("slides")
        ax.text(0.01, 0.92, f"{cls} (n={len(ages)})", transform=ax.transAxes,
                color=INK, fontweight="bold", va="top")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Age (years, 5-year bins)")
    axes[0].set_title("Age distribution by class: heavily overlapping")
    out("Figure: " + save(fig, "05_age_histogram_by_class.png"))

    # Box plot with every patient shown as a jittered dot (seeded).
    rng = np.random.default_rng(RANDOM_SEED)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    data = [df.loc[df[TARGET] == c, "age"].dropna() for c in CLASSES]
    ax.boxplot(data, vert=False, widths=0.5, showfliers=True,
               medianprops={"color": INK, "linewidth": 1.5},
               boxprops={"color": INK_SECONDARY}, whiskerprops={"color": INK_SECONDARY},
               capprops={"color": INK_SECONDARY},
               flierprops={"marker": "D", "markerfacecolor": INK, "markersize": 5})
    for i, (cls, vals) in enumerate(zip(CLASSES, data), start=1):
        ax.scatter(vals, i + rng.uniform(-0.18, 0.18, len(vals)), s=10, alpha=0.45,
                   color=CLASS_COLORS[cls], linewidths=0, zorder=0)
    ax.set_yticks([1, 2], CLASSES)
    ax.set_xlabel("Age (years)")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_title("Age by class (box = middle 50%, diamond = IQR outlier)")
    out("Figure: " + save(fig, "06_age_boxplot_by_class.png"))

    # Sex vs class
    fig, ax = plt.subplots(figsize=(6.5, 3))
    sexes = ["F", "M"]
    y = np.arange(len(sexes))
    left = np.zeros(len(sexes))
    for cls in CLASSES:
        vals = sex_tab.loc[sexes, cls].values
        ax.barh(y, vals, left=left, height=0.55, color=CLASS_COLORS[cls], label=cls,
                edgecolor=SURFACE, linewidth=2)
        for yi, v, start in zip(y, vals, left):
            ax.text(start + v / 2, yi, str(v), ha="center", va="center", color="white",
                    fontweight="bold")
        left += vals
    for yi, s in zip(y, sexes):
        sq_pct = sex_tab.loc[s, "SQUAMOUS"] / sex_tab.loc[s].sum() * 100
        ax.text(left[yi] + 3, yi, f"{sq_pct:.0f}% SQUAMOUS", va="center", color=INK)
    ax.set_yticks(y, ["Female", "Male"])
    ax.set_xlim(0, left.max() * 1.35)
    ax.set_xlabel("Number of slides")
    ax.legend(loc="lower right", ncol=2)
    ax.set_title("Sex by class: squamous is much rarer in women")
    out("Figure: " + save(fig, "07_sex_by_class.png"))


SITE_KEYWORDS = {
    "right": r"right", "left": r"left",
    "upper lobe": r"upper|\bul\b|apical|lingul", "middle lobe": r"middle",
    "lower lobe": r"lower",
    "bronchial / airway": r"bronch|carina|trache|\bmsb\b",
    "hilar / mediastinal": r"hilar|hilum|mediastin",
    "pleura": r"pleura|pleaural|effusion",
    "lymph node": r"lymph|\bnode\b",
    "word 'biopsy'": r"biopsy", "word 'mass'": r"\bmass\b", "word 'lesion'": r"lesion",
}


def site_analysis(df: pd.DataFrame) -> None:
    section("4b. SITE/LOCATION")
    s = df["site_norm"]
    out(f"Unique raw values: {df['SITE/LOCATION'].nunique()}  |  "
        f"after strip + lower-case: {s.nunique()}")
    out(f"Raw values with leading/trailing spaces: "
        f"{(df['SITE/LOCATION'].dropna() != df['SITE/LOCATION'].dropna().str.strip()).sum()}")
    out("\n15 most common normalised values:")
    out(s.value_counts().head(15))

    rows = {}
    for name, rx in SITE_KEYWORDS.items():
        hit = s.fillna("").str.contains(rx, regex=True)
        counts = df.loc[hit, TARGET].value_counts().reindex(CLASSES, fill_value=0)
        rows[name] = {**counts.to_dict(), "total": int(hit.sum()),
                      "% SQUAMOUS": round(counts["SQUAMOUS"] / max(hit.sum(), 1) * 100, 1)}
    kw = pd.DataFrame(rows).T
    out("\nKeyword groups (a row can match several groups):")
    out(kw)
    out(f"Overall % SQUAMOUS for comparison: "
        f"{(df[TARGET] == 'SQUAMOUS').mean() * 100:.1f}")

    fig, ax = plt.subplots(figsize=(7.5, 5))
    kw_plot = kw.iloc[::-1]
    y = np.arange(len(kw_plot))
    h = 0.38
    for i, cls in enumerate(CLASSES):
        bars = ax.barh(y + (0.5 - i) * h, kw_plot[cls].astype(int), height=h,
                       color=CLASS_COLORS[cls], label=cls, edgecolor=SURFACE, linewidth=2)
        ax.bar_label(bars, fontsize=8, color=INK_SECONDARY, padding=2)
    ax.set_yticks(y, kw_plot.index)
    ax.set_xlabel("Number of slides whose site text contains the keyword")
    ax.legend(loc="lower right")
    ax.set_title("SITE/LOCATION keywords by class")
    out("Figure: " + save(fig, "08_site_keywords_by_class.png"))


# ----------------------------------------------------------------------------
# 5 + 6. IHC markers
# ----------------------------------------------------------------------------
def marker_analysis(df: pd.DataFrame) -> None:
    section("5. IHC MARKERS: positive / negative / missing (missing is NOT negative)")
    status = pd.DataFrame({m: df[f"{m}_status"].value_counts()
                           .reindex(["positive", "negative", "missing"], fill_value=0)
                           for m in MARKER_COLUMNS}).T
    status["tested"] = status["positive"] + status["negative"]
    status["% positive among tested"] = pct(status["positive"], status["tested"])
    out(status)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(MARKER_COLUMNS))
    left = np.zeros(len(MARKER_COLUMNS))
    for st in ["positive", "negative", "missing"]:
        vals = status[st].values
        ax.barh(y, vals, left=left, height=0.6, color=STATUS_COLORS[st], label=st,
                edgecolor=SURFACE, linewidth=2)
        for yi, v, start in zip(y, vals, left):
            if v >= 14:
                ax.text(start + v / 2, yi, str(v), ha="center", va="center",
                        color="white" if st != "missing" else INK, fontsize=9)
        left += vals
    ax.set_yticks(y, MARKER_COLUMNS)
    ax.invert_yaxis()
    ax.set_xlabel("Number of slides (311 total)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    ax.set_title("Marker results: CK7 and CK20 are almost never recorded")
    out("Figure: " + save(fig, "09_marker_status_counts.png"))

    section("6. IHC MARKERS vs TARGET")
    for m in MARKER_COLUMNS:
        tab = pd.crosstab(df[f"{m}_status"], df[TARGET]) \
                .reindex(index=["positive", "negative", "missing"], columns=CLASSES, fill_value=0)
        out(f"\n--- {m} (counts) ---")
        out(tab)
    out("\n% positive among TESTED slides, per class:")
    pos_rate = {}
    for m in MARKER_COLUMNS:
        tested = df[df[m].notna()]
        pos_rate[m] = {c: f"{(tested.loc[tested[TARGET] == c, m] == 1).mean() * 100:.1f}% "
                          f"of {(tested[TARGET] == c).sum()}" for c in CLASSES}
    out(pd.DataFrame(pos_rate).T)

    # Small multiples: one panel per marker, 100% stacked bar per class.
    fig, axes = plt.subplots(1, len(MARKER_COLUMNS), figsize=(12, 3.6), sharey=True)
    for ax, m in zip(axes, MARKER_COLUMNS):
        tab = pd.crosstab(df[TARGET], df[f"{m}_status"], normalize="index") \
                .reindex(index=CLASSES, columns=["positive", "negative", "missing"],
                         fill_value=0) * 100
        bottom = np.zeros(len(CLASSES))
        for st in ["positive", "negative", "missing"]:
            ax.bar(range(len(CLASSES)), tab[st], bottom=bottom, width=0.65,
                   color=STATUS_COLORS[st], label=st, edgecolor=SURFACE, linewidth=2)
            for xi, (v, b) in enumerate(zip(tab[st], bottom)):
                if v >= 8:
                    ax.text(xi, b + v / 2, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if st != "missing" else INK)
            bottom += tab[st].values
        ax.set_xticks(range(len(CLASSES)), ["ADENO", "SQUAM."])
        ax.set_title(m, fontsize=11)
    axes[0].set_ylabel("% of slides in the class")
    axes[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.12), ncol=3)
    fig.suptitle("Marker status within each class (%): TTF1/Napsin A point to ADENO, p40 to SQUAMOUS",
                 x=0.01, y=1.06, ha="left", fontweight="bold", color=INK)
    out("Figure: " + save(fig, "10_marker_status_by_class.png"))

    # Correlation heatmap on recorded values only (pairwise), with n per cell.
    num = pd.DataFrame({
        "age": df["age"],
        "sex (M=1)": (df["sex"] == "M").astype(float).where(df["sex"].notna()),
        **{m: df[m] for m in MARKER_COLUMNS},
        "label (SQ=1)": (df[TARGET] == "SQUAMOUS").astype(float),
    })
    corr = num.corr()  # pandas uses pairwise-complete observations
    n_pairs = num.notna().astype(int).T @ num.notna().astype(int)
    out("\nPairwise correlation (Pearson; for two 0/1 columns this is the phi coefficient):")
    out(corr.round(2))
    out("\nNumber of slides behind each correlation:")
    out(n_pairs)

    fig, ax = plt.subplots(figsize=(7.5, 6.3))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    labels = corr.columns.tolist()
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            r, n = corr.iat[i, j], n_pairs.iat[i, j]
            txt = "n/a" if pd.isna(r) else f"{r:.2f}"
            ax.text(j, i, f"{txt}\nn={n}", ha="center", va="center", fontsize=7,
                    color="white" if not pd.isna(r) and abs(r) > 0.6 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.set_label("correlation", color=INK_SECONDARY)
    ax.set_title("Correlations (each cell uses only slides where both are recorded)",
                 fontsize=11)
    out("Figure: " + save(fig, "11_correlation_heatmap.png"))


# ----------------------------------------------------------------------------
# 7. Duplicates and repeated cases
# ----------------------------------------------------------------------------
def duplicates(df: pd.DataFrame, raw_cols: list[str]) -> None:
    section("7. DUPLICATES AND REPEATED CASES")
    out(f"Exact duplicate rows: {df[raw_cols].duplicated().sum()}")
    out(f"Duplicates ignoring slide_id: "
        f"{df[raw_cols].drop(columns='slide_id').duplicated().sum()}")
    out(f"Unique case_id: {df['case_id'].nunique()} of {len(df)} rows")
    rep = df[df["case_id"].duplicated(keep=False)]
    out(rep[["slide_id", "case_id", TARGET, "Age/Sex", "SITE/LOCATION"]])
    other = [c for c in raw_cols if c != "slide_id"]
    same = rep.groupby("case_id")[other].nunique(dropna=False).le(1).all(axis=1)
    out(f"All other columns identical within each repeated case: {same.to_dict()}")


# ----------------------------------------------------------------------------
# Diagnosis (kept for analysis; may reveal the target)
# ----------------------------------------------------------------------------
def diagnosis_analysis(df: pd.DataFrame) -> None:
    section("DIAGNOSIS (analysis only: this column may reveal the target)")
    d = df["Diagnosis"].str.lower()
    # Typo variants found in Stage 1 are included.
    adeno = d.str.contains(r"\b(?:adeno|adino|aedno|aeno)")
    squam = d.str.contains(r"\b(?:squam|sequam|squom|squuam)")
    named = np.select([adeno & squam, adeno, squam], ["both", "adeno", "squamous"], "neither")
    out("Subtype named in the Diagnosis text (typo-tolerant search) vs label:")
    out(pd.crosstab(named, df[TARGET], margins=True))
    timing = np.select([d.str.contains(r"suggested\s+ihc"),
                        d.str.contains(r"\bihc\b|immuno\s*-?\s*histo")],
                       ["recommends IHC (written before IHC)",
                        "cites IHC (written after IHC)"], "does not mention IHC")
    out("\nDoes the Diagnosis mention IHC?")
    out(pd.crosstab(timing, df[TARGET], margins=True))


# ----------------------------------------------------------------------------
# 9. Outliers and data-entry issues
# ----------------------------------------------------------------------------
def outliers_and_quality(df: pd.DataFrame) -> None:
    section("9. OUTLIERS AND POSSIBLE DATA-ENTRY ISSUES")

    q1, q3 = df["age"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out(f"Age: Q1={q1}, Q3={q3}, IQR={iqr} -> outlier fences [{lo}, {hi}]")
    out(f"Age range observed: {df['age'].min()} to {df['age'].max()}")
    out("Rows outside the fences:")
    out(df.loc[(df["age"] < lo) | (df["age"] > hi), ["slide_id", TARGET, "Age/Sex"]])

    out("\nSITE/LOCATION values that contain marker names (text in the wrong column?):")
    mask = df["site_norm"].fillna("").str.contains(r"ttf\s*1|napsin|p40")
    out(df.loc[mask, ["slide_id", "SITE/LOCATION", "IHC"]].replace("\n", " / ", regex=True))

    out("\nSITE/LOCATION values outside the chest:")
    out(df.loc[df["site_norm"].fillna("").str.contains(r"buccal|alveolus"),
               ["slide_id", TARGET, "SITE/LOCATION", "Diagnosis"]])

    out("\nRow with missing SITE/LOCATION:")
    out(df.loc[df["SITE/LOCATION"].isna(), ["slide_id", TARGET, "IHC"]])

    all_markers_missing = df[MARKER_COLUMNS].isna().all(axis=1)
    out(f"\nIHC text present but all 5 marker columns empty: "
        f"{(df['IHC'].notna() & all_markers_missing).sum()} rows")
    out(df.loc[df["IHC"].notna() & all_markers_missing, ["slide_id", TARGET, "IHC"]]
        .replace("\n", " / ", regex=True))
    out(f"Marker columns filled but no IHC text: "
        f"{(df['IHC'].isna() & ~all_markers_missing).sum()} rows")

    # Does the IHC text MENTION a marker whose column is empty, or vice versa?
    ihc = df["IHC"].fillna("").str.lower()
    rows = []
    for m, rx in MARKER_MENTION.items():
        mentioned = ihc.str.contains(rx, regex=True)
        rows.append({"marker": m,
                     "mentioned in text, column empty": int((mentioned & df[m].isna()).sum()),
                     "column filled, not mentioned in text": int((~mentioned & df[m].notna()).sum())})
    out("\nIHC text vs structured column (mention only, results not compared):")
    out(pd.DataFrame(rows).set_index("marker"))

    out("\nMarker results that contradict the textbook pattern for the label"
        "\n(could be genuine biology, a label problem, or an entry error):")
    odd = df[((df["TTF1"] == 1) & (df[TARGET] == "SQUAMOUS")) |
             ((df["Napsin A"] == 1) & (df[TARGET] == "SQUAMOUS")) |
             ((df["p40"] == 1) & (df[TARGET] == "ADENO"))]
    out(odd[["slide_id", TARGET, "TTF1", "Napsin A", "p40", "Diagnosis"]]
        .replace("\n", " ", regex=True).to_string(max_colwidth=80))


def main() -> None:
    np.random.seed(RANDOM_SEED)  # nothing here relies on global randomness; set for safety
    apply_style()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 70)

    raw = load_raw()
    raw_cols = raw.columns.tolist()
    df = add_temporary_columns(raw)

    target_distribution(df)
    missing_values(df, raw_cols)
    column_overview(df, raw_cols)
    age_sex_analysis(df)
    site_analysis(df)
    marker_analysis(df)
    duplicates(df, raw_cols)
    diagnosis_analysis(df)
    outliers_and_quality(df)

    # Safety check: the raw data must be unchanged by everything above.
    assert load_raw().equals(raw), "raw data changed during EDA"
    out("\nCheck passed: raw CSV content unchanged.")

    EDA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EDA_REPORT_PATH.write_text("\n".join(_REPORT), encoding="utf-8")
    print(f"\nReport written to {EDA_REPORT_PATH}")


if __name__ == "__main__":
    main()
