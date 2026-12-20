"""Stage-wise statistics, percentage changes and significance tests for the extracted features.

Usage (from the repository root):
    python feature_analysis/src/growth_analysis.py
    python feature_analysis/src/growth_analysis.py --splits train   # reference stats from train only

Inputs:  results/sunflower_features.csv (from run_extraction.py)
Outputs: results/stage_statistics.csv   - per stage_id x feature: mean, std, median, q1, q3, sem, n
                                         (this is the reference-statistics file the digital twin reads)
         results/percentage_changes.csv - consecutive stages and Stage1 -> Stage5
         results/statistical_tests.csv  - Kruskal-Wallis across stages + consecutive Mann-Whitney U
         results/plots/*.png

Change rules agreed in the team plan:
    percentage change = (next mean - current mean) / current mean * 100
    zero baseline      -> report the absolute change instead
    ratio features     -> report the difference in percentage points (pp); the relative % is kept too
Rows with a QA flag (tiny_head, border_leak) are excluded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURES, FEATURE_NAMES  # noqa: E402

MODULE = Path(__file__).resolve().parents[1]
STAGES = {0: "Young Bud", 1: "Mature Bud", 2: "Early Bloom", 3: "Full Bloom", 4: "Wilted"}
# features that are shares of something (0-1): differences are reported in percentage points
RATIO_FEATURES = {"head_area_ratio", "petal_ratio", "disc_ratio", "disc_to_flower_ratio", "yellow_ratio",
                  "green_ratio", "brown_ratio", "bloom_index", "wilting_index"}
ZERO = 1e-9

# reference palette (dataviz skill, light surface): categorical slots 1-3, text inks, diverging poles
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])


def stage_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sid, feat), v in df.melt(id_vars="stage_id", value_vars=FEATURE_NAMES,
                                  var_name="feature").groupby(["stage_id", "feature"]):
        x = v.value.dropna().to_numpy(float)
        n = len(x)
        rows.append({"stage_id": sid, "stage_name": STAGES[sid], "feature": feat,
                     "mean": x.mean() if n else np.nan, "std": x.std(ddof=1) if n > 1 else np.nan,
                     "median": np.median(x) if n else np.nan,
                     "q1": np.percentile(x, 25) if n else np.nan, "q3": np.percentile(x, 75) if n else np.nan,
                     "sem": x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                     "n": n, "n_missing": int(v.value.isna().sum())})
    out = pd.DataFrame(rows)
    out["feature"] = pd.Categorical(out.feature, FEATURE_NAMES, ordered=True)
    return out.sort_values(["stage_id", "feature"]).reset_index(drop=True)


def percentage_changes(st: pd.DataFrame) -> pd.DataFrame:
    means = st.pivot(index="feature", columns="stage_id", values="mean")
    pairs = [(i, i + 1) for i in range(4)] + [(0, 4)]
    rows = []
    for feat in FEATURE_NAMES:
        for a, b in pairs:
            fa, fb = means.loc[feat, a], means.loc[feat, b]
            diff = fb - fa
            pct = diff / fa * 100 if abs(fa) > ZERO else np.nan
            is_ratio = feat in RATIO_FEATURES
            if is_ratio:
                reported, unit = diff * 100, "pp"
            elif abs(fa) <= ZERO:
                reported, unit = diff, "absolute"
            else:
                reported, unit = pct, "%"
            rows.append({"feature": feat, "from_stage": a, "to_stage": b,
                         "transition": f"{STAGES[a]} -> {STAGES[b]}",
                         "from_mean": fa, "to_mean": fb, "absolute_change": diff,
                         "pct_change": pct, "pp_change": diff * 100 if is_ratio else np.nan,
                         "reported_change": reported, "reported_unit": unit,
                         "direction": "increase" if diff > 0 else "decrease" if diff < 0 else "no change"})
    return pd.DataFrame(rows)


def _holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def statistical_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feat in FEATURE_NAMES:
        groups = [df.loc[df.stage_id == s, feat].dropna().to_numpy(float) for s in range(5)]
        ok = [g for g in groups if len(g) > 0]
        n = sum(map(len, ok))
        if len(ok) >= 2 and np.ptp(np.concatenate(ok)) > 0:
            h, p = stats.kruskal(*ok)
            eps2 = (h - len(ok) + 1) / (n - len(ok))
            rows.append({"feature": feat, "test": "kruskal_wallis", "comparison": "all stages",
                         "statistic": h, "p_value": p, "p_holm": np.nan, "effect_size": eps2,
                         "effect_measure": "epsilon_squared", "n": n})
        pair_rows = []
        for a in range(4):
            x, y = groups[a + 1], groups[a]
            if len(x) and len(y):
                u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
                delta = 2 * u / (len(x) * len(y)) - 1  # >0: next stage tends to be larger
                pair_rows.append({"feature": feat, "test": "mann_whitney_u",
                                  "comparison": f"{STAGES[a]} -> {STAGES[a + 1]}", "statistic": u,
                                  "p_value": p, "effect_size": delta, "effect_measure": "cliffs_delta",
                                  "n": len(x) + len(y)})
        if pair_rows:
            adj = _holm(np.array([r["p_value"] for r in pair_rows]))
            for r, q in zip(pair_rows, adj):
                r["p_holm"] = q
            rows += pair_rows
    out = pd.DataFrame(rows)
    out["significant_0_05"] = np.where(out.test == "kruskal_wallis", out.p_value < 0.05, out.p_holm < 0.05)
    return out


# ------------------------------------------------------------------ plots
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_colour_trends(st: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for color, feat, label in zip(SERIES, ["yellow_ratio", "green_ratio", "brown_ratio"],
                                  ["Yellow", "Green", "Brown"]):
        s = st[st.feature == feat].sort_values("stage_id")
        m, ci = s["mean"] * 100, 1.96 * s["sem"] * 100
        ax.fill_between(s.stage_id, m - ci, m + ci, color=color, alpha=0.15, linewidth=0)
        ax.plot(s.stage_id, m, color=color, linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=2, label=label)
        ax.annotate(label, (4, m.iloc[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color=TEXT, fontsize=9)
    ax.set_xticks(range(5), STAGES.values())
    ax.set_xlim(-0.2, 4.6)
    ax.set_ylabel("Share of head pixels (%)", color=TEXT, fontsize=9)
    ax.set_title("Head colour composition by growth stage (mean, 95% CI)", color=TEXT, fontsize=11, loc="left",
                 pad=24)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame, out: Path):
    cols = 4
    rows = int(np.ceil(len(FEATURE_NAMES) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 2.6), dpi=130)
    for ax, feat in zip(axes.flat, FEATURE_NAMES):
        data = [df.loc[df.stage_id == s, feat].dropna() for s in range(5)]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=TEXT, linewidth=1.5),
                        whiskerprops=dict(color=TEXT2), capprops=dict(color=TEXT2))
        for b in bp["boxes"]:
            b.set(facecolor=SERIES[0], alpha=0.55, edgecolor=SERIES[0])
        ax.set_title(feat, fontsize=9, color=TEXT, loc="left")
        ax.set_xticks(range(1, 6), ["S1", "S2", "S3", "S4", "S5"])
        _style(ax)
    for ax in axes.flat[len(FEATURE_NAMES):]:
        ax.axis("off")
    fig.suptitle("Feature distributions by stage (S1 Young Bud ... S5 Wilted; boxes = IQR, whiskers 1.5 IQR)",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_change_heatmap(pc: pd.DataFrame, out: Path):
    cons = pc[pc.to_stage == pc.from_stage + 1]
    mat = cons.pivot(index="feature", columns="transition", values="reported_change").reindex(FEATURE_NAMES)
    mat = mat[[f"{STAGES[i]} -> {STAGES[i + 1]}" for i in range(4)]]
    units = cons.pivot(index="feature", columns="transition", values="reported_unit").reindex(FEATURE_NAMES)[mat.columns]
    # colour by a symmetric, clipped scale so a few huge relative changes do not wash out the rest
    lim = 100
    fig, ax = plt.subplots(figsize=(8.5, 9), dpi=150)
    ax.imshow(mat.clip(-lim, lim).to_numpy(float), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:+.1f} {units.iat[i, j]}", ha="center", va="center", fontsize=8, color=TEXT)
    ax.set_xticks(range(mat.shape[1]), [c.replace(" -> ", "\n-> ") for c in mat.columns], fontsize=8, color=TEXT2)
    ax.set_yticks(range(mat.shape[0]), mat.index, fontsize=8, color=TEXT2)
    ax.set_xticks(np.arange(-0.5, mat.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, mat.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Change between consecutive stages\n(pp for ratio features, % otherwise; colour clipped at ±100)",
                 color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default=str(MODULE / "results/sunflower_features.csv"))
    ap.add_argument("--outdir", default=str(MODULE / "results"))
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"],
                    help="manifest splits to include (default: all usable originals)")
    a = ap.parse_args(argv)

    df = pd.read_csv(a.features, dtype={"qa_flag": str})
    df["qa_flag"] = df.qa_flag.fillna("")
    total = len(df)
    df = df[df.split.isin(a.splits) & (df.qa_flag == "")]
    print(f"{len(df)} of {total} rows used (splits {a.splits}, QA-flagged rows excluded)")

    outdir = Path(a.outdir)
    (outdir / "plots").mkdir(parents=True, exist_ok=True)
    st = stage_statistics(df)
    pc = percentage_changes(st)
    tests = statistical_tests(df)
    st.to_csv(outdir / "stage_statistics.csv", index=False, float_format="%.6g")
    pc.to_csv(outdir / "percentage_changes.csv", index=False, float_format="%.6g")
    tests.to_csv(outdir / "statistical_tests.csv", index=False, float_format="%.6g")
    pd.DataFrame([{"feature": k, "group": g, "description": d, "reported_unit": "pp" if k in RATIO_FEATURES else "%"}
                  for k, (g, d) in FEATURES.items()]).to_csv(outdir / "feature_dictionary.csv", index=False)

    plot_colour_trends(st, outdir / "plots/colour_trends.png")
    plot_boxplots(df, outdir / "plots/feature_boxplots.png")
    plot_change_heatmap(pc, outdir / "plots/percentage_change_heatmap.png")
    print(f"wrote statistics, changes, tests and plots to {outdir}")


if __name__ == "__main__":
    main()
