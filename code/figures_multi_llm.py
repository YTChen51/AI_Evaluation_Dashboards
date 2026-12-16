"""
Publication figures (600 DPI PNG + vector PDF) from the output of analysis_multi_llm.py.

  fig_multi_llm_benchmark   ranking rho, MAE, and bias per model with 95% CIs and constant-score baselines
  fig_difference_heatmap    model minus expert score per sub-indicator x dashboard (one panel per model)
  fig_bland_altman          Bland-Altman plots with naive and repeated-measures limits of agreement
  fig_run_consistency       per-dashboard mean score in each repeated run, with mean +/- SD (models with >= 2 runs)

Usage:
    python figures_multi_llm.py [--analysis-dir ../results/3_analysis] [--out-dir ../results/4_figures]
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Reference palette (validated: categorical slots 1-3 pass all-pairs CVD and normal-vision checks; slot 4 passes
# adjacent-pair checks only, so every figure also separates models by panel or labelled row and by marker shape).
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "D", "^", "v"]
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#a52a2a"])

# Colour and marker follow the model, never its position in a list.
MODEL_STYLE = {
    "claude-opus-5-5": ("Claude Opus 5.5", 0),
    "gpt-4o-2024-11-20 (published)": ("GPT-4o, archived run", 1),
    "gpt-4o-2024-11-20 (manuscript Table 4)": ("GPT-4o, Table 4 (3-run mean)", 2),
    "Qwen4-35B-A3B-UD-Q4_K_XL": ("Qwen4-35B-A3B (local, 4-bit)", 3),
}

DASHBOARD_SHORT = {
    "dashboard_1_Foodsystem": "Food Systems",
    "dashboard_2_Fortification": "Fortification Data Exchange",
    "dashboard_3_FAO_consumption": "Individual Food Consumption",
    "dashboard_4_state_malnutrition": "Acute Malnutrition",
    "dashboard_5_hungermap": "Hunger Map",
    "dashboard_6_landscape": "Nutrition Landscape",
    "dashboard_7_target_tracking": "Targets Tracking",
}
DASHBOARD_ORDER = ["dashboard_1_Foodsystem", "dashboard_2_Fortification", "dashboard_3_FAO_consumption",
                   "dashboard_5_hungermap", "dashboard_4_state_malnutrition", "dashboard_6_landscape",
                   "dashboard_7_target_tracking"]  # expert 2022 ranking order

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": TEXT_PRIMARY, "axes.labelcolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def style(model, i=0):
    label, slot = MODEL_STYLE.get(model, (model, len(CATEGORICAL) + i))
    color = CATEGORICAL[slot] if slot < len(CATEGORICAL) else TEXT_SECONDARY  # no generated hues past slot 3
    return label, color, MARKERS[slot % len(MARKERS)]


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def panels(n, w, h, **kw):
    """One row of panels for up to three models, otherwise a two-column grid (keeps figures page-width)."""
    ncols = n if n <= 3 else 2
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False, **kw)
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    if nrows > 1:
        fig.subplots_adjust(hspace=0.35)
    return fig, axes, flat[:n]


def in_bottom_row(idx, n, ncols):
    return idx >= n - ncols


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_benchmark(summary, out_dir):
    models = summary["models"]
    labels = [style(m)[0] for m in models]
    y = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.5 * len(models) + 1.4), sharey=True)
    panels = [
        ("a  Dashboard ranking vs experts", "Spearman ρ (95% CI)",
         lambda r: (r["ranking"]["rho"], r["ranking"]["ci_low"], r["ranking"]["ci_high"]), (-1, 1)),
        ("b  Mean absolute error", "Score points (95% CI)",
         lambda r: (r["pooled"]["mae"], r["pooled"]["mae_ci_low"], r["pooled"]["mae_ci_high"]), None),
        ("c  Mean bias (model − expert)", "Score points (95% CI)",
         lambda r: (r["pooled"]["bias"], r["pooled"]["bias_ci_low"], r["pooled"]["bias_ci_high"]), None),
    ]
    for ax, (title, xlabel, get, xlim) in zip(axes, panels):
        for yi, m in zip(y, models):
            est, lo, hi = get(summary["per_model"][m])
            _, color, marker = style(m)
            ax.plot([lo, hi], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(est, yi, marker=marker, markersize=6, color=color, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f"{est:.2f}", (hi, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=7, color=TEXT_SECONDARY,
                        bbox=dict(boxstyle="square,pad=0.1", facecolor=SURFACE, edgecolor="none"))
        ax.set_title(title, loc="left", color=TEXT_PRIMARY)
        ax.set_xlabel(xlabel)
        if xlim:
            ax.set_xlim(*xlim)
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        grid(ax)
    # Reviewer 2 constant-score baselines on the MAE panel (same for every model)
    base = summary["per_model"][models[0]]["baselines"]
    lodo = base["expert_subindicator_mean_leave_one_dashboard_out"]["mae"]
    grand = base["expert_grand_mean"]["mae"]
    for value, text, ls, ha, dx in [(lodo, "baseline:\nLODO mean", (0, (1, 1.5)), "right", -3),
                                    (grand, "baseline:\nexpert mean", (0, (4, 2)), "left", 3)]:
        axes[1].axvline(value, color=TEXT_SECONDARY, linewidth=1, linestyle=ls)
        axes[1].annotate(text, (value, y.max() + 0.75), xytext=(dx, 0), textcoords="offset points", ha=ha,
                         va="top", fontsize=6, color=TEXT_SECONDARY, linespacing=1.1)
    axes[1].set_xlim(0, None)
    axes[0].set_yticks(y, labels)
    axes[0].set_ylim(-0.6, y.max() + 0.8)
    save(fig, out_dir, "fig_multi_llm_benchmark")


def fig_heatmap(paired, out_dir):
    models = list(dict.fromkeys(paired["model_name"]))
    subs = list(dict.fromkeys(paired["sub_indicator"]))
    principles = paired.drop_duplicates("sub_indicator").set_index("sub_indicator")["principle"]
    lim = np.ceil((paired["model"] - paired["expert"]).abs().max())
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, axes, flat = panels(len(models), 3.4, 3.6, sharey=True)
    for idx, (ax, m) in enumerate(zip(flat, models)):
        g = paired[paired["model_name"] == m]
        diff = (g.assign(d=g["model"] - g["expert"]).pivot(index="sub_indicator", columns="dashboard", values="d")
                .loc[subs, DASHBOARD_ORDER])
        im = ax.imshow(diff.values, cmap=DIVERGING, norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(diff.values):
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.6 * lim else TEXT_PRIMARY)
        if in_bottom_row(idx, len(models), axes.shape[1]):
            ax.set_xticks(range(len(DASHBOARD_ORDER)), [DASHBOARD_SHORT[d] for d in DASHBOARD_ORDER],
                          rotation=55, ha="right")
        else:
            ax.set_xticks(range(len(DASHBOARD_ORDER)), [])
        if idx % axes.shape[1] == 0:
            ax.set_yticks(range(len(subs)), [f"{principles[s]} · {s}" for s in subs])
        ax.set_title(style(m)[0], loc="left", color=TEXT_PRIMARY)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # separators between 4E principles
        for i in range(1, len(subs)):
            if principles[subs[i]] != principles[subs[i - 1]]:
                ax.axhline(i - 0.5, color=SURFACE, linewidth=2)
    cbar = fig.colorbar(im, ax=list(flat), shrink=0.7, pad=0.02)
    cbar.set_label("Model − expert score (points on 1–10 scale)\nred = model higher, blue = model lower")
    cbar.outline.set_visible(False)
    save(fig, out_dir, "fig_difference_heatmap")


def fig_bland_altman(summary, paired, out_dir):
    models = list(dict.fromkeys(paired["model_name"]))
    fig, axes, flat = panels(len(models), 3.2, 3.0, sharey=True)
    for idx, (ax, m) in enumerate(zip(flat, models)):
        g = paired[paired["model_name"] == m]
        avg, diff = (g["model"] + g["expert"]) / 2, g["model"] - g["expert"]
        ba = summary["per_model"][m]["bland_altman"]
        _, color, marker = style(m)
        ax.scatter(avg, diff, s=16, color=color, marker=marker, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        ax.axhline(ba["bias"], color=TEXT_PRIMARY, linewidth=1.2)
        for k, ls in [("repeated", "-"), ("naive", (0, (3, 2)))]:
            for side in ("low", "high"):
                ax.axhline(ba[f"loa_{k}_{side}"], color=TEXT_SECONDARY, linewidth=0.9, linestyle=ls)
        trans = ax.get_yaxis_transform()  # x in axes fraction, y in data units
        ax.text(0.99, ba["bias"], f"bias {ba['bias']:+.2f}", transform=trans, ha="right", va="bottom", fontsize=6.5)
        ax.text(0.99, ba["loa_repeated_high"], f"upper LoA {ba['loa_repeated_high']:.2f}", transform=trans,
                ha="right", va="bottom", fontsize=6.5, color=TEXT_SECONDARY)
        ax.text(0.99, ba["loa_repeated_low"], f"lower LoA {ba['loa_repeated_low']:.2f}", transform=trans,
                ha="right", va="top", fontsize=6.5, color=TEXT_SECONDARY)
        ax.set_title(style(m)[0], loc="left", color=TEXT_PRIMARY)
        if in_bottom_row(idx, len(models), axes.shape[1]):
            ax.set_xlabel("Mean of model and expert score")
        if idx % axes.shape[1] == 0:
            ax.set_ylabel("Model − expert score")
        grid(ax, "y")
    fig.text(0.01, -0.04, "Solid grey: limits of agreement corrected for repeated measures within dashboard "
             "(Bland & Altman 2007); dashed: uncorrected. n = 91 dashboard × sub-indicator pairs.",
             fontsize=6.5, color=TEXT_SECONDARY)
    save(fig, out_dir, "fig_bland_altman")


def fig_run_consistency(scores, out_dir):
    multi = [m for m, g in scores.groupby("model", sort=False) if g["run"].nunique() > 1]
    if not multi:
        print("fig_run_consistency: no model with repeated runs yet; skipped")
        return
    per_run = scores[scores["model"].isin(multi)].groupby(["model", "dashboard", "run"])["score"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    width = 0.7 / len(multi)
    for k, m in enumerate(multi):
        _, color, marker = style(m)
        for j, d in enumerate(DASHBOARD_ORDER):
            vals = per_run[(per_run["model"] == m) & (per_run["dashboard"] == d)]["score"].values
            x = j + (k - (len(multi) - 1) / 2) * width
            jitter = np.linspace(-width * 0.25, width * 0.25, len(vals)) if len(vals) > 1 else [0]
            ax.scatter(x + np.asarray(jitter), vals, s=10, color=color, alpha=0.55, edgecolors="none", zorder=2)
            ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0, fmt=marker, color=color,
                        markersize=5, markeredgecolor=SURFACE, elinewidth=1.5, capsize=0, zorder=3,
                        label=style(m)[0] if j == 0 else None)
    ax.set_xticks(range(len(DASHBOARD_ORDER)), [DASHBOARD_SHORT[d] for d in DASHBOARD_ORDER], rotation=30, ha="right")
    ax.set_ylabel("Mean score over 45 criteria")
    ax.set_title("Run-to-run variation (small dots: individual runs; marker and bar: mean ± SD)",
                 loc="left", color=TEXT_PRIMARY)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    grid(ax, "y")
    save(fig, out_dir, "fig_run_consistency")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analysis-dir", default=os.path.join(HERE, "..", "results", "3_analysis"))
    parser.add_argument("--out-dir", default=os.path.join(HERE, "..", "results", "4_figures"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.analysis_dir, "summary.json")) as f:
        summary = json.load(f)
    paired = pd.read_csv(os.path.join(args.analysis_dir, "paired_subindicator_scores.csv"))
    scores = pd.read_csv(os.path.join(args.analysis_dir, "criterion_scores_long.csv"))

    fig_benchmark(summary, args.out_dir)
    fig_heatmap(paired, args.out_dir)
    fig_bland_altman(summary, paired, args.out_dir)
    fig_run_consistency(scores, args.out_dir)
    print(f"Figures written to {args.out_dir}")


if __name__ == "__main__":
    main()
