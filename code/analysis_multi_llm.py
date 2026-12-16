"""
Multi-LLM agreement analysis against the 2022 expert benchmark.

Reads
  * code/benchmark/expert_2022_subindicator_scores.csv    expert scores per dashboard x sub-indicator (1-5 Likert;
                                                          rescaled linearly to 1-10, see rescale_1to5)
  * code/benchmark/expert_2022_rankings.csv               expert dashboard ranking (2022)
  * results/2_model_evaluations/*/dashboard_*-4o-latest.txt  archived GPT-4o evaluations (Markdown, single run)
  * results/2_model_evaluations/<model>/run_<k>/<dashboard>.json  evaluations from Dashboard_llm_evaluation.py

Writes tables, a JSON summary, and a Markdown report to results/3_analysis/.

Statistics
  1. Dashboard ranking: Spearman rho vs expert ranks, exact permutation p (all 7! orderings),
     95% CI by Fisher z with the Bonett-Wright standard error.
  2. Per sub-indicator Spearman rho across the 7 dashboards (exact p, Holm-adjusted p, 95% CI).
  3. Pooled agreement on the 91 dashboard x sub-indicator pairs: bias, MAE, RMSE, Lin's CCC,
     ICC(A,1)/ICC(C,1), Krippendorff's alpha (interval); 95% CIs by cluster bootstrap over dashboards.
  4. Bland-Altman limits of agreement, naive and corrected for repeated measures within dashboard
     (Bland & Altman 2007, method for multiple observations per subject); proportional bias by
     regression of difference on mean with dashboard-clustered standard errors.
  5. Scale-free comparison: the same error metrics after z-scoring expert and model scores.
  6. Reviewer 2 baselines: constant predictors (expert grand mean / median, sub-indicator mean,
     leave-one-dashboard-out sub-indicator mean) and permutation tests that shuffle the pairing
     between dashboards (exact, 5,040 permutations) or within each sub-indicator (Monte Carlo).
  7. Run-to-run consistency for models with repeated runs: mean +/- SD per dashboard, ICC(2,1) and
     ICC(2,k) across runs, Krippendorff's alpha (ordinal) across runs, share of identical scores.
  8. Inter-model agreement on the 315 criterion-level scores: Spearman, quadratic weighted kappa, ICC.
  9. Score distribution: range, share of scores >= 6, and scores on criteria the model flagged as not
     assessable from static inputs.
"""

import argparse
import glob
import itertools
import json
import os
import re

import krippendorff
import numpy as np
import pandas as pd
import pingouin as pg
import statsmodels.formula.api as smf
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")

DASHBOARD_LABELS = {
    "dashboard_1_Foodsystem": "Food Systems Dashboard",
    "dashboard_2_Fortification": "Global Fortification Data Exchange",
    "dashboard_3_FAO_consumption": "Global Individual Food Consumption Data Tool",
    "dashboard_4_state_malnutrition": "State of Acute Malnutrition",
    "dashboard_5_hungermap": "Hunger Map",
    "dashboard_6_landscape": "Nutrition Landscape Information System",
    "dashboard_7_target_tracking": "Global Nutrition Targets Tracking Tool",
}
PUBLISHED_GPT4O = "gpt-4o-2024-11-20 (published)"
# Sub-indicator values printed in manuscript Table 4 (reported as means of three runs; only one run is in results/)
# and the GPT-4o dashboard ranking printed in Table 3. Analysed as a separate condition.
TABLE4_GPT4O = "gpt-4o-2024-11-20 (manuscript Table 4)"
TABLE3_GPT4O_RANKS = {
    "dashboard_1_Foodsystem": 2, "dashboard_2_Fortification": 1, "dashboard_3_FAO_consumption": 4,
    "dashboard_5_hungermap": 3, "dashboard_4_state_malnutrition": 7, "dashboard_6_landscape": 6,
    "dashboard_7_target_tracking": 5,
}
SEED = 20261210
RNG = np.random.default_rng(SEED)  # re-seeded per model, so one model's CIs do not depend on which others are present
N_BOOT = 5000
N_PERM = 10000


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_items():
    with open(os.path.join(HERE, "criteria.json"), encoding="utf-8") as f:
        items = json.load(f)["items"]
    return pd.DataFrame(items).rename(columns={"id": "criterion"})


def parse_published_gpt4o(path):
    """Extract {criterion number: score} from the heterogeneous Markdown of the published GPT-4o runs (N/A -> NaN)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    starts = list(re.finditer(r"(?m)^\s*(\d{1,2})\.\s+\*\*", text))
    scores = {}
    for i, m in enumerate(starts):
        block = text[m.start(): starts[i + 1].start() if i + 1 < len(starts) else len(text)]
        # The last block runs to the end of the file; cut it at the summary so its "overall score" is not read.
        block = re.split(r"(?m)^\s*(?:---|#)", block)[0]
        s = re.search(r"Score:?\s*\**\s*(\d{1,2}|N/?A)(?:\s*/\s*10)?", block) or re.search(r"\*\*(\d{1,2}\s*/\s*10|N/?A)\*\*", block)
        if s:
            scores[int(m.group(1))] = np.nan if s.group(1).upper().startswith("N") else int(s.group(1).split("/")[0])
    if sorted(scores) != list(range(1, 46)):
        raise ValueError(f"{path}: parsed criteria {sorted(scores)}")
    return scores


def load_model_scores(results_dir, extra_model_dirs=()):
    """Every <results_dir>/<model>/run_<k>/ folder, plus each extra <model>/ folder given (e.g. sensitivity runs)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "dashboard_*-4o-latest.txt")) +
                       glob.glob(os.path.join(results_dir, "*", "dashboard_*-4o-latest.txt"))):
        dashboard = os.path.basename(path).split("-4o-latest")[0]
        for crit, score in parse_published_gpt4o(path).items():
            rows.append((PUBLISHED_GPT4O, 1, dashboard, crit, score, np.nan))
    paths = glob.glob(os.path.join(results_dir, "*", "run_*", "dashboard_*.json"))
    for extra in extra_model_dirs:
        paths += glob.glob(os.path.join(extra, "run_*", "dashboard_*.json"))
    for path in sorted(paths):
        model = path.split(os.sep)[-3]
        run = int(path.split(os.sep)[-2].split("_")[1])
        dashboard = os.path.basename(path)[:-5]
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
        for e in result["evaluations"]:
            rows.append((model, run, dashboard, e["criterion_id"], e["score"], float(e["assessable_from_inputs"])))
    return pd.DataFrame(rows, columns=["model", "run", "dashboard", "criterion", "score", "assessable"])


def rescale_1to5(x5):
    """Linear map of the 2022 expert 1-5 Likert scale onto the models' 1-10 scale: 1->1, 3->5.5, 5->10."""
    return 1 + (np.asarray(x5, float) - 1) * (10 - 1) / (5 - 1)


def load_expert(path):
    expert = pd.read_csv(path)
    # expert_score_x2 / 2 recovers the 1-5 mean without the extra rounding of the expert_score_1to5 column
    expert["expert_1to5"] = expert["expert_score_x2"] / 2
    expert["expert_1to10"] = rescale_1to5(expert["expert_1to5"])
    return expert


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
def spearman_exact(x, y):
    """Spearman rho with exact two-sided permutation p-value and Bonett-Wright Fisher-z 95% CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    n = len(x)
    if n <= 8:
        null = np.array([np.corrcoef(rx, ry[list(p)])[0, 1] for p in itertools.permutations(range(n))])
    else:
        null = np.array([np.corrcoef(rx, RNG.permutation(ry))[0, 1] for _ in range(N_PERM)])
    p = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    if abs(rho) < 1:
        se = np.sqrt((1 + rho ** 2 / 2) / (n - 3))
        lo, hi = np.tanh(np.arctanh(rho) + np.array([-1.96, 1.96]) * se)
    else:
        lo = hi = rho
    return rho, p, lo, hi


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def lins_ccc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    sxy = np.mean((x - x.mean()) * (y - y.mean()))
    return 2 * sxy / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)


def error_metrics(expert, model):
    d = np.asarray(model, float) - np.asarray(expert, float)
    return {"bias": d.mean(), "sd_diff": d.std(ddof=1), "mae": np.abs(d).mean(), "rmse": np.sqrt((d ** 2).mean()),
            "mae_bias_corrected": np.abs(d - d.mean()).mean()}


def cluster_bootstrap(df, fn, n_boot=N_BOOT):
    """Percentile CI resampling dashboards (clusters) with replacement."""
    dashboards = df["dashboard"].unique()
    groups = {d: g for d, g in df.groupby("dashboard")}
    draws = []
    for _ in range(n_boot):
        sample = pd.concat([groups[d] for d in RNG.choice(dashboards, len(dashboards), replace=True)])
        draws.append(fn(sample))
    draws = pd.DataFrame(draws)
    return draws.quantile(0.025), draws.quantile(0.975)


def bland_altman_repeated(df):
    """Bland & Altman (2007) limits of agreement for multiple observations per subject (true value varies)."""
    d = df["model"] - df["expert"]
    n_subj = df["dashboard"].nunique()
    m_i = df.groupby("dashboard").size()
    n_obs = len(df)
    subj_means = d.groupby(df["dashboard"]).mean()
    ms_between = (m_i * (subj_means - d.mean()) ** 2).sum() / (n_subj - 1)
    ms_within = ((d - df["dashboard"].map(subj_means)) ** 2).sum() / (n_obs - n_subj)
    divisor = (n_obs ** 2 - (m_i ** 2).sum()) / ((n_subj - 1) * n_obs)
    var_between = max(0.0, (ms_between - ms_within) / divisor)
    sd_total = np.sqrt(var_between + ms_within)
    sd_naive = d.std(ddof=1)
    fit = smf.ols("diff ~ avg", data=pd.DataFrame({"diff": d, "avg": (df["model"] + df["expert"]) / 2,
                                                  "dashboard": df["dashboard"]})).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df["dashboard"])[0]})
    return {
        "bias": d.mean(),
        "loa_naive_low": d.mean() - 1.96 * sd_naive, "loa_naive_high": d.mean() + 1.96 * sd_naive,
        "sd_repeated": sd_total,
        "loa_repeated_low": d.mean() - 1.96 * sd_total, "loa_repeated_high": d.mean() + 1.96 * sd_total,
        "share_within_repeated_loa": float(np.mean((d >= d.mean() - 1.96 * sd_total) & (d <= d.mean() + 1.96 * sd_total))),
        "proportional_bias_slope": fit.params["avg"], "proportional_bias_p_clustered": fit.pvalues["avg"],
        "proportional_bias_ci_low": fit.conf_int().loc["avg", 0], "proportional_bias_ci_high": fit.conf_int().loc["avg", 1],
    }


def icc_pair(df, a, b, targets):
    long = df.melt(id_vars=targets, value_vars=[a, b], var_name="rater", value_name="score")
    long["target"] = long[targets].astype(str).agg("|".join, axis=1)
    icc = pg.intraclass_corr(long, targets="target", raters="rater", ratings="score").set_index("Type")
    return icc.loc["ICC(A,1)", "ICC"], icc.loc["ICC(C,1)", "ICC"]


def weighted_kappa(a, b, categories=range(1, 11)):
    cats = list(categories)
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= obs.sum()
    exp = np.outer(obs.sum(1), obs.sum(0))
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    return 1 - (w * obs).sum() / (w * exp).sum()


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------
def subindicator_means(scores, items):
    """Mean over runs per criterion, then mean over criteria per sub-indicator."""
    crit = scores.groupby(["model", "dashboard", "criterion"], as_index=False)["score"].mean()
    crit = crit.merge(items[["criterion", "principle", "sub_indicator"]], on="criterion")
    return crit.groupby(["model", "dashboard", "principle", "sub_indicator"], as_index=False)["score"].mean()


def analyse_model(model, sub, crit_means, expert, ranks):
    global RNG
    RNG = np.random.default_rng(SEED)
    out = {"model": model}
    paired = expert.merge(sub[sub["model"] == model].drop(columns="model"), on=["dashboard", "sub_indicator"]).rename(
        columns={"expert_1to10": "expert", "score": "model"})
    paired = paired[["dashboard", "principle", "sub_indicator", "expert", "model"]]

    # 1. Dashboard ranking (mean of all 45 criteria, as in the manuscript)
    if model == TABLE4_GPT4O:  # no criterion-level data; use the ranking printed in Table 3
        overall = -pd.Series(TABLE3_GPT4O_RANKS, dtype=float)
    else:
        overall = crit_means[crit_means["model"] == model].groupby("dashboard")["score"].mean()
    rank_df = ranks.set_index("dashboard").join(overall.rename("overall_mean"))
    rank_df["model_rank"] = rank_df["overall_mean"].rank(ascending=False, method="average")
    rho, p, lo, hi = spearman_exact(-rank_df["expert_rank_2022"], rank_df["overall_mean"])
    out["ranking"] = {"rho": rho, "p_exact": p, "ci_low": lo, "ci_high": hi,
                      "table": rank_df.reset_index().to_dict("records")}

    # 2. Per sub-indicator Spearman
    rows = []
    for s, g in paired.groupby("sub_indicator", sort=False):
        r, pv, l, h = spearman_exact(g["expert"], g["model"])
        e = error_metrics(g["expert"], g["model"])
        rows.append({"sub_indicator": s, "principle": g["principle"].iloc[0], "rho": r, "p_exact": pv,
                     "ci_low": l, "ci_high": h, "bias": e["bias"], "mae": e["mae"]})
    per_sub = pd.DataFrame(rows)
    per_sub["p_holm"] = holm(per_sub["p_exact"])
    out["per_subindicator"] = per_sub

    # 3. Pooled agreement
    def pooled(df):
        e = error_metrics(df["expert"], df["model"])
        e["ccc"] = lins_ccc(df["expert"], df["model"])
        e["spearman"] = stats.spearmanr(df["expert"], df["model"])[0]
        return e
    point = pooled(paired)
    lo_b, hi_b = cluster_bootstrap(paired, pooled)
    icc_a, icc_c = icc_pair(paired, "expert", "model", ["dashboard", "sub_indicator"])
    alpha = krippendorff.alpha(reliability_data=paired[["expert", "model"]].T.values, level_of_measurement="interval")
    out["pooled"] = {**point, **{f"{k}_ci_low": v for k, v in lo_b.items()}, **{f"{k}_ci_high": v for k, v in hi_b.items()},
                     "icc_a1": icc_a, "icc_c1": icc_c, "krippendorff_alpha_interval": alpha, "n_pairs": len(paired)}

    # 4. Bland-Altman
    out["bland_altman"] = bland_altman_repeated(paired)

    # 5. Scale-free comparison (z-scores across the 91 pairs, each rater separately)
    z = paired.assign(expert=stats.zscore(paired["expert"], ddof=1), model=stats.zscore(paired["model"], ddof=1))
    out["zscore"] = {k: v for k, v in error_metrics(z["expert"], z["model"]).items() if k in ("mae", "rmse", "sd_diff")}

    # 6. Reviewer 2 baselines and permutation tests
    base = {}
    sub_mean = paired.groupby("sub_indicator")["expert"].transform("mean")
    sub_sum = paired.groupby("sub_indicator")["expert"].transform("sum")
    lodo = (sub_sum - paired["expert"]) / (paired.groupby("sub_indicator")["expert"].transform("count") - 1)
    for name, pred in {
        "expert_grand_mean": np.full(len(paired), paired["expert"].mean()),
        "expert_grand_median": np.full(len(paired), paired["expert"].median()),
        "expert_subindicator_mean": sub_mean,
        "expert_subindicator_mean_leave_one_dashboard_out": lodo,
    }.items():
        e = error_metrics(paired["expert"], pred)
        base[name] = {"mae": e["mae"], "rmse": e["rmse"], "sd_diff": e["sd_diff"]}
    out["baselines"] = base

    obs_mae = point["mae"]
    obs_mae_bc = point["mae_bias_corrected"]
    wide_m = paired.pivot(index="sub_indicator", columns="dashboard", values="model")
    wide_e = paired.pivot(index="sub_indicator", columns="dashboard", values="expert")[wide_m.columns]
    em, mm = wide_e.values, wide_m.values

    def mean_rho(m):
        return np.nanmean([stats.spearmanr(em[i], m[i])[0] for i in range(em.shape[0])])
    obs_rho = mean_rho(mm)
    joint_mae, joint_bc, joint_rho = [], [], []
    for perm in itertools.permutations(range(mm.shape[1])):
        m = mm[:, perm]
        d = m - em
        joint_mae.append(np.abs(d).mean())
        joint_bc.append(np.abs(d - d.mean()).mean())
        joint_rho.append(mean_rho(m))
    within_mae, within_rho = [], []
    for _ in range(N_PERM):
        m = np.array([RNG.permutation(row) for row in mm])
        within_mae.append(np.abs(m - em).mean())
        within_rho.append(mean_rho(m))
    out["permutation"] = {
        "observed_mae": obs_mae, "observed_mean_subindicator_rho": obs_rho,
        "joint_dashboard_perm_p_mae": float(np.mean(np.array(joint_mae) <= obs_mae + 1e-12)),
        "joint_dashboard_perm_p_mae_bias_corrected": float(np.mean(np.array(joint_bc) <= obs_mae_bc + 1e-12)),
        "joint_dashboard_perm_p_rho": float(np.mean(np.array(joint_rho) >= obs_rho - 1e-12)),
        "joint_dashboard_perm_mae_median": float(np.median(joint_mae)),
        "within_subindicator_perm_p_mae": float(np.mean(np.array(within_mae) <= obs_mae + 1e-12)),
        "within_subindicator_perm_p_rho": float(np.mean(np.array(within_rho) >= obs_rho - 1e-12)),
        "n_joint_permutations": len(joint_mae), "n_within_permutations": N_PERM,
    }
    return out, paired


def run_consistency(scores, model, ranks):
    global RNG
    RNG = np.random.default_rng(SEED)
    s = scores[scores["model"] == model]
    n_runs = s["run"].nunique()
    if n_runs < 2:
        return None
    per_run = s.groupby(["dashboard", "run"])["score"].mean().unstack()
    expert = ranks.set_index("dashboard")["expert_rank_2022"]
    summary = pd.DataFrame({"mean": per_run.mean(1), "sd": per_run.std(1, ddof=1),
                            "min": per_run.min(1), "max": per_run.max(1)})
    long = s.assign(target=s["dashboard"] + "|" + s["criterion"].astype(str))
    # a dashboard that failed validation in some run is dropped from the ICC (pingouin needs balanced data)
    icc = pg.intraclass_corr(long, targets="target", raters="run", ratings="score", nan_policy="omit").set_index("Type")
    wide = long.pivot(index="target", columns="run", values="score")
    alpha = krippendorff.alpha(reliability_data=wide.T.values, level_of_measurement="ordinal")
    within_sd = wide.std(1, ddof=1)
    return {
        "n_runs": n_runs, "per_dashboard": summary.reset_index(),
        "icc_2_1": icc.loc["ICC(A,1)", "ICC"], "icc_2_1_ci": [float(x) for x in icc.loc["ICC(A,1)", "CI95"]],
        "icc_2_k": icc.loc["ICC(A,k)", "ICC"], "icc_2_k_ci": [float(x) for x in icc.loc["ICC(A,k)", "CI95"]],
        "krippendorff_alpha_ordinal": alpha,
        "share_criteria_identical_all_runs": float((wide.nunique(1) == 1).mean()),
        "mean_within_criterion_sd": within_sd.mean(),
        "rank_stability": per_run.rank(ascending=False).agg(["min", "max"], axis=1).reset_index().to_dict("records"),
        "per_run_ranking_rho": [float(stats.spearmanr(per_run.loc[expert.index, r], -expert)[0]) for r in per_run.columns],
    }


def inter_model(scores, a, b):
    ca = scores[scores["model"] == a].groupby(["dashboard", "criterion"])["score"].mean()
    cb = scores[scores["model"] == b].groupby(["dashboard", "criterion"])["score"].mean()
    j = pd.concat([ca.rename("a"), cb.rename("b")], axis=1).dropna().reset_index()
    icc_a, icc_c = icc_pair(j, "a", "b", ["dashboard", "criterion"])
    # kappa on integer scores: first run of each model
    ra = scores[(scores["model"] == a) & (scores["run"] == scores[scores["model"] == a]["run"].min())]
    rb = scores[(scores["model"] == b) & (scores["run"] == scores[scores["model"] == b]["run"].min())]
    k = ra.merge(rb, on=["dashboard", "criterion"]).dropna(subset=["score_x", "score_y"])  # GPT-4o N/A criteria
    return {"model_a": a, "model_b": b, "n": len(j), "spearman": stats.spearmanr(j["a"], j["b"])[0],
            "mean_diff_b_minus_a": (j["b"] - j["a"]).mean(), "icc_a1": icc_a, "icc_c1": icc_c,
            "weighted_kappa_quadratic_run1": weighted_kappa(k["score_x"], k["score_y"])}


def distribution(scores, model):
    s = scores[scores["model"] == model]
    out = {"min": int(s["score"].min()), "max": int(s["score"].max()),
           "share_ge_6": float((s["score"] >= 6).mean()), "share_ge_8": float((s["score"] >= 8).mean()),
           "criterion_45_scores": s[s["criterion"] == 45]["score"].tolist(),
           "criterion_33_scores": s[s["criterion"] == 33]["score"].tolist()}
    if s["assessable"].notna().any():
        out["share_not_assessable"] = float((s["assessable"] == 0).mean())
        out["mean_score_assessable"] = s.loc[s["assessable"] == 1, "score"].mean()
        out["mean_score_not_assessable"] = s.loc[s["assessable"] == 0, "score"].mean()
        out["not_assessable_by_criterion"] = (s.assign(na=s["assessable"] == 0).groupby("criterion")["na"].mean()
                                              .loc[lambda x: x > 0.5].round(2).to_dict())
    return out


def check_published_table4(sub, expert):
    """Compare GPT-4o sub-indicator means recomputed from the published single-run files with Table 4."""
    g = sub[sub["model"] == PUBLISHED_GPT4O].merge(expert, on=["dashboard", "sub_indicator"])
    g["abs_diff_vs_table4"] = (g["score"] - g["gpt4o_published_table4"]).abs()
    return g[["dashboard", "sub_indicator", "score", "gpt4o_published_table4", "abs_diff_vs_table4"]]


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results", "2_model_evaluations"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "results", "3_analysis"))
    parser.add_argument("--extra-model-dirs", nargs="*", default=[],
                        help="additional <model>/ folders (with run_<k>/ inside) to analyse, e.g. sensitivity conditions")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    items = load_items()
    expert = load_expert(os.path.join(HERE, "benchmark", "expert_2022_subindicator_scores.csv"))
    ranks = pd.read_csv(os.path.join(HERE, "benchmark", "expert_2022_rankings.csv"))
    scores = load_model_scores(args.results_dir, args.extra_model_dirs)
    scores.to_csv(os.path.join(args.out_dir, "criterion_scores_long.csv"), index=False)
    sub = subindicator_means(scores, items)
    table4 = expert.merge(items[["sub_indicator", "principle"]].drop_duplicates(), on="sub_indicator")
    sub = pd.concat([sub, table4.assign(model=TABLE4_GPT4O, score=table4["gpt4o_published_table4"])[
        ["model", "dashboard", "principle", "sub_indicator", "score"]]], ignore_index=True)
    crit_means = scores.groupby(["model", "dashboard", "criterion"], as_index=False)["score"].mean()
    models = [TABLE4_GPT4O, PUBLISHED_GPT4O] + sorted(set(scores["model"]) - {PUBLISHED_GPT4O}, key=str.lower)

    summary = {"models": models, "per_model": {}, "consistency": {}, "distribution": {}, "inter_model": []}
    all_paired, all_sub = [], []
    for model in models:
        res, paired = analyse_model(model, sub, crit_means, expert, ranks)
        res["per_subindicator"].assign(model=model).pipe(all_sub.append)
        all_paired.append(paired.assign(model_name=model))
        summary["per_model"][model] = {k: v for k, v in res.items() if k != "per_subindicator"}
        if model == TABLE4_GPT4O:
            continue
        summary["distribution"][model] = distribution(scores, model)
        cons = run_consistency(scores, model, ranks)
        if cons:
            cons["per_dashboard"].assign(model=model).to_csv(
                os.path.join(args.out_dir, f"run_consistency_{model.replace(' ', '_')}.csv"), index=False)
            summary["consistency"][model] = {k: v for k, v in cons.items() if k != "per_dashboard"}
            summary["consistency"][model]["per_dashboard"] = cons["per_dashboard"].to_dict("records")
    for a, b in itertools.combinations(models[1:], 2):
        summary["inter_model"].append(inter_model(scores, a, b))

    pd.concat(all_sub).to_csv(os.path.join(args.out_dir, "subindicator_spearman.csv"), index=False)
    pd.concat(all_paired).to_csv(os.path.join(args.out_dir, "paired_subindicator_scores.csv"), index=False)
    check_published_table4(sub, expert).to_csv(os.path.join(args.out_dir, "check_published_gpt4o_vs_table4.csv"), index=False)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    write_report(summary, pd.concat(all_sub), check_published_table4(sub, expert), args.out_dir)
    write_manuscript_tables(summary, pd.concat(all_paired), pd.concat(all_sub), scores, items, args.out_dir)
    print(f"Wrote analysis for {len(models)} model(s) to {args.out_dir}")


def write_manuscript_tables(summary, paired, per_sub, scores, items, out_dir):
    """Wide tables laid out like manuscript Tables 3 and 4 and appendix Table A2.
    Written at full precision: rounding here and again when formatting caused double-rounding errors."""
    # Table 3: dashboard ranks (and overall mean score) per model
    rows = []
    for m, r in summary["per_model"].items():
        for t in r["ranking"]["table"]:
            rows.append({"dashboard": t["dashboard"], "expert_rank_2022": t["expert_rank_2022"], "model": m,
                         "model_rank": t["model_rank"],
                         "overall_mean": np.nan if m == TABLE4_GPT4O else t["overall_mean"]})
    t3 = pd.DataFrame(rows).pivot(index=["dashboard", "expert_rank_2022"], columns="model",
                                  values=["model_rank", "overall_mean"])
    t3.columns = [f"{m} {v}" for v, m in t3.columns]
    t3 = t3.reset_index().sort_values("expert_rank_2022")
    t3.insert(1, "dashboard_label", t3["dashboard"].map(DASHBOARD_LABELS))
    t3.to_csv(os.path.join(out_dir, "table3_rankings.csv"), index=False)

    # Table 4: expert (1-5 and rescaled 1-10) vs each model per dashboard x sub-indicator, point difference and %POMP
    wide = paired.pivot_table(index=["principle", "sub_indicator", "dashboard"], columns="model_name", values="model")
    exp = paired.drop_duplicates(["sub_indicator", "dashboard"]).set_index(["principle", "sub_indicator", "dashboard"])["expert"]
    t4 = pd.DataFrame({"expert_1to5": (exp - 1) * 4 / 9 + 1, "expert_1to10": exp})
    for m in summary["per_model"]:
        t4[f"{m} score"] = wide[m]
        t4[f"{m} diff"] = wide[m] - exp
        t4[f"{m} %POMP"] = 100 * (wide[m] - exp) / 9
        t4[f"{m} %diff"] = 100 * (wide[m] - exp) / exp
    order = {s: i for i, s in enumerate(items["sub_indicator"].drop_duplicates())}
    dash_order = {t["dashboard"]: t["expert_rank_2022"] for t in summary["per_model"][TABLE4_GPT4O]["ranking"]["table"]}
    t4 = t4.reset_index()
    t4["dashboard_label"] = t4["dashboard"].map(DASHBOARD_LABELS)
    t4 = t4.sort_values(["sub_indicator", "dashboard"], key=lambda c: c.map(order) if c.name == "sub_indicator" else c.map(dash_order))
    rho = per_sub.pivot_table(index="sub_indicator", columns="model", values=["rho", "p_exact", "p_holm", "bias", "mae"])
    rho.columns = [f"{m} {v}" for v, m in rho.columns]
    t4.to_csv(os.path.join(out_dir, "table4_subindicators.csv"), index=False)
    rho.loc[[s for s in order if s in rho.index]].to_csv(os.path.join(out_dir, "table4_subindicator_rho.csv"))

    # Table A2: criterion scores per dashboard and model (mean and SD over runs)
    agg = scores.groupby(["model", "dashboard", "criterion"])["score"].agg(["mean", "std", "count"]).reset_index()
    a2 = agg.pivot(index=["dashboard", "criterion"], columns="model", values=["mean", "std"])
    a2.columns = [f"{m} {v}" for v, m in a2.columns]
    a2 = a2.reset_index().merge(items[["criterion", "principle", "indicator", "sub_indicator"]], on="criterion")
    a2.insert(1, "dashboard_label", a2["dashboard"].map(DASHBOARD_LABELS))
    a2.to_csv(os.path.join(out_dir, "tableA2_criterion_scores.csv"), index=False)


def write_report(summary, per_sub, table4_check, out_dir):
    f2 = lambda x: f"{x:.2f}"
    lines = ["# Multi-LLM agreement with 2022 expert evaluations", "",
             "Expert scores (2022, 1-5 Likert) are rescaled linearly to the 1-10 model scale: "
             "X10 = 1 + (X5 - 1) * 9 / 4 (1->1, 2->3.25, 3->5.5, 4->7.75, 5->10). "
             "Rank statistics do not depend on the rescaling; bias, MAE, RMSE, CCC, ICC, alpha, "
             "Bland-Altman limits, and baselines do.", ""]
    lines += ["## Overview", "",
              "| Model | Ranking rho [95% CI], exact p | Bias | MAE [95% CI] | RMSE | CCC | ICC(A,1) | Kripp. alpha | LoA (repeated-measures) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for m, r in summary["per_model"].items():
        rk, po, ba = r["ranking"], r["pooled"], r["bland_altman"]
        lines.append(f"| {m} | {f2(rk['rho'])} [{f2(rk['ci_low'])}, {f2(rk['ci_high'])}], p={rk['p_exact']:.3f} | "
                     f"{f2(po['bias'])} | {f2(po['mae'])} [{f2(po['mae_ci_low'])}, {f2(po['mae_ci_high'])}] | {f2(po['rmse'])} | "
                     f"{f2(po['ccc'])} | {f2(po['icc_a1'])} | {f2(po['krippendorff_alpha_interval'])} | "
                     f"{f2(ba['loa_repeated_low'])} to {f2(ba['loa_repeated_high'])} |")
    lines += ["", "## Reviewer 2: constant-score baselines and permutation tests", ""]
    for m, r in summary["per_model"].items():
        b, p, po = r["baselines"], r["permutation"], r["pooled"]
        lines += [f"**{m}** — model MAE {f2(po['mae'])}, RMSE {f2(po['rmse'])}, SD of differences {f2(po['sd_diff'])}; "
                  f"bias-corrected MAE {f2(po['mae_bias_corrected'])}", ""]
        lines += ["| Baseline | MAE | RMSE | SD diff |", "|---|---|---|---|"]
        lines += [f"| {k} | {f2(v['mae'])} | {f2(v['rmse'])} | {f2(v['sd_diff'])} |" for k, v in b.items()]
        lines += ["", f"Permutation tests: shuffling dashboards jointly (exact, {p['n_joint_permutations']} permutations) "
                      f"p(MAE)={p['joint_dashboard_perm_p_mae']:.3f}, p(bias-corrected MAE)={p['joint_dashboard_perm_p_mae_bias_corrected']:.3f}, "
                      f"p(mean sub-indicator rho)={p['joint_dashboard_perm_p_rho']:.3f}; shuffling within sub-indicator "
                      f"({p['n_within_permutations']} draws) p(MAE)={p['within_subindicator_perm_p_mae']:.3f}, "
                      f"p(rho)={p['within_subindicator_perm_p_rho']:.3f}.", ""]
    lines += ["## Bland-Altman", "", "| Model | Bias | Naive LoA | Repeated-measures LoA | Within RM LoA | Proportional-bias slope [95% CI], p (clustered) |",
              "|---|---|---|---|---|---|"]
    for m, r in summary["per_model"].items():
        ba = r["bland_altman"]
        lines.append(f"| {m} | {f2(ba['bias'])} | {f2(ba['loa_naive_low'])} to {f2(ba['loa_naive_high'])} | "
                     f"{f2(ba['loa_repeated_low'])} to {f2(ba['loa_repeated_high'])} | {ba['share_within_repeated_loa']:.0%} | "
                     f"{f2(ba['proportional_bias_slope'])} [{f2(ba['proportional_bias_ci_low'])}, {f2(ba['proportional_bias_ci_high'])}], "
                     f"p={ba['proportional_bias_p_clustered']:.3f} |")
    lines += ["", "## Scale-free (z-score) comparison", "", "| Model | MAE (z) | RMSE (z) |", "|---|---|---|"]
    lines += [f"| {m} | {f2(r['zscore']['mae'])} | {f2(r['zscore']['rmse'])} |" for m, r in summary["per_model"].items()]
    lines += ["", "## Sub-indicator Spearman correlations (n = 7 dashboards)", "",
              "| Model | Sub-indicator | rho [95% CI] | exact p | Holm p | bias |", "|---|---|---|---|---|---|"]
    for _, r in per_sub.iterrows():
        rho = "n/a" if np.isnan(r["rho"]) else f"{f2(r['rho'])} [{f2(r['ci_low'])}, {f2(r['ci_high'])}]"
        lines.append(f"| {r['model']} | {r['sub_indicator']} | {rho} | {r['p_exact']:.3f} | {r['p_holm']:.3f} | {f2(r['bias'])} |")
    if summary["consistency"]:
        lines += ["", "## Run-to-run consistency", ""]
        for m, c in summary["consistency"].items():
            lines += [f"**{m}** ({c['n_runs']} runs): ICC(2,1)={f2(c['icc_2_1'])} {c['icc_2_1_ci']}, "
                      f"ICC(2,k)={f2(c['icc_2_k'])}, Krippendorff alpha (ordinal)={f2(c['krippendorff_alpha_ordinal'])}, "
                      f"identical across all runs: {c['share_criteria_identical_all_runs']:.0%} of criteria, "
                      f"mean within-criterion SD={f2(c['mean_within_criterion_sd'])}, "
                      f"per-run ranking rho vs experts: {', '.join(f2(r) for r in c['per_run_ranking_rho'])}", "",
                      "| Dashboard | Mean | SD | Min | Max |", "|---|---|---|---|---|"]
            lines += [f"| {DASHBOARD_LABELS.get(d['dashboard'], d['dashboard'])} | {f2(d['mean'])} | {f2(d['sd'])} | "
                      f"{f2(d['min'])} | {f2(d['max'])} |" for d in c["per_dashboard"]]
    if summary["inter_model"]:
        lines += ["", "## Inter-model agreement (315 criterion-level scores)", "",
                  "| Models | Spearman | Mean diff (B-A) | ICC(A,1) | ICC(C,1) | Weighted kappa (run 1) |", "|---|---|---|---|---|---|"]
        lines += [f"| {r['model_a']} vs {r['model_b']} | {f2(r['spearman'])} | {f2(r['mean_diff_b_minus_a'])} | {f2(r['icc_a1'])} | "
                  f"{f2(r['icc_c1'])} | {f2(r['weighted_kappa_quadratic_run1'])} |" for r in summary["inter_model"]]
    lines += ["", "## Score distribution", ""]
    for m, d in summary["distribution"].items():
        extra = ""
        if "share_not_assessable" in d:
            extra = (f"; flagged not assessable from static inputs: {d['share_not_assessable']:.0%} "
                     f"(mean score {f2(d['mean_score_not_assessable'])} vs {f2(d['mean_score_assessable'])} when assessable); "
                     f"criteria flagged in >50% of evaluations: {d['not_assessable_by_criterion']}")
        lines.append(f"- **{m}**: range {d['min']}-{d['max']}, {d['share_ge_6']:.0%} of scores >= 6, {d['share_ge_8']:.0%} >= 8; "
                     f"criterion 45 (password protection) scores {d['criterion_45_scores']}{extra}")
    mismatch = table4_check[table4_check["abs_diff_vs_table4"] > 0.01]
    lines += ["", "## Check: published GPT-4o files vs manuscript Table 4", "",
              f"{len(table4_check) - len(mismatch)} of {len(table4_check)} sub-indicator values in Table 4 are reproduced exactly "
              f"by the single-run files in results/; {len(mismatch)} differ."]
    if len(mismatch):
        lines += ["", "| Dashboard | Sub-indicator | From files | Table 4 |", "|---|---|---|---|"]
        lines += [f"| {r.dashboard} | {r.sub_indicator} | {f2(r.score)} | {f2(r.gpt4o_published_table4)} |" for r in mismatch.itertuples()]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
