"""Render the analysis CSVs as paste-ready Markdown tables (manuscript Tables 3 and 4, Table S1, appendix Table A2).

Usage: python make_tables.py   (reads ../results/3_analysis, writes ../results/5_tables/tables.md)
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(HERE, "..", "results", "3_analysis")
OUT = os.path.join(HERE, "..", "results", "5_tables", "tables.md")

T4 = "gpt-4o-2024-11-20 (manuscript Table 4)"
ARCH = "gpt-4o-2024-11-20 (published)"
CL = "claude-opus-5-5"
QW = "Qwen4-35B-A3B-UD-Q4_K_XL"
SHORT = {  # names as printed in the manuscript's Table 4
    "dashboard_1_Foodsystem": "Food Systems",
    "dashboard_2_Fortification": "Global Fortification Data Exchange",
    "dashboard_3_FAO_consumption": "Global Individual Food consumption",
    "dashboard_5_hungermap": "Hunger Map",
    "dashboard_4_state_malnutrition": "Acute Malnutrition",
    "dashboard_6_landscape": "Landscape Information",
    "dashboard_7_target_tracking": "Global Target Tracking Tool",
}
INDICATOR = {  # sub-indicators that sit under a two-level indicator in Table 1
    "Transparency": "Data Quality", "Standardization": "Data Quality", "Granularity": "Data Quality",
    "Completeness": "Data Quality", "Readability": "Visualization Quality", "Interactivity": "Visualization Quality",
    "Conflicts of Interest": "Platform", "Responsible Conduct": "Platform",
}


def f(x, nd=2, sign=False):
    if pd.isna(x):
        return "—"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "−")


def pstr(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table3(lines):
    t = pd.read_csv(os.path.join(A, "table3_rankings.csv"))
    lines += ["## Table 3 (revised). Dashboard rankings: experts (2022) vs. each LLM", "",
              "| Dashboard | Experts (2022) | GPT-4o | Claude Opus 5.5 (mean score) | Qwen4-35B-A3B (mean score) |",
              "|---|---|---|---|---|"]
    for d in t.to_dict("records"):
        lines.append(f"| {d['dashboard_label']} | {d['expert_rank_2022']} | {d[T4 + ' model_rank']:.0f} | "
                     f"{d[CL + ' model_rank']:.0f} ({f(d[CL + ' overall_mean'])}) | "
                     f"{d[QW + ' model_rank']:.0f} ({f(d[QW + ' overall_mean'])}) |")
    lines += [""]


def table4(lines):
    t = pd.read_csv(os.path.join(A, "table4_subindicators.csv"))
    rho = pd.read_csv(os.path.join(A, "table4_subindicator_rho.csv")).set_index("sub_indicator")
    lines += ["## Table 4 (revised). Sub-indicator scores: experts (2022, rescaled to 1–10) vs. each LLM", "",
              "ρ = Spearman correlation with the experts across the 7 dashboards (exact permutation p in brackets). "
              "Expert scores: X10 = 1 + (X5 − 1) × 9/4.", "",
              "| Principle | Indicator | Sub-indicator | Dashboard | Experts (1–5) | Experts (1–10) | GPT-4o | Claude Opus 5.5 | Qwen4-35B-A3B |",
              "|---|---|---|---|---|---|---|---|---|"]
    last_p, last_s = None, None
    for r in t.itertuples(index=False):
        d = dict(zip(t.columns, r))
        s = d["sub_indicator"]
        if s != last_s:
            rr = rho.loc[s]
            head = (f"{s} (ρ: GPT-4o {f(rr[T4 + ' rho'])} [p={pstr(rr[T4 + ' p_exact'])}]; "
                    f"Claude {f(rr[CL + ' rho'])} [p={pstr(rr[CL + ' p_exact'])}]; "
                    f"Qwen {f(rr[QW + ' rho'])} [p={pstr(rr[QW + ' p_exact'])}])")
        else:
            head = ""
        ind = INDICATOR.get(s, "") if s != last_s else ""
        princ = d["principle"] if d["principle"] != last_p else ""
        lines.append(f"| {princ} | {ind} | {head} | {SHORT[d['dashboard']]} | {f(d['expert_1to5'])} | {f(d['expert_1to10'])} | "
                     f"{f(d[T4 + ' score'])} | {f(d[CL + ' score'])} | {f(d[QW + ' score'])} |")
        last_p, last_s = d["principle"], s
    lines += ["", "GPT-4o values are those printed in the submitted Table 4 (reported there as three-run means). "
              "Claude Opus 5.5 and Qwen4-35B-A3B: mean of five runs.", ""]

    lines += ["## Table S1 (new, supplement). Differences from experts: points and %POMP", "",
              "Point difference = model − expert (1–10 scale); %POMP = difference / 9 × 100 (percent of the 9-point scale span); "
              "relative % = difference / expert × 100.", "",
              "| Sub-indicator | Dashboard | GPT-4o pts | GPT-4o %POMP | GPT-4o rel. % | Claude pts | Claude %POMP | Claude rel. % | Qwen pts | Qwen %POMP | Qwen rel. % |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    last_s = None
    for r in t.itertuples(index=False):
        d = dict(zip(t.columns, r))
        s = d["sub_indicator"]
        cells = []
        for m in (T4, CL, QW):
            cells += [f(d[m + " diff"], sign=True), f(d[m + " %POMP"], 1, sign=True), f(d[m + " %diff"], 1, sign=True)]
        lines.append(f"| {s if s != last_s else ''} | {SHORT[d['dashboard']]} | " + " | ".join(cells) + " |")
        last_s = s
    lines += [""]

    lines += ["## Sub-indicator summary (for Results text)", "",
              "| Sub-indicator | GPT-4o ρ (p; Holm p) | GPT-4o mean diff | Claude ρ (p; Holm p) | Claude mean diff | Qwen ρ (p; Holm p) | Qwen mean diff |",
              "|---|---|---|---|---|---|---|"]
    for s, rr in rho.iterrows():
        cells = []
        for m in (T4, CL, QW):
            cells += [f"{f(rr[m + ' rho'])} ({pstr(rr[m + ' p_exact'])}; {pstr(rr[m + ' p_holm'])})", f(rr[m + " bias"], sign=True)]
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    lines += [""]


def table_a2(lines):
    a = pd.read_csv(os.path.join(A, "tableA2_criterion_scores.csv"))
    lines += ["## Table A2 (revised scores). Criterion scores per dashboard and model", "",
              "Add these score columns to Table A2 next to the existing GPT-4o score and justification. "
              "Claude Opus 5.5 and Qwen4-35B-A3B = mean (SD) over five runs. GPT-4o = archived run (N/A where GPT-4o returned no score).", ""]
    for db in SHORT:
        g = a[a["dashboard"] == db].sort_values("criterion")
        lines += [f"### {g['dashboard_label'].iloc[0]}", "",
                  "| # | Sub-indicator | GPT-4o | Claude Opus 5.5 | Qwen4-35B-A3B |", "|---|---|---|---|---|"]
        for r in g.itertuples(index=False):
            d = dict(zip(g.columns, r))
            gpt = "N/A" if pd.isna(d[ARCH + " mean"]) else f"{d[ARCH + ' mean']:.0f}"
            lines.append(f"| {d['criterion']} | {d['sub_indicator']} | {gpt} | {f(d[CL + ' mean'], 1)} ({f(d[CL + ' std'], 1)}) | "
                         f"{f(d[QW + ' mean'], 1)} ({f(d[QW + ' std'], 1)}) |")
        lines += [""]


def main():
    lines = ["# Manuscript and appendix tables (generated by code/make_tables.py)", "",
             "Source: results/3_analysis/*.csv (linear 1–5 → 1–10 rescaling of expert scores). "
             "Regenerate with `python make_tables.py` after re-running analysis_multi_llm.py.", ""]
    table3(lines)
    table4(lines)
    table_a2(lines)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
