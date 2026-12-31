"""Hypothesis tests on the active dataset: t, paired t, ANOVA, chi-square, F, non-parametric."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

import state

TESTS = [
    "Two-sample t-test (Welch)", "Paired t-test", "One-way ANOVA",
    "Chi-square test of independence", "Chi-square goodness of fit",
    "F-test for two variances", "Normality check (Shapiro-Wilk)",
    "Mann-Whitney U (non-parametric, 2 groups)", "Wilcoxon signed-rank (non-parametric, paired)",
    "Kruskal-Wallis (non-parametric, 3+ groups)",
    "Welch ANOVA (unequal variances, 3+ groups)",
    "Fisher's exact test (2x2 table)",
    "One-sample test (t-test and Wilcoxon)",
]


def two_sample(x, y, conf=0.95, equal_var=False):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        raise ValueError("Each group needs at least 2 observations.")
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    if vx == 0 and vy == 0:
        raise ValueError("Both groups have no variation (all values identical), so a t-test cannot be calculated.")
    diff = x.mean() - y.mean()
    pooled = np.sqrt(((nx - 1) * vx + (ny - 1) * vy) / (nx + ny - 2))
    if equal_var:
        se, df = pooled * np.sqrt(1 / nx + 1 / ny), nx + ny - 2
    else:
        se = np.sqrt(vx / nx + vy / ny)
        df = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    res = stats.ttest_ind(x, y, equal_var=equal_var)
    half = stats.t.ppf(1 - (1 - conf) / 2, df) * se
    return {"t": float(res.statistic), "p": float(res.pvalue), "df": float(df), "diff": float(diff),
            "ci": (float(diff - half), float(diff + half)), "d": float(diff / pooled),
            "means": (float(x.mean()), float(y.mean())), "sds": (float(np.sqrt(vx)), float(np.sqrt(vy)))}


def paired(x, y, conf=0.95):
    d = np.asarray(x, float) - np.asarray(y, float)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        raise ValueError("All the differences are identical (no variation), so a paired t-test cannot be calculated.")
    res = stats.ttest_rel(x, y)
    se = d.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(1 - (1 - conf) / 2, n - 1) * se
    return {"t": float(res.statistic), "p": float(res.pvalue), "df": n - 1, "mean_diff": float(d.mean()),
            "ci": (float(d.mean() - half), float(d.mean() + half)), "dz": float(d.mean() / d.std(ddof=1))}


def anova(groups):
    groups = [np.asarray(g, float) for g in groups]
    k, n = len(groups), sum(len(g) for g in groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    dfb, dfw = k - 1, n - k
    if dfb < 1 or dfw < 1:
        raise ValueError("ANOVA needs at least 2 groups and more observations than groups.")
    msb, msw = ssb / dfb, ssw / dfw
    if msw == 0:
        if msb == 0:
            raise ValueError("Every value is identical, so there is no variation to analyse.")
        f, p = float("inf"), 0.0   # groups differ but there is no spread inside any group
    else:
        f = msb / msw
        p = float(stats.f.sf(f, dfb, dfw))
    table = pd.DataFrame({"Source": ["Between groups", "Within groups", "Total"],
                          "SS": [ssb, ssw, ssb + ssw], "df": [dfb, dfw, n - 1],
                          "MS": [msb, msw, np.nan], "F": [f, np.nan, np.nan], "p-value": [p, np.nan, np.nan]})
    return {"F": float(f), "p": p, "table": table, "eta2": float(ssb / (ssb + ssw)) if ssb + ssw > 0 else 0.0, "dfb": dfb, "dfw": dfw}


def welch_anova(groups):
    """Welch's one-way ANOVA (does not assume equal variances). Returns F, df1, df2, p and group summaries."""
    groups = [np.asarray(g, float) for g in groups]
    k = len(groups)
    if k < 2:
        raise ValueError("Welch ANOVA needs at least 2 groups.")
    n = np.array([len(g) for g in groups], float)
    if (n < 2).any():
        raise ValueError("Every group needs at least 2 observations.")
    m = np.array([g.mean() for g in groups])
    v = np.array([g.var(ddof=1) for g in groups])
    if (v == 0).any():
        raise ValueError("At least one group has no variation (all values identical), so Welch ANOVA cannot be calculated.")
    w = n / v
    W = w.sum()
    mw = (w * m).sum() / W
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = (((1 - w / W) ** 2) / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    f = a / b
    df2 = (k ** 2 - 1) / (3 * lam)
    p = float(stats.f.sf(f, k - 1, df2))
    return {"F": float(f), "df1": k - 1, "df2": float(df2), "p": p, "means": m, "sds": np.sqrt(v), "n": n}


def games_howell(groups, names=None):
    """Games-Howell post-hoc comparisons (unequal variances and sizes). Returns a DataFrame."""
    groups = [np.asarray(g, float) for g in groups]
    k = len(groups)
    names = names or [str(i + 1) for i in range(k)]
    n = [len(g) for g in groups]
    m = [g.mean() for g in groups]
    v = [g.var(ddof=1) for g in groups]
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            se2 = v[i] / n[i] + v[j] / n[j]
            if se2 == 0:
                raise ValueError("Two groups have no variation, so Games-Howell cannot be calculated.")
            df = se2 ** 2 / ((v[i] / n[i]) ** 2 / (n[i] - 1) + (v[j] / n[j]) ** 2 / (n[j] - 1))
            diff = m[i] - m[j]
            q = abs(diff) / np.sqrt(se2 / 2)
            p = float(stats.studentized_range.sf(q, k, df))
            rows.append({"Group 1": names[i], "Group 2": names[j], "Mean difference": diff, "df": df, "p-value": min(p, 1.0)})
    return pd.DataFrame(rows)


def fisher_2x2(table):
    """Fisher's exact test on a 2x2 table (two-sided). Returns p, odds ratio and its 95% CI."""
    t = np.asarray(table, int)
    if t.shape != (2, 2) or (t < 0).any():
        raise ValueError("Fisher's exact test needs a 2 x 2 table of counts.")
    if t.sum() == 0 or (t.sum(axis=0) == 0).any() or (t.sum(axis=1) == 0).any():
        raise ValueError("A row or column of the table is empty, so the test cannot be calculated.")
    p = float(stats.fisher_exact(t, alternative="two-sided")[1])
    res = stats.contingency.odds_ratio(t)
    lo, hi = res.confidence_interval(0.95)
    return {"p": p, "odds_ratio": float(res.statistic), "ci": (float(lo), float(hi))}


def one_sample(x, mu, conf=0.95):
    """One-sample t-test and Wilcoxon signed-rank test against a hypothesized value mu."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        raise ValueError("Need at least 3 values.")
    if x.std(ddof=1) == 0:
        raise ValueError("All values are identical, so the test cannot be calculated.")
    res = stats.ttest_1samp(x, mu)
    se = x.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(1 - (1 - conf) / 2, n - 1) * se
    out = {"n": n, "mean": float(x.mean()), "t": float(res.statistic), "df": n - 1, "p": float(res.pvalue),
           "ci": (float(x.mean() - half), float(x.mean() + half)), "d": float((x.mean() - mu) / x.std(ddof=1)),
           "wilcoxon_p": None, "wilcoxon_stat": None, "zeros": int((x == mu).sum())}
    d = x - mu
    if (d != 0).sum() >= 1:
        try:
            w = stats.wilcoxon(d, zero_method="wilcox")
            out["wilcoxon_p"], out["wilcoxon_stat"] = float(w.pvalue), float(w.statistic)
        except ValueError:
            pass
    return out


def chi_square_independence(a, b):
    table = pd.crosstab(a, b)
    chi2, p, dof, expected = stats.chi2_contingency(table)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1))) if min(table.shape) > 1 else np.nan
    return {"chi2": float(chi2), "p": float(p), "df": int(dof), "table": table,
            "expected": pd.DataFrame(expected, index=table.index, columns=table.columns),
            "v": float(v), "low_expected": int((expected < 5).sum()), "cells": expected.size}


def chi_square_gof(observed, probs=None):
    observed = np.asarray(observed, float)
    probs = np.full(len(observed), 1 / len(observed)) if probs is None else np.asarray(probs, float) / np.sum(probs)
    expected = observed.sum() * probs
    res = stats.chisquare(observed, expected)
    return {"chi2": float(res.statistic), "p": float(res.pvalue), "df": len(observed) - 1,
            "expected": expected, "low_expected": int((expected < 5).sum())}


def f_test(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2 or x.var(ddof=1) == 0 or y.var(ddof=1) == 0:
        raise ValueError("Each group needs at least 2 values and some variation for an F-test.")
    f = x.var(ddof=1) / y.var(ddof=1)
    d1, d2 = len(x) - 1, len(y) - 1
    p = 2 * min(stats.f.cdf(f, d1, d2), stats.f.sf(f, d1, d2))
    return {"F": float(f), "p": float(min(p, 1.0)), "df": (d1, d2)}


def _two_groups(df, key):
    numeric = state.numeric_columns(df)
    groups = state.group_columns(df)
    if not numeric or not groups:
        st.warning("This test needs one numeric column and one grouping column (with 2 or more groups).")
        return None
    c1, c2 = st.columns(2)
    y = c1.selectbox("Numeric outcome", numeric, key=key + "y")
    options = [c for c in groups if c != y]
    if not options:
        st.warning("No separate grouping column is available. Add a category column (for example Section or Gender) to your data.")
        return None
    g = c2.selectbox("Grouping column", options, key=key + "g")
    levels = sorted(df[g].dropna().unique(), key=str)
    chosen = st.multiselect("Choose exactly two groups", levels, default=levels[:2], key=key + "l")
    if len(chosen) != 2:
        st.info("Select exactly two groups.")
        return None
    a = df.loc[df[g] == chosen[0], y].dropna()
    b = df.loc[df[g] == chosen[1], y].dropna()
    if len(a) < 2 or len(b) < 2:
        st.warning("Each group needs at least 2 observations.")
        return None
    fig = px.box(df[df[g].isin(chosen)], x=g, y=y, points="all")
    st.plotly_chart(fig, use_container_width=True)
    return chosen, a, b


def _paired_cols(df, key):
    numeric = state.numeric_columns(df)
    if len(numeric) < 2:
        st.warning("A paired test needs two numeric columns (for example before and after).")
        return None
    c1, c2 = st.columns(2)
    first = c1.selectbox("First measurement", numeric, key=key + "a")
    second = c2.selectbox("Second measurement", [c for c in numeric if c != first], key=key + "b")
    pair = df[[first, second]].dropna()
    if len(pair) < 3:
        st.warning("Need at least 3 complete pairs.")
        return None
    return first, second, pair


def _valid_vars(test, wanted, df):
    """Keep only wizard-chosen variables that the chosen test's selectors will actually offer."""
    numeric = state.numeric_columns(df)
    groups = state.group_columns(df)
    out = {}
    y = wanted.get("y")
    if y in numeric:
        out["y"] = y
    g = wanted.get("g")
    if g in groups and g != y:
        out["g"] = g
    if wanted.get("c") in numeric:
        out["c"] = wanted["c"]
    a, b = wanted.get("a"), wanted.get("b")
    if test.startswith("Paired") or test.startswith("Wilcoxon"):
        ok = a in numeric and b in numeric and a != b
    elif test.startswith("Fisher"):
        two = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
        ok = a in two and b in two and a != b
    else:
        cats = state.group_columns(df, 15)
        ok = a in cats and b in cats and a != b
    if ok:
        out["a"], out["b"] = a, b
    mu = wanted.get("mu")
    if isinstance(mu, (int, float)):
        out["mu"] = float(mu)
    return out


def _page():
    st.subheader("Hypothesis tests on your data")
    st.caption("Pick a test, choose columns, and read the result. Each test lists its assumptions.")
    df = state.need_data()
    if df is None:
        return
    with st.expander("Which test should I use?"):
        st.markdown(
            "- Compare **two group means** → Two-sample t-test (or Mann-Whitney if data are very skewed).\n"
            "- Compare **before and after on the same people** → Paired t-test (or Wilcoxon).\n"
            "- Compare **three or more group means** → One-way ANOVA, Welch ANOVA if the group spreads differ, or Kruskal-Wallis.\n"
            "- Compare **one mean with a known value** → One-sample test.\n"
            "- **Two categories, small counts** → Fisher's exact test.\n"
            "- Are **two categories related** (e.g. section and result)? → Chi-square test of independence.\n"
            "- Do category counts match **expected proportions**? → Chi-square goodness of fit.\n"
            "- Compare **two spreads** → F-test (sensitive to non-normal data).")
    pick = st.session_state.pop("_wizard_pick", None)
    if pick and pick.get("test") in TESTS:
        st.session_state["htests_test"] = pick["test"]
        for suffix, value in _valid_vars(pick["test"], pick.get("vars", {}), df).items():
            st.session_state[pick["test"][:6] + suffix] = value
        st.info("Opened from the Test Selector Wizard. Check the variables below, then read the result and its assumptions.")
    test = st.selectbox("Test", TESTS, key="htests_test")
    alpha = st.selectbox("Significance level (α)", [0.01, 0.05, 0.10], index=1)
    key = test[:6]

    if test.startswith("Two-sample"):
        out = _two_groups(df, key)
        if out:
            chosen, a, b = out
            r = two_sample(a, b, 1 - alpha)
            c1, c2, c3 = st.columns(3)
            c1.metric("t", f"{r['t']:.3f}"); c2.metric("df", f"{r['df']:.1f}"); c3.metric("p-value", state.fmt_p(r["p"]))
            st.write(f"Mean of {chosen[0]} = {r['means'][0]:.3f}, mean of {chosen[1]} = {r['means'][1]:.3f}. "
                     f"Difference = **{r['diff']:.3f}**, {int((1 - alpha) * 100)}% CI ({r['ci'][0]:.3f}, {r['ci'][1]:.3f}). "
                     f"Cohen's d = {r['d']:.2f}.")
            state.decision(r["p"], alpha)
            st.caption("H₀: the two population means are equal. Assumes independent groups; roughly normal data or large samples.")
    elif test.startswith("Paired"):
        out = _paired_cols(df, key)
        if out:
            a, b, pair = out
            r = paired(pair[a], pair[b], 1 - alpha)
            c1, c2, c3 = st.columns(3)
            c1.metric("t", f"{r['t']:.3f}"); c2.metric("df", r["df"]); c3.metric("p-value", state.fmt_p(r["p"]))
            st.write(f"Mean difference ({a} − {b}) = **{r['mean_diff']:.3f}**, {int((1 - alpha) * 100)}% CI ({r['ci'][0]:.3f}, {r['ci'][1]:.3f}).")
            state.decision(r["p"], alpha)
            st.caption("H₀: the mean difference is 0. Assumes the differences are roughly normal.")
    elif test.startswith("One-way ANOVA") or test.startswith("Kruskal"):
        numeric, groups = state.numeric_columns(df), state.group_columns(df)
        if not numeric or not groups:
            st.warning("Needs a numeric column and a grouping column with 2 or more groups.")
        else:
            c1, c2 = st.columns(2)
            y = c1.selectbox("Numeric outcome", numeric, key=key + "y")
            options = [c for c in groups if c != y]
            if not options:
                st.warning("No separate grouping column is available. Add a category column (for example Section or Gender) to your data.")
                return
            g = c2.selectbox("Grouping column", options, key=key + "g")
            data = {str(k): v[y].dropna().values for k, v in df.groupby(g) if v[y].notna().sum() >= 2}
            if len(data) < 2:
                st.warning("Need at least two groups with 2 or more observations.")
            else:
                st.plotly_chart(px.box(df, x=g, y=y, points="all"), use_container_width=True)
                if test.startswith("One-way"):
                    try:
                        r = anova(list(data.values()))
                    except ValueError as error:
                        st.warning(str(error))
                        return
                    c1, c2, c3 = st.columns(3)
                    c1.metric("F", f"{r['F']:.3f}"); c2.metric("p-value", state.fmt_p(r["p"])); c3.metric("η² (effect size)", f"{r['eta2']:.3f}")
                    st.dataframe(r["table"].round(4), use_container_width=True, hide_index=True)
                    state.decision(r["p"], alpha)
                    lev = stats.levene(*data.values())
                    st.caption(f"Levene test for equal variances: p = {lev.pvalue:.4f}. If this is small, consider Kruskal-Wallis. "
                               "H₀: all group means are equal. Assumes independent groups and roughly normal residuals.")
                    if r["p"] <= alpha and len(data) > 2:
                        try:
                            tk = stats.tukey_hsd(*data.values())
                            names = list(data)
                            rows = [(names[i], names[j], tk.statistic[i][j], tk.pvalue[i][j])
                                    for i in range(len(names)) for j in range(i + 1, len(names))]
                            st.write("Tukey post-hoc comparisons (which groups differ):")
                            st.dataframe(pd.DataFrame(rows, columns=["Group 1", "Group 2", "Mean difference", "p-value"]).round(4),
                                         use_container_width=True, hide_index=True)
                        except Exception:
                            pass
                else:
                    res = stats.kruskal(*data.values())
                    c1, c2 = st.columns(2)
                    c1.metric("H statistic", f"{res.statistic:.3f}"); c2.metric("p-value", state.fmt_p(res.pvalue))
                    state.decision(res.pvalue, alpha)
                    st.caption("H₀: the groups come from the same distribution. Does not assume normality.")
    elif test.startswith("Chi-square test"):
        cats = state.group_columns(df, 15)
        if len(cats) < 2:
            st.warning("Needs two categorical columns (each with 2 to 15 categories).")
        else:
            c1, c2 = st.columns(2)
            a = c1.selectbox("First category column", cats, key=key + "a")
            b = c2.selectbox("Second category column", [c for c in cats if c != a], key=key + "b")
            r = chi_square_independence(df[a], df[b])
            c1, c2, c3 = st.columns(3)
            c1.metric("χ²", f"{r['chi2']:.3f}"); c2.metric("df", r["df"]); c3.metric("p-value", state.fmt_p(r["p"]))
            st.write("Observed counts:"); st.dataframe(r["table"], use_container_width=True)
            st.write("Expected counts if the columns were unrelated:"); st.dataframe(r["expected"].round(2), use_container_width=True)
            st.write(f"Cramér's V (strength of association, 0 to 1) = **{r['v']:.3f}**.")
            if r["low_expected"]:
                st.warning(f"{r['low_expected']} of {r['cells']} expected counts are below 5, so this test may be unreliable.")
            state.decision(r["p"], alpha)
            st.caption("H₀: the two categorical variables are independent.")
    elif test.startswith("Chi-square goodness"):
        cats = state.group_columns(df, 20)
        if not cats:
            st.warning("Needs a categorical column with 2 to 20 categories.")
        else:
            col = st.selectbox("Category column", cats, key=key + "c")
            counts = df[col].dropna().astype(str).value_counts().sort_index()
            mode = st.radio("Expected proportions", ["Equal for all categories", "I will type them"], horizontal=True)
            probs = None
            if mode.startswith("I will"):
                text = st.text_input(f"Proportions in this order: {', '.join(counts.index)}", ", ".join(["1"] * len(counts)))
                try:
                    probs = [float(t) for t in text.replace(",", " ").split()]
                    if len(probs) != len(counts) or min(probs) <= 0:
                        raise ValueError
                except ValueError:
                    st.warning("Type one positive number for each category.")
                    return
            r = chi_square_gof(counts.values, probs)
            c1, c2, c3 = st.columns(3)
            c1.metric("χ²", f"{r['chi2']:.3f}"); c2.metric("df", r["df"]); c3.metric("p-value", state.fmt_p(r["p"]))
            st.dataframe(pd.DataFrame({"Observed": counts.values, "Expected": r["expected"].round(2)}, index=counts.index), use_container_width=True)
            if r["low_expected"]:
                st.warning("Some expected counts are below 5, so the test may be unreliable.")
            state.decision(r["p"], alpha)
            st.caption("H₀: the category proportions match the expected proportions.")
    elif test.startswith("F-test"):
        out = _two_groups(df, key)
        if out:
            chosen, a, b = out
            r = f_test(a, b)
            c1, c2 = st.columns(2)
            c1.metric("F = s₁² / s₂²", f"{r['F']:.3f}"); c2.metric("p-value (two-sided)", state.fmt_p(r["p"]))
            st.write(f"Variance of {chosen[0]} = {a.var(ddof=1):.3f}; variance of {chosen[1]} = {b.var(ddof=1):.3f}; df = {r['df']}.")
            state.decision(r["p"], alpha)
            st.caption("H₀: the two population variances are equal. This test is sensitive to non-normal data.")
    elif test.startswith("Normality"):
        numeric = state.numeric_columns(df)
        if not numeric:
            st.warning("Needs a numeric column.")
        else:
            col = st.selectbox("Numeric column", numeric, key=key + "c")
            x = df[col].dropna()
            if len(x) < 3 or len(x) > 5000:
                st.warning("Shapiro-Wilk needs between 3 and 5000 observations.")
            else:
                res = stats.shapiro(x)
                c1, c2 = st.columns(2)
                c1.metric("W", f"{res.statistic:.4f}"); c2.metric("p-value", state.fmt_p(res.pvalue))
                osm, osr = stats.probplot(x, dist="norm", fit=False)
                fig = px.scatter(x=osm, y=osr, labels={"x": "Theoretical quantiles", "y": "Sample values"}, title="Normal Q-Q plot")
                lo, hi = float(np.min(osm)), float(np.max(osm))
                fig.add_shape(type="line", x0=lo, x1=hi, y0=x.mean() + lo * x.std(), y1=x.mean() + hi * x.std(), line_dash="dash")
                st.plotly_chart(fig, use_container_width=True)
                state.decision(res.pvalue, alpha)
                st.caption("H₀: the data come from a normal distribution. Points near the dashed line suggest normality. With big samples, tiny departures give small p-values.")
    elif test.startswith("Mann-Whitney"):
        out = _two_groups(df, key)
        if out:
            chosen, a, b = out
            res = stats.mannwhitneyu(a, b, alternative="two-sided")
            c1, c2 = st.columns(2)
            c1.metric("U", f"{res.statistic:.1f}"); c2.metric("p-value", state.fmt_p(res.pvalue))
            state.decision(res.pvalue, alpha)
            prob = float(res.statistic) / (len(a) * len(b))
            st.write(f"Probability that a random value from **{chosen[0]}** is larger than one from **{chosen[1]}** "
                     f"(ties count half) = **{prob:.3f}**. A value of 0.5 means no tendency either way.")
            st.caption("H₀: the two groups have the same distribution. Does not assume normality. "
                       "This test compares ranks. It is a comparison of medians only if both groups have the same shape and spread.")
    elif test.startswith("Welch ANOVA"):
        numeric, groups = state.numeric_columns(df), state.group_columns(df)
        if not numeric or not groups:
            st.warning("Needs a numeric column and a grouping column with 3 or more groups.")
        else:
            c1, c2 = st.columns(2)
            y = c1.selectbox("Numeric outcome", numeric, key=key + "y")
            options = [c for c in groups if c != y]
            if not options:
                st.warning("No separate grouping column is available.")
                return
            g = c2.selectbox("Grouping column", options, key=key + "g")
            data = {str(k): v[y].dropna().values for k, v in df.groupby(g) if v[y].notna().sum() >= 2}
            if len(data) < 3:
                st.warning("Welch ANOVA is for 3 or more groups with 2 or more observations each. For 2 groups use the Welch two-sample t-test.")
            else:
                st.plotly_chart(px.box(df, x=g, y=y, points="all"), use_container_width=True)
                try:
                    r = welch_anova(list(data.values()))
                except ValueError as error:
                    st.warning(str(error))
                    return
                c1, c2, c3 = st.columns(3)
                c1.metric("Welch F", f"{r['F']:.3f}"); c2.metric("df", f"{r['df1']}, {r['df2']:.1f}"); c3.metric("p-value", state.fmt_p(r["p"]))
                st.dataframe(pd.DataFrame({"Group": list(data), "n": r["n"].astype(int), "Mean": r["means"].round(3), "SD": r["sds"].round(3)}),
                             use_container_width=True, hide_index=True)
                state.decision(r["p"], alpha)
                if r["p"] <= alpha:
                    try:
                        gh = games_howell(list(data.values()), list(data))
                        st.write("Games-Howell post-hoc comparisons (valid when variances are unequal):")
                        st.dataframe(gh.round(4), use_container_width=True, hide_index=True)
                    except ValueError as error:
                        st.warning(str(error))
                st.caption("H₀: all group means are equal. Does not assume equal variances. Assumes independent groups and roughly normal data or large samples.")
    elif test.startswith("Fisher"):
        cats = [c for c in df.columns if df[c].nunique(dropna=True) == 2]
        if len(cats) < 2:
            st.warning("Fisher's exact test needs two columns that each have exactly 2 categories (for example Gender and Pass/Fail).")
        else:
            c1, c2 = st.columns(2)
            a = c1.selectbox("Row variable (2 categories)", cats, key=key + "a")
            b = c2.selectbox("Column variable (2 categories)", [c for c in cats if c != a], key=key + "b")
            table = pd.crosstab(df[a], df[b])
            if table.shape != (2, 2):
                st.warning("After removing missing values, one of the columns has fewer than 2 categories.")
                return
            st.write("Observed counts:")
            st.dataframe(table, use_container_width=True)
            try:
                r = fisher_2x2(table.values)
            except ValueError as error:
                st.warning(str(error))
                return
            c1, c2 = st.columns(2)
            c1.metric("p-value (two-sided)", state.fmt_p(r["p"])); c2.metric("Odds ratio (conditional estimate)", f"{r['odds_ratio']:.3f}")
            st.write(f"95% confidence interval for the odds ratio: ({r['ci'][0]:.3f}, {r['ci'][1]:.3f}).")
            state.decision(r["p"], alpha)
            st.caption("H₀: the two variables are independent (odds ratio = 1). Exact test, so it is valid for small counts. "
                       "Assumes each person is counted once.")
    elif test.startswith("One-sample"):
        numeric = state.numeric_columns(df)
        if not numeric:
            st.warning("Needs a numeric column.")
        else:
            c1, c2 = st.columns(2)
            col = c1.selectbox("Numeric column", numeric, key=key + "c")
            x = df[col].dropna()
            mu = c2.number_input("Hypothesized mean (the value to compare with)", value=float(round(x.mean(), 2)) if len(x) else 0.0,
                                 key=key + "mu", help="For example 50 if you ask: is the average mark 50?")
            try:
                r = one_sample(x, mu, 1 - alpha)
            except ValueError as error:
                st.warning(str(error))
                return
            st.write(f"n = {r['n']}, sample mean = **{r['mean']:.3f}**, hypothesized mean = **{mu:g}**.")
            t1, t2 = st.tabs(["One-sample t-test", "Wilcoxon signed-rank"])
            with t1:
                c1, c2, c3 = st.columns(3)
                c1.metric("t", f"{r['t']:.3f}"); c2.metric("df", r["df"]); c3.metric("p-value", state.fmt_p(r["p"]))
                st.write(f"{int((1 - alpha) * 100)}% CI for the mean: ({r['ci'][0]:.3f}, {r['ci'][1]:.3f}). Cohen's d = {r['d']:.2f}.")
                state.decision(r["p"], alpha)
                st.caption("H₀: the population mean equals the hypothesized value. Assumes independent values and roughly normal data or a large sample.")
            with t2:
                if r["wilcoxon_p"] is None:
                    st.warning("Every value equals the hypothesized value, so the Wilcoxon test cannot be calculated.")
                else:
                    c1, c2 = st.columns(2)
                    c1.metric("W", f"{r['wilcoxon_stat']:.1f}"); c2.metric("p-value", state.fmt_p(r["wilcoxon_p"]))
                    state.decision(r["wilcoxon_p"], alpha)
                    if r["zeros"]:
                        st.caption(f"{r['zeros']} value(s) equal the hypothesized value and were left out of this test.")
                    st.caption("H₀: the values are symmetric around the hypothesized value. Does not assume normality, "
                               "but assumes a roughly symmetric distribution, so it is a test of the median only when the data are symmetric.")
    else:
        out = _paired_cols(df, key)
        if out:
            a, b, pair = out
            try:
                res = stats.wilcoxon(pair[a], pair[b])
                c1, c2 = st.columns(2)
                c1.metric("W", f"{res.statistic:.1f}"); c2.metric("p-value", state.fmt_p(res.pvalue))
                state.decision(res.pvalue, alpha)
                st.caption("H₀: the median difference is 0. Does not assume normality.")
            except ValueError as e:
                st.warning(f"Could not run the test: {e}")


def page():
    try:
        _page()
    except ValueError as error:
        st.warning(str(error))
