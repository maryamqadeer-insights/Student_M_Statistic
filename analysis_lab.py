"""Analysis Lab: Smart Data Check, Test Selector Wizard and Assumption Checker.

These pages only READ the active dataset (state.get_dataset). They never change existing
modules. The only change to data happens when the user presses an explicit "apply" button
in the Data Check page, and then the cleaned copy is saved as a new active dataset.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats

import state
import workspace as W
import workspace_ui

PAGES = {}   # filled by app.main so the wizard can open pages


# ------------------------------------------------------------------ language helpers
def _mode():
    """Return (advanced, roman_urdu) from the two small controls at the top of each page."""
    c1, c2 = st.columns([2, 2])
    level = c1.radio("Explanation level", ["Beginner", "Advanced"], horizontal=True, key="lab_level")
    urdu = c2.checkbox("Also explain in Roman Urdu", key="lab_urdu")
    return level == "Advanced", urdu


def say(text_en, text_ur=None, urdu=False):
    """Show English text, and the Roman Urdu line beneath it if the user asked for it."""
    st.markdown(text_en)
    if urdu and text_ur:
        st.caption("🇵🇰 " + text_ur)


def _qq(values, title):
    values = np.asarray(values, float)
    if len(values) < 3 or np.std(values) == 0:
        st.caption("Not enough variation for a Q-Q plot.")
        return
    (osm, osr), (slope, icpt, _) = stats.probplot(values, dist="norm")
    fig = px.scatter(x=osm, y=osr, labels={"x": "Theoretical quantiles", "y": "Sample quantiles"}, title=title)
    fig.add_scatter(x=osm, y=slope * np.asarray(osm) + icpt, mode="lines", name="Normal line")
    st.plotly_chart(fig, use_container_width=True)


# ------------------------------------------------------------------ pure helpers (tested)
def column_kind(s):
    """Classify a column: numeric, category, date, id or text."""
    s = s.dropna()
    if s.empty:
        return "empty"
    n, u = len(s), s.nunique()
    if pd.api.types.is_bool_dtype(s):
        return "category"
    if pd.api.types.is_numeric_dtype(s):
        if u <= 2:
            return "category"
        if u <= 6 and (s % 1 == 0).all():
            return "category"          # few whole-number values, probably coded categories
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    text = s.astype(str)
    if n >= 5 and text.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > .9:
        return "date"
    if u == n and n > 10:
        return "id"
    if u <= max(20, 0.2 * n):
        return "category"
    return "text"


def outlier_count(x):
    """Number of values outside 1.5 x IQR, with the fences."""
    x = pd.Series(x).dropna().astype(float)
    if len(x) < 4:
        return 0, None, None
    q1, q3 = x.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((x < lo) | (x > hi)).sum()), float(lo), float(hi)


def profile(df):
    rows = []
    for c in df.columns:
        s = df[c]
        kind = column_kind(s)
        miss = int(s.isna().sum())
        out = outlier_count(s)[0] if kind == "numeric" else 0
        rows.append({"Column": c, "Type": kind, "Missing": miss,
                     "Missing %": round(100 * miss / max(len(df), 1), 1),
                     "Distinct values": int(s.nunique(dropna=True)), "Outliers (IQR)": out,
                     "Constant": bool(s.nunique(dropna=True) <= 1)})
    return pd.DataFrame(rows)


def normality(x):
    """Shapiro-Wilk for 3 to 5000 values. Returns (p, note)."""
    x = pd.Series(x).dropna().astype(float)
    if len(x) < 3:
        return None, "Too few values (need at least 3)."
    if x.nunique() < 2:
        return None, "All values are the same."
    if len(x) > 5000:
        x = x.sample(5000, random_state=1)
    return float(stats.shapiro(x).pvalue), ""


def evidence(x):
    """Facts about one sample used by the wizard: n, skewness, Shapiro p, and whether a mean-based test is reasonable.

    A mean-based (parametric) test is judged reasonable when the data look roughly normal (Shapiro, small n),
    OR the sample is large (n >= 30) with only moderate skewness (|skew| < 2), where the central limit theorem helps.
    A normality p-value alone is never the decision."""
    x = pd.Series(x).dropna().astype(float)
    n = len(x)
    p, _ = normality(x)
    sk = float(stats.skew(x)) if n > 2 and x.std() > 0 else float("nan")
    normal = p is not None and p > 0.05
    large_ok = n >= 30 and not np.isnan(sk) and abs(sk) < 2
    return {"n": n, "p": p, "skew": sk, "ok": bool(normal or large_ok), "normal": bool(normal), "large_ok": bool(large_ok)}


def looks_normal(x, alpha=0.05):
    """Backward-compatible helper: a mean-based test is reasonable for x (see evidence())."""
    return evidence(x)["ok"]


def _fmt(v, d=3):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def recommend(goal, df, y=None, g=None, y2=None, paired=False, value=None, independent=True, ordinal=False):
    """Recommend a test. Returns dict: test, pick (htests test name + variables), reason, evidence rows, warnings, where.

    The decision uses study design (independence), measurement scale (ordinal), sample size, skewness,
    normality and equality of variances together, never a single p-value."""
    warn, rows = [], []
    if goal != "paired" and not independent:
        return {"error": "Your rows are not independent (the same person appears more than once, or the data are clustered). "
                         "The simple tests in this app assume independent rows. Use a paired design if there are exactly two "
                         "measurements per person, or ask your teacher about repeated-measures or mixed models."}
    if ordinal:
        warn.append("Ordered scores (ratings, grades) are not truly numeric, so rank-based tests are recommended.")

    def ev_row(label, e):
        rows.append((label, f"n = {e['n']}, skewness = {_fmt(e['skew'], 2)}, Shapiro p = {_fmt(e['p'], 4)}"))

    if goal == "groups":
        data = df[[y, g]].dropna()
        if data[y].astype(float).nunique() < 2:
            return {"error": "The outcome has the same value in every row, so there is nothing to compare."}
        parts = [(str(k), v[y].astype(float).values) for k, v in data.groupby(g) if len(v) > 0]
        k = len(parts)
        if k < 2:
            return {"error": "The grouping variable needs at least 2 groups with data."}
        small = [n for n, v in parts if len(v) < 3]
        if small:
            return {"error": "Each group needs at least 3 values. Too small: " + ", ".join(small)}
        evs = []
        for name, v in parts:
            e = evidence(v); evs.append(e); ev_row(f"Group {name}", e)
        all_ok = all(e["ok"] for e in evs)
        lev_p, ratio = variance_check([v for _, v in parts])
        if lev_p is not None:
            rows.append(("Equal spread (Levene)", f"p = {lev_p:.4f}, largest/smallest variance = {ratio:.2f}"))
        unequal = lev_p is not None and (lev_p <= 0.05 or ratio > 3)
        if min(len(v) for _, v in parts) < 15:
            warn.append("Some groups are small (under 15). Normality checks are weak here, so look at the plots too.")
        if k == 2:
            if all_ok and not ordinal:
                return {"test": "Two-sample t-test (Welch)", "pick": {"test": "Two-sample t-test (Welch)"},
                        "reason": "Measured numbers, 2 independent groups, and a mean-based test is reasonable for the data. "
                                  "The Welch version is used by default because it stays valid whether or not the spreads are equal.",
                        "evidence": rows, "warnings": warn, "where": "Statistical Inference"}
            return {"test": "Mann-Whitney U test", "pick": {"test": "Mann-Whitney U (non-parametric, 2 groups)"},
                    "reason": "2 independent groups and a mean-based test is not clearly suitable (ordered scores, or small and skewed groups). "
                              "A rank-based test is safer.",
                    "evidence": rows, "warnings": warn + ["Mann-Whitney compares ranks. Read it as a median comparison only if the groups have the same shape."],
                    "where": "Statistical Inference"}
        if all_ok and not ordinal:
            if unequal:
                return {"test": "Welch ANOVA", "pick": {"test": "Welch ANOVA (unequal variances, 3+ groups)"},
                        "reason": f"{k} independent groups, a mean-based test is reasonable, but the group spreads look unequal, so Welch ANOVA is safer than ordinary ANOVA.",
                        "evidence": rows, "warnings": warn + ["If significant, use the Games-Howell comparisons shown with the result."], "where": "Statistical Inference"}
            return {"test": "One-way ANOVA", "pick": {"test": "One-way ANOVA"},
                    "reason": f"{k} independent groups, a mean-based test is reasonable, and the spreads look similar.",
                    "evidence": rows, "warnings": warn + ["If significant, a post-hoc comparison is needed to know which groups differ."],
                    "where": "Statistical Inference"}
        return {"test": "Kruskal-Wallis test", "pick": {"test": "Kruskal-Wallis (non-parametric, 3+ groups)"},
                "reason": f"{k} independent groups and a mean-based test is not clearly suitable (ordered scores, or small and skewed groups).",
                "evidence": rows, "warnings": warn, "where": "Statistical Inference"}

    if goal == "paired":
        data = df[[y, y2]].dropna().astype(float)
        if len(data) < 5:
            return {"error": "Need at least 5 complete pairs."}
        diff = data[y] - data[y2]
        if diff.std() == 0:
            return {"error": "All differences are identical, so there is nothing to test."}
        e = evidence(diff); ev_row("Differences (first - second)", e)
        if e["n"] < 15:
            warn.append("Few pairs (under 15). Check the histogram of the differences too.")
        if e["ok"] and not ordinal:
            return {"test": "Paired t-test", "pick": {"test": "Paired t-test"},
                    "reason": "The same subjects were measured twice and a mean-based test is reasonable for the differences.",
                    "evidence": rows, "warnings": warn, "where": "Statistical Inference"}
        return {"test": "Wilcoxon signed-rank test", "pick": {"test": "Wilcoxon signed-rank (non-parametric, paired)"},
                "reason": "The same subjects were measured twice, but a mean-based test is not clearly suitable for the differences.",
                "evidence": rows, "warnings": warn, "where": "Statistical Inference"}

    if goal == "relationship":
        data = df[[y, y2]].dropna().astype(float)
        if len(data) < 5:
            return {"error": "Need at least 5 complete pairs."}
        if data[y].std() == 0 or data[y2].std() == 0:
            return {"error": "One variable has the same value in every row, so a correlation cannot be calculated."}
        e1, e2 = evidence(data[y]), evidence(data[y2])
        ev_row(y, e1); ev_row(y2, e2)
        pr = float(stats.pearsonr(data[y], data[y2])[0]); sr = float(stats.spearmanr(data[y], data[y2])[0])
        rows.append(("Pearson r / Spearman rho", f"{pr:.3f} / {sr:.3f}"))
        gap = abs(pr - sr)
        warn.append("Look at the scatter plot below: curves, clusters and outliers matter more than any p-value. "
                    "Correlation does not prove cause and effect.")
        if gap > 0.10:
            warn.append("Pearson and Spearman differ noticeably, which often means a curved relationship or outliers.")
        if e1["ok"] and e2["ok"] and gap <= 0.10 and not ordinal:
            return {"test": "Pearson correlation (and simple regression)", "pick": {"page": "regression"},
                    "reason": "Two measured numbers, a mean-based method is reasonable for both, and Pearson and Spearman agree (the relationship looks roughly linear).",
                    "evidence": rows, "warnings": warn, "where": "Regression & Correlation"}
        return {"test": "Spearman rank correlation", "pick": {"page": "regression"},
                "reason": "Ordered scores, or the data are skewed/curved/have outliers, so a rank-based correlation is safer.",
                "evidence": rows, "warnings": warn, "where": "Regression & Correlation"}

    if goal == "association":
        data = df[[y, y2]].dropna()
        table = pd.crosstab(data[y], data[y2])
        if table.shape[0] < 2 or table.shape[1] < 2:
            return {"error": "Both variables need at least 2 categories."}
        expected = stats.contingency.expected_freq(table.values)
        low = float((expected < 5).mean())
        rows.append(("Table size", f"{table.shape[0]} x {table.shape[1]}"))
        rows.append(("Cells with expected count below 5", f"{100 * low:.0f}%"))
        if table.shape == (2, 2) and (low > 0 or table.values.sum() < 40):
            return {"test": "Fisher's exact test", "pick": {"test": "Fisher's exact test (2x2 table)"},
                    "reason": "2 x 2 table with small expected counts or a small total, so the exact test is preferred.",
                    "evidence": rows, "warnings": warn, "where": "Statistical Inference"}
        if low > .2:
            warn.append("More than 20% of cells have expected count below 5. Combine categories or collect more data.")
        return {"test": "Chi-square test of independence", "pick": {"test": "Chi-square test of independence"},
                "reason": "Two categorical variables with adequate expected counts.", "evidence": rows, "warnings": warn,
                "where": "Statistical Inference"}

    if goal == "one_mean":
        x = df[y].dropna().astype(float)
        if len(x) < 3:
            return {"error": "Need at least 3 values."}
        if x.std() == 0:
            return {"error": "All values are identical, so there is nothing to test."}
        e = evidence(x); ev_row(y, e)
        if value is not None:
            rows.append(("Value to compare with", f"{value:g}"))
        if e["n"] < 15:
            warn.append("Small sample (under 15). Check the histogram too.")
        if e["ok"] and not ordinal:
            return {"test": "One-sample t-test", "pick": {"test": "One-sample test (t-test and Wilcoxon)", "vars": {"c": y, "mu": value}},
                    "reason": "One measured number compared with a known value, and a mean-based test is reasonable.",
                    "evidence": rows, "warnings": warn, "where": "Statistical Inference"}
        return {"test": "Wilcoxon signed-rank test (one sample)", "pick": {"test": "One-sample test (t-test and Wilcoxon)", "vars": {"c": y, "mu": value}},
                "reason": "One number compared with a known value, but a mean-based test is not clearly suitable.",
                "evidence": rows, "warnings": warn + ["The one-sample Wilcoxon test assumes a roughly symmetric distribution."],
                "where": "Statistical Inference"}
    return {"error": "Unknown goal."}


def variance_check(groups):
    """Levene (median-centred) test across groups. Returns (p, ratio)."""
    groups = [np.asarray(g, float) for g in groups if len(g) >= 2]
    if len(groups) < 2:
        return None, None
    vars_ = [g.var(ddof=1) for g in groups]
    if min(vars_) == 0 and max(vars_) == 0:
        return None, None
    ratio = max(vars_) / min(vars_) if min(vars_) > 0 else float("inf")
    return float(stats.levene(*groups, center="median").pvalue), float(ratio)


# ------------------------------------------------------------------ PAGE 1: data check
def data_check_page():
    st.subheader("🧹 Smart Data Check")
    adv, urdu = _mode()
    df = state.need_data()
    if df is None:
        return
    _, name = state.get_dataset()
    say("This page **only reports** problems. Nothing is changed unless you press an apply button.",
        "Yeh page sirf report dikhata hai. Aap button dabayein ge tab hi data badle ga.", urdu)
    st.caption(f"Active dataset: **{name}** · {len(df):,} rows · {df.shape[1]} columns")
    workspace_ui.toolbar("chk")
    prof = profile(df)
    dup = int(df.duplicated().sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Missing cells", int(df.isna().sum().sum()))
    m3.metric("Duplicate rows", dup)
    m4.metric("Constant columns", int(prof["Constant"].sum()))

    st.markdown("#### Column report")
    st.dataframe(prof, use_container_width=True, hide_index=True)
    say("**Type guide:** numeric = measured numbers · category = few groups · id = unique per row (not for analysis) · "
        "date · text = free text.",
        "Type guide: numeric = naapi hui qeematein, category = chand groups, id = har row ka alag code.", urdu)
    if adv:
        st.caption("Outliers use Tukey fences: values below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. "
                   "A flagged value is a candidate for checking, not a reason to delete it.")
    else:
        st.caption("An outlier is a value far from the others. It may be a typing error or a real extreme value, so check it before removing.")
    if dup:
        with st.expander(f"Show {dup} duplicate row(s)"):
            st.dataframe(df[df.duplicated(keep=False)], use_container_width=True)
    nums = [c for c in df.columns if column_kind(df[c]) == "numeric"]
    flagged = [(c, *outlier_count(df[c])) for c in nums]
    flagged = [f for f in flagged if f[1] > 0]
    if flagged:
        with st.expander("Outlier fences by column"):
            st.dataframe(pd.DataFrame(flagged, columns=["Column", "Outliers", "Lower fence", "Upper fence"]).round(3),
                         use_container_width=True, hide_index=True)

    st.markdown("#### Optional fixes (a cleaned copy becomes the new active dataset)")
    if dup and st.button("Remove duplicate rows"):
        W.apply(st.session_state, df.drop_duplicates().reset_index(drop=True), "Removed duplicate rows", f"{dup} row(s) removed")
        st.success(f"Removed {dup} duplicate row(s).")
        st.rerun()
    miss_cols = list(prof.loc[prof["Missing"] > 0, "Column"])
    if miss_cols:
        pick = st.multiselect("Columns with missing values", miss_cols)
        c1, c2 = st.columns(2)
        if pick and c1.button("Drop rows missing in these columns"):
            new = df.dropna(subset=pick).reset_index(drop=True)
            W.apply(st.session_state, new, "Removed rows with missing values", f"{len(df) - len(new):,} row(s) removed; columns: {', '.join(map(str, pick))}")
            st.rerun()
        num_pick = [c for c in pick if column_kind(df[c]) == "numeric"]
        if num_pick and c2.button("Fill numeric ones with the median"):
            new = df.copy()
            for c in num_pick:
                new[c] = new[c].fillna(new[c].median())
            W.apply(st.session_state, new, "Filled missing with median", "columns: " + ", ".join(map(str, num_pick)))
            st.rerun()
        if adv:
            st.caption("Dropping rows is valid when data are missing completely at random; median filling shrinks variance. "
                       "Report whichever method you use.")
    if not dup and not miss_cols:
        st.success("No duplicates or missing values found.")
    with st.expander("🔍 Original vs cleaned data"):
        workspace_ui.compare_panel()
    with st.expander("🕘 Cleaning history"):
        workspace_ui.history_panel()
    st.caption("Rename, delete or describe columns in **Data Management**.")


# ------------------------------------------------------------------ PAGE 2: test selector
GOALS = {
    "Compare a number between groups (e.g. marks of Section A, B, C)": "groups",
    "Compare two measurements on the same people (before and after)": "paired",
    "Relationship between two numbers (e.g. study hours and marks)": "relationship",
    "Association between two categories (e.g. gender and pass/fail)": "association",
    "Compare one number with a known value (e.g. is the mean 50?)": "one_mean",
}


def test_selector_page():
    st.subheader("🧭 Test Selector Wizard")
    adv, urdu = _mode()
    df = state.need_data()
    if df is None:
        return
    kinds = {c: column_kind(df[c]) for c in df.columns}
    nums = [c for c in df.columns if kinds[c] == "numeric"]
    cats = [c for c in df.columns if kinds[c] == "category"]
    say("**This wizard recommends. You decide.** It looks at your study design, the type of measurement, sample size, "
        "skewness and spread. It never chooses from one p-value alone.",
        "Yeh wizard sirf mashwara deta hai. Faisla aap study design dekh kar karein.", urdu)
    goal_label = st.selectbox("1. What do you want to find out?", list(GOALS))
    goal = GOALS[goal_label]
    y = g = y2 = None
    value = None
    if goal == "groups":
        if not nums or not cats:
            st.warning("You need one numeric column and one category column for this question."); return
        y = st.selectbox("2. Number to compare (outcome)", nums)
        g = st.selectbox("3. Groups", [c for c in cats if c != y])
    elif goal == "paired":
        if len(nums) < 2:
            st.warning("You need two numeric columns (for example Before and After)."); return
        y = st.selectbox("2. First measurement (e.g. Before)", nums)
        y2 = st.selectbox("3. Second measurement (e.g. After)", [c for c in nums if c != y])
    elif goal == "relationship":
        if len(nums) < 2:
            st.warning("You need two numeric columns."); return
        y = st.selectbox("2. First number", nums)
        y2 = st.selectbox("3. Second number", [c for c in nums if c != y])
    elif goal == "association":
        if len(cats) < 2:
            st.warning("You need two category columns."); return
        y = st.selectbox("2. First category", cats)
        y2 = st.selectbox("3. Second category", [c for c in cats if c != y])
    else:
        if not nums:
            st.warning("You need a numeric column."); return
        y = st.selectbox("2. Number to test", nums)
        value = st.number_input("3. Value to compare with (hypothesized mean)", value=float(round(df[y].mean(), 2)))

    independent, ordinal = True, False
    if goal != "association":
        st.markdown("**About your study (the data cannot tell the wizard this):**")
        c1, c2 = st.columns(2)
        if goal != "paired":
            independent = c1.radio("Rows", ["Each row is a different, independent person/item",
                                            "Same person appears in several rows, or rows are clustered"]).startswith("Each")
        ordinal = c2.radio("Type of measurement", ["Measured numbers (marks, height, income)",
                                                   "Ordered scores (ratings 1-5, grades)"]).startswith("Ordered")
    if not st.button("Recommend a test", type="primary"):
        return
    rec = recommend(goal, df, y=y, g=g, y2=y2, value=value, independent=independent, ordinal=ordinal)
    if "error" in rec:
        st.error(rec["error"]); return
    st.success(f"Suggested test: **{rec['test']}**")
    st.markdown(f"**Why:** {rec['reason']}")
    if rec["evidence"]:
        st.markdown("**Evidence used**")
        st.dataframe(pd.DataFrame(rec["evidence"], columns=["Check", "Result"]), use_container_width=True, hide_index=True)
    for w in rec["warnings"]:
        st.warning(w)
    if goal == "relationship":
        st.plotly_chart(px.scatter(df, x=y, y=y2, trendline=None), use_container_width=True)
    st.info(f"Where to run it in this app: **{rec['where']}**")

    pick = rec.get("pick", {})
    target = "regression" if pick.get("page") == "regression" else "htests"
    if target == "htests" and pick.get("test"):
        vars_ = dict(pick.get("vars", {}))
        if goal == "groups":
            vars_.update({"y": y, "g": g})
        elif goal == "paired":
            vars_.update({"a": y, "b": y2})
        elif goal == "association":
            vars_.update({"a": y, "b": y2})
        if "mu" in vars_ and vars_["mu"] is None:
            vars_.pop("mu")
        st.session_state["_wizard_pick"] = {"test": pick["test"], "vars": vars_}
    if target in PAGES:
        # page_link navigates without re-running this page, so the chosen test and variables stay in session state
        st.page_link(PAGES[target], icon="➡️",
                     label=f"Open the working test: {rec['test']}" if target == "htests" else "Open Regression & Correlation")
    if urdu:
        st.caption("🇵🇰 Test ka intikhab aapke data ki qism, sample size, spread aur study design dekh kar hua hai. Pehle Assumption Checker bhi chala lein.")
    if adv:
        st.caption("Rule: a mean-based method is judged reasonable if Shapiro p > 0.05, or n ≥ 30 with |skewness| < 2 (central limit theorem). "
                   "3+ groups: ordinary ANOVA only if Levene p > 0.05 and variance ratio ≤ 3, otherwise Welch ANOVA. "
                   "Independence and the study design remain your responsibility.")
    else:
        st.caption("Every test also assumes that each row is an independent observation (one person counted once).")


# ------------------------------------------------------------------ PAGE 3: assumption checker
def assumption_page():
    st.subheader("✅ Assumption Checker")
    adv, urdu = _mode()
    df = state.need_data()
    if df is None:
        return
    nums = [c for c in df.columns if column_kind(df[c]) == "numeric"]
    cats = [c for c in df.columns if column_kind(df[c]) == "category"]
    if not nums:
        st.warning("This page needs at least one numeric column."); return
    y = st.selectbox("Number to check", nums)
    grouped = st.checkbox("Check separately for each group", value=bool(cats))
    g = None
    if grouped:
        if not cats:
            st.warning("No category column found."); return
        g = st.selectbox("Groups", cats)
    data = df[[y] + ([g] if g else [])].dropna()
    if g:
        parts = {str(k): v[y].astype(float).values for k, v in data.groupby(g)}
    else:
        parts = {"All data": data[y].astype(float).values}

    st.markdown("#### 1. Normality")
    say("Normal data look like a bell shape. Many tests (t-test, ANOVA, Pearson) work best with it.",
        "Normal data ghanti jaisi shakal banate hain. t-test aur ANOVA ko iski zaroorat hoti hai.", urdu)
    rows = []
    for k, v in parts.items():
        p, note = normality(v)
        sk = float(stats.skew(v)) if len(v) > 2 and np.std(v) > 0 else np.nan
        verdict = note or ("Looks normal" if p > .05 else "Not normal (p ≤ 0.05)")
        rows.append({"Group": k, "n": len(v), "Shapiro p": None if p is None else round(p, 4),
                     "Skewness": None if np.isnan(sk) else round(sk, 2), "Result": verdict})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    tab1, tab2 = st.tabs(["Histogram", "Q-Q plot (each group)"])
    with tab1:
        st.plotly_chart(px.histogram(data, x=y, color=g, nbins=15, barmode="overlay", opacity=.65), use_container_width=True)
    with tab2:
        names = list(parts)
        shown = names[:12]
        if len(names) > 12:
            st.caption(f"Showing the first 12 of {len(names)} groups.")
        for tab, name in zip(st.tabs(shown), shown):
            with tab:
                _qq(parts[name], f"Q-Q plot: {name}")
    st.caption("Points close to the line suggest normality. Judge the plots together with the p-values and the sample size, not the p-value alone.")

    if g and len(parts) >= 2:
        st.markdown("#### 2. Equal variances (spread) across groups")
        p, ratio = variance_check(list(parts.values()))
        if p is None:
            st.info("Not enough variation to test equal variances.")
        else:
            ok = p > .05
            st.write(f"Levene test p = **{p:.4f}** · largest/smallest variance ratio = **{ratio:.2f}**")
            (st.success if ok else st.warning)(
                "Spreads look similar." if ok else "Spreads look different. Prefer Welch t-test / Welch ANOVA or a rank-based test.")
            if urdu:
                st.caption("🇵🇰 Agar p 0.05 se chhota ho to groups ka phailao barabar nahi. Welch wala test istemal karein.")
            if adv:
                st.caption("Levene (Brown-Forsythe, median-centred) is robust to non-normality. H0: all group variances are equal.")

    if g and len(parts) >= 2:
        st.markdown("#### 3. Residual normality (the assumption behind ANOVA)")
        say("ANOVA assumes the **residuals** (each value minus its own group mean) are roughly normal, not the raw pooled data.",
            "ANOVA mein residuals (value minus group ka average) ka normal hona zaroori hai.", urdu)
        resid = np.concatenate([v - v.mean() for v in parts.values() if len(v) >= 2])
        p, note = normality(resid)
        if p is None:
            st.info(note or "Not enough data for a residual check.")
        else:
            sk = float(stats.skew(resid)) if resid.std() > 0 else float("nan")
            st.write(f"Shapiro-Wilk on residuals: p = **{p:.4f}** · skewness = **{sk:.2f}** · n = {len(resid)}")
            (st.success if p > .05 else st.warning)(
                "Residuals look roughly normal." if p > .05 else
                "Residuals do not look normal. With large samples ANOVA is fairly robust; with small samples consider Kruskal-Wallis.")
            _qq(resid, "Q-Q plot of residuals")

    st.markdown("#### Limits of these checks")
    st.caption("• With **small samples** these tests often miss real problems; with **very large samples** they flag tiny, harmless departures. "
               "Use the plots as well as the p-values.\n"
               "• They cannot check **independence** (is each row a separate person?) or whether the data were collected properly.\n"
               "• A failed assumption does not always mean a test is useless; it means you should consider a robust or rank-based alternative.")
