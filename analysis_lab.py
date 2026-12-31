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


def looks_normal(x, alpha=0.05):
    """Practical check: Shapiro p > alpha, or skewness small when n is large."""
    x = pd.Series(x).dropna().astype(float)
    p, _ = normality(x)
    if p is None:
        return False
    if len(x) >= 100:                      # with big samples Shapiro rejects trivial departures
        return abs(float(stats.skew(x))) < 1
    return p > alpha


def recommend(goal, df, y=None, g=None, y2=None, paired=False, value=None):
    """Return a dict: test, reason, checks (list), where (page title), warnings (list)."""
    warn, checks = [], []
    if goal == "groups":
        data = df[[y, g]].dropna()
        groups = [v[y].astype(float).values for _, v in data.groupby(g) if len(v) > 0]
        names = [str(k) for k, v in data.groupby(g) if len(v) > 0]
        k = len(groups)
        if data[y].astype(float).nunique() < 2:
            return {"error": "The outcome has the same value in every row, so there is nothing to compare."}
        if k < 2:
            return {"error": "The grouping variable needs at least 2 groups with data."}
        small = [n for n, v in zip(names, groups) if len(v) < 3]
        if small:
            return {"error": "Each group needs at least 3 values. Too small: " + ", ".join(small)}
        normal = all(looks_normal(v) for v in groups)
        checks.append(("Each group roughly normal", normal))
        if min(len(v) for v in groups) < 15:
            warn.append("Some groups are small (under 15). Normality checks have low power, so judge the histogram too.")
        if k == 2:
            if normal:
                return {"test": "Two-sample t-test (Welch)", "where": "Statistical Inference",
                        "reason": "Numeric outcome, 2 independent groups, values look roughly normal. Welch does not assume equal variances.",
                        "checks": checks, "warnings": warn}
            return {"test": "Mann-Whitney U test", "where": "Statistical Inference",
                    "reason": "Numeric outcome, 2 independent groups, but at least one group does not look normal. A rank-based test is safer.",
                    "checks": checks, "warnings": warn}
        if normal:
            return {"test": "One-way ANOVA", "where": "Statistical Inference",
                    "reason": f"Numeric outcome, {k} independent groups, values look roughly normal.",
                    "checks": checks, "warnings": warn + ["If ANOVA is significant, a post-hoc comparison is needed to know which groups differ."]}
        return {"test": "Kruskal-Wallis test", "where": "Statistical Inference",
                "reason": f"Numeric outcome, {k} independent groups, but normality is doubtful.",
                "checks": checks, "warnings": warn}
    if goal == "paired":
        data = df[[y, y2]].dropna().astype(float)
        if len(data) < 5:
            return {"error": "Need at least 5 complete pairs."}
        diff = data[y] - data[y2]
        normal = looks_normal(diff)
        checks.append(("Differences roughly normal", normal))
        if len(data) < 15:
            warn.append("Few pairs (under 15). Check the histogram of differences as well.")
        if normal:
            return {"test": "Paired t-test", "where": "Statistical Inference",
                    "reason": "Same subjects measured twice and the differences look roughly normal.",
                    "checks": checks, "warnings": warn}
        return {"test": "Wilcoxon signed-rank test", "where": "Statistical Inference",
                "reason": "Same subjects measured twice, but the differences do not look normal.",
                "checks": checks, "warnings": warn}
    if goal == "relationship":
        data = df[[y, y2]].dropna().astype(float)
        if len(data) < 5:
            return {"error": "Need at least 5 complete pairs."}
        both = looks_normal(data[y]) and looks_normal(data[y2])
        checks.append(("Both variables roughly normal", both))
        warn.append("Correlation does not prove cause and effect. Look at the scatter plot for curves and outliers.")
        if both:
            return {"test": "Pearson correlation (and simple regression)", "where": "Regression & Correlation",
                    "reason": "Two numeric variables that look roughly normal.", "checks": checks, "warnings": warn}
        return {"test": "Spearman rank correlation", "where": "Regression & Correlation",
                "reason": "Two numeric variables, but at least one does not look normal or may have outliers.",
                "checks": checks, "warnings": warn}
    if goal == "association":
        data = df[[y, y2]].dropna()
        table = pd.crosstab(data[y], data[y2])
        if table.shape[0] < 2 or table.shape[1] < 2:
            return {"error": "Both variables need at least 2 categories."}
        expected = stats.contingency.expected_freq(table.values)
        low = float((expected < 5).mean())
        checks.append(("Expected counts of 5 or more in most cells", low <= .2))
        if table.shape == (2, 2) and low > 0:
            return {"test": "Fisher's exact test", "where": "Statistical Inference (use chi-square page for the table)",
                    "reason": "2 x 2 table with small expected counts.", "checks": checks, "warnings": warn}
        if low > .2:
            warn.append("More than 20% of cells have expected count below 5. Combine categories or collect more data.")
        return {"test": "Chi-square test of independence", "where": "Statistical Inference",
                "reason": "Two categorical variables.", "checks": checks, "warnings": warn}
    if goal == "one_mean":
        x = df[y].dropna().astype(float)
        if len(x) < 3:
            return {"error": "Need at least 3 values."}
        normal = looks_normal(x)
        checks.append(("Values roughly normal", normal))
        if len(x) < 15:
            warn.append("Small sample (under 15). Check the histogram as well.")
        if normal:
            return {"test": "One-sample t-test", "where": "Z and t Tests",
                    "reason": "One numeric variable compared with a known value, roughly normal.", "checks": checks, "warnings": warn}
        return {"test": "Wilcoxon signed-rank test (one sample)", "where": "Statistical Inference",
                "reason": "One numeric variable compared with a known value, but not normal.", "checks": checks, "warnings": warn}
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
        state.set_dataset(df.drop_duplicates().reset_index(drop=True), f"{name} (duplicates removed)")
        st.success(f"Removed {dup} duplicate row(s).")
        st.rerun()
    miss_cols = list(prof.loc[prof["Missing"] > 0, "Column"])
    if miss_cols:
        pick = st.multiselect("Columns with missing values", miss_cols)
        c1, c2 = st.columns(2)
        if pick and c1.button("Drop rows missing in these columns"):
            state.set_dataset(df.dropna(subset=pick).reset_index(drop=True), f"{name} (rows with missing removed)")
            st.rerun()
        num_pick = [c for c in pick if column_kind(df[c]) == "numeric"]
        if num_pick and c2.button("Fill numeric ones with the median"):
            new = df.copy()
            for c in num_pick:
                new[c] = new[c].fillna(new[c].median())
            state.set_dataset(new, f"{name} (median-filled)")
            st.rerun()
        if adv:
            st.caption("Dropping rows is valid when data are missing completely at random; median filling shrinks variance. "
                       "Report whichever method you use.")
    if not dup and not miss_cols:
        st.success("No duplicates or missing values found.")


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
    say("**This wizard recommends. You decide.** Check your study design and the assumptions before you use any test.",
        "Yeh wizard sirf mashwara deta hai. Aakhri faisla aap apne study design ke mutabiq karein.", urdu)
    goal_label = st.selectbox("1. What do you want to find out?", list(GOALS))
    goal = GOALS[goal_label]
    y = g = y2 = None
    ready = True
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
        pool = cats
        if len(pool) < 2:
            st.warning("You need two category columns."); return
        y = st.selectbox("2. First category", pool)
        y2 = st.selectbox("3. Second category", [c for c in pool if c != y])
    else:
        if not nums:
            st.warning("You need a numeric column."); return
        y = st.selectbox("2. Number to test", nums)
    if not ready:
        return
    if not st.button("Recommend a test", type="primary"):
        return
    rec = recommend(goal, df, y=y, g=g, y2=y2)
    if "error" in rec:
        st.error(rec["error"]); return
    st.success(f"Suggested test: **{rec['test']}**")
    st.markdown(f"**Why:** {rec['reason']}")
    for label, ok in rec["checks"]:
        st.write(("✅ " if ok else "⚠️ ") + label)
    for w in rec["warnings"]:
        st.warning(w)
    st.info(f"Where to run it in this app: **{rec['where']}**")
    if urdu:
        st.caption("🇵🇰 Upar jo test likha hai woh aapke data ki qism aur groups ke hisaab se chuna gaya hai. "
                   "Pehle Assumption Checker chala kar dekh lein.")
    if adv:
        st.caption("Rule used: normality judged by Shapiro-Wilk at 5% (or |skewness| < 1 when n ≥ 100). "
                   "Independence of observations and the study design cannot be checked from the data and remain your responsibility.")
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
    tab1, tab2 = st.tabs(["Histogram", "Q-Q plot"])
    with tab1:
        st.plotly_chart(px.histogram(data, x=y, color=g, nbins=15, barmode="overlay", opacity=.65), use_container_width=True)
    with tab2:
        first = next(iter(parts.values()))
        if len(first) >= 3:
            (osm, osr), (slope, icpt, _) = stats.probplot(first, dist="norm")
            fig = px.scatter(x=osm, y=osr, labels={"x": "Theoretical quantiles", "y": "Sample quantiles"},
                             title=f"Q-Q plot ({next(iter(parts))})")
            fig.add_scatter(x=osm, y=slope * np.asarray(osm) + icpt, mode="lines", name="Normal line")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Points close to the line suggest normality.")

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

    st.markdown("#### Limits of these checks")
    st.caption("• With **small samples** these tests often miss real problems; with **very large samples** they flag tiny, harmless departures. "
               "Use the plots as well as the p-values.\n"
               "• They cannot check **independence** (is each row a separate person?) or whether the data were collected properly.\n"
               "• A failed assumption does not always mean a test is useless; it means you should consider a robust or rank-based alternative.")
