"""Student M Statistics - Step 1: data entry, upload, descriptive statistics, graphs."""
import io
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import account
import clean
import distributions
import htests
import inference
import learn
import probability
import regression
import sampling
import school
import state
import timeseries
import visual

STYLE = """
<style>
.hero {background: linear-gradient(120deg, #4f46e5, #7c3aed, #db2777); color: white;
       padding: 1.4rem 1.6rem; border-radius: 18px; margin-bottom: 1rem;}
.hero h1 {color: white; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: .3rem 0 0 0;}
[data-testid="stMetric"] {border: 1px solid #c7d2fe; border-radius: 14px; padding: .8rem;}
.card {border: 1px solid #c7d2fe; border-radius: 16px; padding: 1rem; margin-bottom: 1rem; min-height: 175px;}
.card .icon {font-size: 1.8rem;} .card h4 {margin: .3rem 0;} .card p {font-size: .9rem; margin: 0 0 .6rem 0;}
.tag {border-radius: 12px; padding: 2px 10px; font-size: .75rem; font-weight: 600;}
.tag.live {background: #dcfce7; color: #166534;} .tag.soon {background: #fef3c7; color: #92400e;}
</style>
"""
HEADER = """
<div class="hero"><h1>📊 Student M Statistic</h1><p>Better Data In Smart Insights out.
 &nbsp;·&nbsp; Created with ❤️ by Maryam Qadeer</p></div>
"""


PBS_FILES = {
    "Monthly inflation (Feb 2025 - Nov 2026)": "inflation_monthly.csv",
    "Urban CPI by item": "urban_items.csv",
    "Rural CPI by item": "rural_items.csv",
    "Wholesale prices by item": "wholesale_items.csv",
}


def load_pbs(name):
    """Look in the data folder first, then next to app.py (for phone uploads)."""
    here = Path(__file__).parent
    for path in (here / "data" / name, here / name):
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception as error:
                st.error(f"Could not read {path.name}: {error}")
                return None
    return None


def parse_numbers(text):
    """Turn '12, 15 18' into numbers; also return anything that is not a number."""
    good, bad = [], []
    for token in re.split(r"[,;\s]+", text.strip()):
        if not token:
            continue
        value = pd.to_numeric(token, errors="coerce")
        if pd.isna(value) or abs(value) == float("inf"):
            bad.append(token)
        else:
            good.append(float(value))
    return good, bad


def describe(x):
    """Sample statistics for a numeric Series with no missing values."""
    x = pd.to_numeric(pd.Series(x), errors="coerce").replace([float("inf"), -float("inf")], float("nan")).dropna()
    n = len(x)
    if n == 0:
        return {}
    q1, q3 = x.quantile([0.25, 0.75])
    modes = x.mode()
    return {
        "Count (n)": n,
        "Mean": x.mean(),
        "Median": x.median(),
        "Mode": "No mode" if x.value_counts().max() == 1 else ", ".join(f"{m:g}" for m in modes),
        "Minimum": x.min(),
        "Maximum": x.max(),
        "Range": x.max() - x.min(),
        "Q1": q1,
        "Q3": q3,
        "IQR": q3 - q1,
        "Sample variance": x.var() if n > 1 else None,
        "Sample SD": x.std() if n > 1 else None,
        "Skewness": x.skew() if n > 2 and x.std() > 0 else None,
    }


def fmt(value):
    if value is None or pd.isna(value):
        return "Not enough data"
    if isinstance(value, str):
        return value
    return f"{value:,.4f}".rstrip("0").rstrip(".")


PAGES = {}   # filled in main(); lets dashboard cards link to pages


def card(icon, title, text, status, key=None):
    st.markdown(
        f'<div class="card"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p>'
        f'<span class="tag {"live" if status == "Ready" else "soon"}">{status}</span></div>',
        unsafe_allow_html=True)
    if key and key in PAGES:
        st.page_link(PAGES[key], label="Open →", use_container_width=True)


def home_page():
    st.subheader("Dashboard")
    latest = load_pbs("inflation_monthly.csv")
    if latest is not None and not latest.empty and st.toggle("Show latest PBS inflation figures"):
        last = latest.iloc[-1]
        required = ["Month", "National YoY", "Urban YoY", "Rural YoY", "WPI YoY"]
        if all(column in latest.columns for column in required):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"National inflation, {last['Month']}", f"{last['National YoY']}%")
            m2.metric("Urban inflation", f"{last['Urban YoY']}%")
            m3.metric("Rural inflation", f"{last['Rural YoY']}%")
            m4.metric("Wholesale (WPI)", f"{last['WPI YoY']}%")
        else:
            st.warning("The PBS inflation file is missing one or more expected columns.")
        st.caption("Source: Pakistan Bureau of Statistics, Monthly Review on Price Indices, November 2026 (year-on-year).")

    st.markdown("### Catalogue of sections")
    st.caption("Use the menu on the left to open any section marked Ready.")
    rows = [
        [("📊", "Data and Descriptive Statistics", "Type, paste, upload or choose PBS data. Automatic cleaning, mean, SD, graphs.", "Ready", "data"),
         ("🔔", "Probability and Distributions", "Normal, t, chi-square, F, binomial, Poisson. Bayes and counting.", "Ready", "dist"),
         ("🧪", "Statistical Inference", "Z, t, two-sample, paired, ANOVA, chi-square, non-parametric tests.", "Ready", "htests")],
        [("🎲", "Sampling and Confidence Intervals", "Animated CLT, confidence intervals and coverage simulation.", "Ready", "clt"),
         ("📉", "Regression and Correlation", "Correlation, multiple regression, diagnostics.", "Ready", "regression"),
         ("🕒", "Time Series", "Trend, moving average, forecasting, seasonality.", "Ready", "ts")],
        [("🎨", "Visualization Studio", "13 chart types: histogram, box, violin, bar, pie, donut, scatter, bubble, line, area, heatmap, pair plot.", "Ready", "visual"),
         ("📝", "Learning Space", "Which test to use, notes, formula sheet, quiz.", "Ready", "guide"),
         ("🇵🇰", "PBS Data Hub", "PBS and SBP datasets and dashboards: how to import and analyse them.", "Ready", "hub")],
        [("👩‍🎓", "Accounts (optional)", "Sign in, reset password, save notes and quiz scores. Needs Supabase keys.", "Ready", "account"),
         ("🤖", "Statistics Help Desk", "Ask questions in simple language. Needs a Groq key.", "Ready", "tutor"),
         ("🔄", "PBS Auto-update", "Automatic monthly refresh of PBS tables.", "Coming soon")],
        [("🎓", "My Classes (students)", "Join a class, see timetable, attendance and marks.", "Ready", "student"),
         ("👩‍🏫", "Teacher Desk", "Classes, timetable, attendance, marks and class statistics.", "Ready", "teacher")],
    ]
    for row in rows:
        for col, item in zip(st.columns(3), row):
            with col:
                card(*item)


def data_page():
    st.subheader("📈 Data and statistics")
    st.caption("Follow the steps below, from top to bottom.")
    source = st.radio(
        "Step 1: Where is your data?",
        ["Sample data", "PBS data", "Type numbers", "Paste table", "Upload CSV / Excel"],
        horizontal=True
    )
    df = None

    if source == "PBS data":
        choice = st.selectbox("Dataset", list(PBS_FILES))
        df = load_pbs(PBS_FILES[choice])
        if df is None:
            st.error(f"{PBS_FILES[choice]} is missing or could not be read. Check your repository data folder.")
            return
        stamp = Path(__file__).parent / "data" / "last_update.txt"
        report = stamp.read_text().strip() if stamp.exists() else "November 2026"
        st.caption(f"Source: Pakistan Bureau of Statistics, Monthly Review on Price Indices, {report}.")
        if "Month" in df.columns:
            months = list(df["Month"].dropna())
            if months:
                first, last = st.select_slider(
                    "Choose period: from month to month",
                    options=months,
                    value=(months[0], months[-1])
                )
                first_index = df.index[df["Month"] == first][0]
                last_index = df.index[df["Month"] == last][0]
                df = df.loc[first_index:last_index].reset_index(drop=True)
                st.caption(f"Using {len(df)} months: {first} to {last}. Statistics below use only these months.")
        if "Item" in df.columns:
            st.info("These statistics treat every item equally. They are not the official weighted inflation rate. "
                    "This table lists the item groups and items printed in the PBS Monthly Review, not the complete PBS basket "
                    "(PBS surveys 356 urban and 244 rural items).")
        else:
            trend = st.multiselect("Trend over time", list(df.columns[1:]), ["National YoY"] if "National YoY" in df.columns[1:] else [])
            if trend and "Month" in df.columns:
                st.plotly_chart(px.line(df, x="Month", y=trend, markers=True), use_container_width=True)
    elif source == "Type numbers":
        text = st.text_area("Enter numbers separated by commas or spaces", "45, 52, 58, 61, 61, 67, 70, 74, 82, 95")
        numbers, bad = parse_numbers(text)
        if bad:
            st.warning("Ignored (not numbers): " + ", ".join(bad))
        df = pd.DataFrame({"Value": numbers})
    elif source == "Paste table":
        st.caption("Copy cells from Excel or Google Sheets (with the header row) and paste them here. You can also edit the table below.")
        text = st.text_area("Paste here", "Name\tMarks\tHours\nAli\t72\t4\nSara\t85\t6\nHina\t64\t3\nBilal\t90\t7", height=150)
        try:
            sep = "\t" if "\t" in text else None
            parsed = pd.read_csv(io.StringIO(text), sep=sep, engine="python")
        except Exception:
            st.error("Could not read the pasted table. Make sure the first row holds column names.")
            return
        df = st.data_editor(parsed, num_rows="dynamic", use_container_width=True)
        for c in df.columns:
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() == df[c].notna().sum():
                df[c] = converted
    elif source == "Upload CSV / Excel":
        file = st.file_uploader("Upload a file", type=["csv", "xlsx", "dta"])
        if file is None:
            st.info("Upload a file to begin. The first row should hold column names.")
            return
        try:
            if file.name.lower().endswith(".csv"):
                raw = file.getvalue()
                df = None
                for encoding in ("utf-8-sig", "latin-1"):
                    try:
                        df = pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
                        break
                    except UnicodeDecodeError:
                        continue
                if df is None:
                    st.error("Could not decode this CSV file. Save it as UTF-8 and upload again.")
                    return
            elif file.name.lower().endswith(".dta"):
                df = pd.read_stata(file)
            else:
                book = pd.ExcelFile(file)
                if not book.sheet_names:
                    st.error("The Excel workbook has no readable sheets.")
                    return
                sheet = st.selectbox("Which sheet?", book.sheet_names) if len(book.sheet_names) > 1 else book.sheet_names[0]
                df = book.parse(sheet)
        except Exception as error:
            st.error(f"Could not read this file: {error}")
            return
    else:
        st.info("This is made-up practice data, not real survey data.")
        df = state.sample_df()

    if df is None or df.empty:
        st.info("No data yet.")
        return

    if source == "Upload CSV / Excel":
        df = clean.clean_ui(df)
        if df is None or df.empty:
            st.warning("No data left after cleaning.")
            return

    state.set_dataset(df, f"{source}" + (f": {choice}" if source == "PBS data" else ""))
    st.success("This dataset is now active on every analysis page (menu on the left).")
    with st.expander("View data"):
        st.dataframe(df, use_container_width=True)

    columns = [c for c in df.columns if not (source == "PBS data" and c in ("No", "Item", "Month"))]
    if not columns:
        st.warning("No analysis columns are available in this dataset.")
        return
    column = st.selectbox("Step 2: Which column do you want to study?", columns)
    x = df[column].dropna()
    if x.empty:
        st.warning("This column is empty.")
        return
    missing = len(df) - len(x)
    if missing:
        st.warning(f"{missing} missing value(s) left out.")

    numeric = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)

    if not numeric:
        table = x.astype(str).value_counts().rename_axis(str(column)).reset_index(name="Frequency")
        table["Percent"] = (100 * table["Frequency"] / len(x)).round(2)
        st.subheader("Frequency table")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(table, x=str(column), y="Frequency"), use_container_width=True)
        return

    if len(x) < 10:
        st.warning("Very small sample: graphs and results may be unreliable.")

    stats = describe(x)
    if not stats:
        st.warning("No valid numeric observations are available.")
        return
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Descriptive statistics")
        st.table(pd.DataFrame({"Result": [fmt(v) for v in stats.values()]}, index=list(stats)))
    with right:
        histogram, boxplot = st.tabs(["Histogram", "Boxplot"])
        with histogram:
            bins = st.slider("Number of bins (maximum)", 3, 30, 8)
            st.plotly_chart(px.histogram(x=x, nbins=bins, labels={"x": str(column)}), use_container_width=True)
        with boxplot:
            st.plotly_chart(px.box(x=x, points="all", labels={"x": str(column)}), use_container_width=True)

    st.subheader("What does it mean?")
    st.write(f"The average is **{fmt(stats['Mean'])}** and the middle value is **{fmt(stats['Median'])}**.")
    skew = stats["Skewness"]
    if skew is not None:
        if skew > 0.5:
            st.write("Positive skew: the longer tail is on the right.")
        elif skew < -0.5:
            st.write("Negative skew: the longer tail is on the left.")
        else:
            st.write("Skewness is small (between -0.5 and 0.5, a common rule of thumb).")


def main():
    st.set_page_config(page_title="Student M Statistics", page_icon="📊", layout="wide")
    st.markdown(STYLE + HEADER, unsafe_allow_html=True)
    P = st.Page
    PAGES.update({
        "home": P(home_page, title="Dashboard", icon="🏠", url_path="dashboard", default=True),
        "data": P(data_page, title="Descriptive statistics", icon="📊", url_path="descriptive-statistics"),
        "visual": P(visual.page, title="Visualization studio", icon="🎨", url_path="visualization"),
        "dist": P(distributions.page, title="Distributions", icon="🔔", url_path="distributions"),
        "prob": P(probability.page, title="Probability and Bayes", icon="🎯", url_path="probability"),
        "normal": P(inference.normal_page, title="Normal curve (simple)", icon="📐", url_path="normal"),
        "clt": P(sampling.clt_page, title="Central Limit Theorem", icon="🎲", url_path="clt"),
        "ci": P(sampling.ci_page, title="Confidence intervals", icon="📏", url_path="confidence-intervals"),
        "tests": P(inference.test_page, title="Z and t tests (from summary)", icon="🧪", url_path="tests"),
        "anim": P(inference.t_animation_page, title="t curve animation", icon="🎬", url_path="t-animation"),
        "htests": P(htests.page, title="Hypothesis tests on data", icon="🔬", url_path="data-tests"),
        "regression": P(regression.page, title="Correlation and regression", icon="📉", url_path="regression"),
        "ts": P(timeseries.page, title="Time series", icon="🕒", url_path="time-series"),
        "guide": P(learn.guide_page, title="Which test should I use?", icon="🧭", url_path="which-test"),
        "notes": P(learn.notes_page, title="Notes, formulas, quiz", icon="📝", url_path="notes"),
        "hub": P(learn.sources_page, title="PBS Data Hub", icon="🇵🇰", url_path="sources"),
        "student": P(school.student_page, title="My classes", icon="🎓", url_path="my-classes"),
        "teacher": P(school.teacher_page, title="Teacher desk", icon="👩‍🏫", url_path="teacher-desk"),
        "tutor": P(account.tutor_page, title="Statistics Help Desk", icon="🤖", url_path="ai-tutor"),
        "account": P(account.account_page, title="My account", icon="👤", url_path="account"),
    })
    groups = {
        "Start": ["home", "data", "visual"],
        "Probability and Distributions": ["dist", "prob", "normal"],
        "Sampling and Intervals": ["clt", "ci"],
        "Hypothesis Testing": ["tests", "anim", "htests"],
        "Relationships and Time": ["regression", "ts"],
        "Learn": ["guide", "notes", "hub"],
        "Classes": ["student", "teacher"],
        "Account and AI": ["tutor", "account"],
    }
    navigation = st.navigation({title: [PAGES[k] for k in keys] for title, keys in groups.items()})
    account.sidebar_status()
    st.sidebar.caption("Created with ❤️ by Maryam Qadeer")
    navigation.run()


if __name__ == "__main__":
    main()
