"""Student M Statistic - Step 1: data entry, upload, descriptive statistics, graphs."""
import io
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import account
import analysis_lab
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
import workspace_ui
import timeseries
import visual

STYLE = """
<style>
:root {
  --sms-teal: #0f766e;
  --sms-teal-dark: #115e59;
  --sms-teal-soft: #ccfbf1;
  --sms-teal-accent: #0d9488;
  --sms-ink: #172b3a;
  --sms-muted: #64748b;
  --sms-border: rgba(100, 116, 139, .22);
  --sms-surface: rgba(255,255,255,.82);
}

/* App canvas and readable typography */
.stApp {
  background:
    radial-gradient(ellipse at 5% 0%, rgba(13,148,136,.075), transparent 34%),
    radial-gradient(ellipse at 95% 8%, rgba(20,184,166,.06), transparent 30%);
}
html, body { font-family: Inter, "Segoe UI", sans-serif; }
.block-container { max-width: 1440px; padding-top: 1.35rem; padding-bottom: 3rem; }
h1, h2, h3 { letter-spacing: -.025em; }
h2, h3 { color: var(--sms-ink); }
p, li { line-height: 1.58; }

/* Brand header */
.sms-hero {
  position: relative; overflow: hidden;
  background: linear-gradient(118deg, #0f766e 0%, #115e59 62%, #0d9488 125%);
  color: #fff; padding: 1.55rem 1.8rem; border-radius: 22px;
  margin: 0 0 1.55rem 0; box-shadow: 0 12px 30px rgba(15, 118, 110, .16);
}
.sms-hero:after {
  content: ""; position: absolute; width: 190px; height: 190px; right: -48px; top: -85px;
  border: 1px solid rgba(255,255,255,.20); border-radius: 50%;
  box-shadow: 0 0 0 22px rgba(255,255,255,.045), 0 0 0 48px rgba(255,255,255,.035);
}
.sms-hero h1 { color: #fff !important; margin: 0; padding: 0; font-size: clamp(1.55rem, 3vw, 2.15rem); font-weight: 750; }
.sms-hero p { color: rgba(255,255,255,.88); margin: .35rem 0 0; font-size: .96rem; }
.sms-kicker { color: #ccfbf1; font-size: .72rem; font-weight: 750; letter-spacing: .14em; text-transform: uppercase; margin-bottom: .35rem; }

/* Sidebar navigation */
section[data-testid="stSidebar"] { border-right: 1px solid var(--sms-border); }
section[data-testid="stSidebar"] > div { padding-top: 1.25rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] { padding-top: .4rem; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] li a {
  border-radius: 10px; margin: 2px 0; padding: .48rem .62rem;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] li a:hover {
  background: rgba(13,148,136,.10); color: var(--sms-teal-dark);
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] li a[aria-current="page"] {
  background: rgba(13,148,136,.13); color: var(--sms-teal-dark); font-weight: 700;
}

/* Content surfaces */
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--sms-border); border-radius: 16px;
  background: var(--sms-surface); box-shadow: 0 3px 12px rgba(15,23,42,.025);
}
div[data-testid="stMetric"] {
  background: var(--sms-surface); border: 1px solid var(--sms-border);
  border-radius: 15px; padding: .9rem 1rem;
}
div[data-testid="stMetricLabel"] { color: var(--sms-muted); font-weight: 600; }
div[data-testid="stMetricValue"] { color: var(--sms-teal-dark); font-weight: 750; }

/* Buttons and controls */
.stButton > button, .stDownloadButton > button {
  border-radius: 11px; min-height: 2.55rem; font-weight: 650;
  border: 1px solid rgba(15,118,110,.30); transition: all .18s ease;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(105deg, #0f766e, #115e59); color: white; border: 0;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--sms-teal); transform: translateY(-1px);
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
  border-radius: 10px;
}
[data-testid="stFileUploader"] section {
  border: 1.5px dashed rgba(15,118,110,.38); border-radius: 14px;
  background: rgba(13,148,136,.035);
}

/* Tabs, expanders and data tables */
.stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--sms-border); }
.stTabs [data-baseweb="tab"] { border-radius: 9px 9px 0 0; padding: .55rem .9rem; font-weight: 600; }
.stTabs [aria-selected="true"] { color: var(--sms-teal-dark) !important; }
details[data-testid="stExpander"] { border: 1px solid var(--sms-border); border-radius: 13px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--sms-border); border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }

/* Page rhythm and dashboard cards */
.sms-page-intro { color: var(--sms-muted); margin-top: -.45rem; margin-bottom: 1.1rem; }
.sms-section-label { color: var(--sms-teal-dark); font-size: .72rem; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; }
.sms-card-title { font-size: 1.02rem; font-weight: 750; margin: .25rem 0 .35rem; color: var(--sms-ink); }
.sms-card-desc { color: var(--sms-muted); font-size: .88rem; min-height: 3.1rem; }
.sms-tag { display: inline-block; border-radius: 20px; padding: 3px 10px; font-size: .72rem; font-weight: 700; }
.sms-tag.ready { background: #ccfbf1; color: #115e59; }
.sms-tag.soon { background: #fef3c7; color: #92400e; }
[data-testid="stPageLink"] p { font-size: 1rem; font-weight: 700; }

@media (max-width: 768px) {
  .block-container { padding: .8rem .85rem 2rem; }
  .sms-hero { padding: 1.2rem 1.15rem; border-radius: 16px; }
  .sms-hero:after { opacity: .45; }
  .stTabs [data-baseweb="tab"] { padding: .45rem .55rem; font-size: .84rem; }
}
</style>
"""
HEADER = """
<div class="sms-hero">
  <div class="sms-kicker">Collect · Analyze · Interpret · Result</div>
  <h1>📊 Student M Statistic</h1>
  <p>Better Data In Smart Insights out.
  &nbsp;·&nbsp; Created with ❤️ by Maryam Qadeer</p>
</div>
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
    """Consistent dashboard tile; the title opens the relevant workspace."""
    with st.container(border=True):
        st.markdown(f'<div style="font-size:1.65rem;margin-bottom:.25rem">{icon}</div>', unsafe_allow_html=True)
        if key and key in PAGES:
            st.page_link(PAGES[key], label=title, use_container_width=True)
        else:
            st.markdown(f"**{title}**")
        st.markdown(f'<div class="sms-card-desc">{text}</div>', unsafe_allow_html=True)
        tag = "ready" if status == "Ready" else "soon"
        st.markdown(f'<span class="sms-tag {tag}">{status}</span>', unsafe_allow_html=True)


def home_page():
    st.subheader("Your learning and analysis workspace")
    st.markdown('<div class="sms-page-intro">Choose a workspace below to start working with data, learn a statistical method or review your class activity.</div>', unsafe_allow_html=True)
    active_df, active_name = state.get_dataset()
    a, b, c = st.columns(3)
    a.metric("Workspace data", "Loaded" if active_df is not None and not active_df.empty else "Not loaded")
    b.metric("Observations", f"{len(active_df):,}" if active_df is not None and not active_df.empty else "—")
    c.metric("Variables", f"{active_df.shape[1]}" if active_df is not None and not active_df.empty else "—")
    if active_df is not None and not active_df.empty:
        st.caption(f"Current dataset: **{active_name}**")
    st.markdown('<div class="sms-section-label">Explore the platform</div>', unsafe_allow_html=True)
    latest = load_pbs("inflation_monthly.csv")
    if latest is not None and not latest.empty and st.toggle("Show latest PBS inflation figures"):
        last = latest.iloc[-1]
        required = ["Month", "National YoY", "Urban YoY", "Rural YoY", "WPI YoY"]
        if all(column in latest.columns for column in required):
            cols = st.columns(4)
            for col, label, field in zip(cols, ["National", "Urban", "Rural", "Wholesale (WPI)"], required[1:]):
                col.metric(f"{label} · {last['Month']}", f"{last[field]}%")
        st.caption("Source: Pakistan Bureau of Statistics dataset included with this project.")
    sections = [
        ("📁", "Data Management", "Import, enter, paste or select datasets before analysis.", "Ready", "manage_data"),
        ("📊", "Data & Descriptive Statistics", "Explore distributions, summaries and descriptive measures.", "Ready", "data"),
        ("🔔", "Probability & Distributions", "Normal, t, chi-square, F, binomial, Poisson and Bayes.", "Ready", "dist"),
        ("🧪", "Statistical Inference", "Z, t, ANOVA, chi-square and non-parametric tests.", "Ready", "htests"),
        ("🎲", "Sampling & Confidence Intervals", "Sampling distributions, CLT and confidence intervals.", "Ready", "clt"),
        ("📉", "Regression & Correlation", "Relationships, regression and diagnostics.", "Ready", "regression"),
        ("🕒", "Time Series", "Trend, moving averages, seasonality and forecasting.", "Ready", "ts"),
        ("🎨", "Visualization Studio", "Create charts from the active dataset.", "Ready", "visual"),
        ("📝", "Learning Space", "Test selection, notes, formulas and quizzes.", "Ready", "guide"),
        ("🇵🇰", "PBS / SBP Data Hub", "Explore available official-data resources and included datasets.", "Ready", "hub"),
        ("🎓", "My Classes", "Join classes and view timetable, attendance and marks.", "Ready", "student"),
        ("👩‍🏫", "Teacher Desk", "Manage classes, timetable, attendance and assessments.", "Ready", "teacher"),
        ("🤖", "Statistics Help Desk", "Ask questions about statistical concepts.", "Ready", "tutor"),
    ]
    for offset in range(0, len(sections), 3):
        cols = st.columns(3)
        for col, item in zip(cols, sections[offset:offset+3]):
            with col:
                card(*item)


def data_management_page():
    st.subheader("📁 Data Management")
    st.caption("Choose one source, preview it, then load it into the shared analysis workspace.")
    source = st.radio("Choose your data source", ["Sample dataset", "PBS dataset", "SBP dataset upload", "Type numbers", "Paste a table", "Upload CSV / Excel / Stata"], horizontal=False)
    df, source_name = None, source
    if source == "PBS dataset":
        choice = st.selectbox("Select an included PBS dataset", list(PBS_FILES))
        df = load_pbs(PBS_FILES[choice]); source_name = f"PBS: {choice}"
        if df is None:
            st.error("Dataset file is unavailable in the app's data folder."); return
        st.caption("This is a bundled dataset snapshot. Check its source and update date before formal research use.")
    elif source == "Type numbers":
        raw = st.text_area("Enter numbers separated by commas, spaces or new lines", "45, 52, 58, 61, 61, 67, 70, 74, 82, 95", height=130)
        values, bad = parse_numbers(raw)
        if bad: st.warning("These entries are not numeric and will be ignored: " + ", ".join(bad))
        df = pd.DataFrame({"Value": values})
    elif source == "Paste a table":
        raw = st.text_area("Paste cells copied from Excel / Google Sheets (include column headings)", "Name\tMarks\tHours\nAli\t72\t4\nSara\t85\t6\nHina\t64\t3", height=160)
        try:
            df = pd.read_csv(io.StringIO(raw), sep="\t" if "\t" in raw else None, engine="python")
            df = st.data_editor(df, num_rows="dynamic", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not parse this table: {exc}"); return
    elif source in ("Upload CSV / Excel / Stata", "SBP dataset upload"):
        if source == "SBP dataset upload":
            st.info("Upload a dataset downloaded from the State Bank of Pakistan. The file will be loaded into the same analysis workspace; live API integration is not configured in this version.")
        else:
            st.caption("You can upload your own file or an official PBS / SBP dataset.")
        uploaded = st.file_uploader("Choose a data file", type=["csv", "xlsx", "xls", "dta"])
        if uploaded is None:
            st.info("Supported formats: CSV, Excel and Stata (.dta). The file is processed in this session."); return
        try:
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded, sep=None, engine="python", encoding="utf-8-sig")
            elif uploaded.name.lower().endswith(".dta"):
                df = pd.read_stata(uploaded)
            else:
                book = pd.ExcelFile(uploaded)
                sheet = st.selectbox("Excel worksheet", book.sheet_names)
                df = book.parse(sheet)
            df = clean.clean_ui(df)
            source_name = f"Uploaded: {uploaded.name}"
        except Exception as exc:
            st.error(f"Could not read this file: {exc}"); return
    else:
        sample_kind = st.selectbox("Practice dataset", ["Student marks and attendance", "Monthly time series"])
        df = state.sample_time_series() if sample_kind.startswith("Monthly") else state.sample_df()
        source_name = f"Sample: {sample_kind} (simulated)"
    if df is None or df.empty:
        st.info("No dataset has been selected yet, or the selected dataset is empty."); return
    st.markdown("#### Dataset preview")
    st.caption(f"{len(df):,} rows · {df.shape[1]} columns")
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    if st.button("Load dataset into analysis workspace", type="primary", use_container_width=True):
        state.set_dataset(df, source_name)
        st.session_state["dataset_loaded_notice"] = source_name
        st.success("Dataset loaded. Open Data & Descriptive Statistics or another analysis module.")
    active, active_name = state.get_dataset()
    if active is not None:
        st.divider(); st.markdown("**Current active dataset**")
        st.write(f"{active_name} · {len(active)} rows · {active.shape[1]} columns")
        if st.button("Clear active dataset"):
            state.clear_dataset(); st.rerun()
        workspace_ui.workspace_sections()


def data_page():
    st.subheader("📊 Data & Descriptive Statistics")
    df, name = state.get_dataset()
    if df is None or df.empty:
        st.info("No active dataset. Open **Data Management** first to type, paste, upload or select data.")
        if st.button("Open Data Management", type="primary"):
            st.switch_page(PAGES["manage_data"])
        return
    st.caption(f"Active dataset: **{name}** · {len(df):,} rows · {df.shape[1]} columns. Change it in Data Management.")
    with st.expander("Preview active data"):
        st.dataframe(df.head(200), use_container_width=True, hide_index=True)
    columns = list(df.columns)
    column = st.selectbox("Select a variable / column", columns)
    x = df[column].dropna()
    if x.empty:
        st.warning("This column has no non-missing observations."); return
    st.caption(f"Valid observations: {len(x)} · Missing values: {len(df)-len(x)}")
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        table = x.astype(str).value_counts().rename_axis(str(column)).reset_index(name="Frequency")
        table["Percent"] = (100 * table["Frequency"] / len(x)).round(2)
        st.markdown("#### Frequency distribution")
        st.dataframe(table, use_container_width=True, hide_index=True)
        st.plotly_chart(px.bar(table, x=str(column), y="Frequency"), use_container_width=True)
        return
    if len(x) < 10: st.warning("Small sample: interpret estimates and graphs cautiously.")
    stats = describe(x)
    left, right = st.columns([1, 2])
    with left:
        st.markdown("#### Summary measures")
        st.dataframe(pd.DataFrame({"Measure": list(stats), "Value": [fmt(v) for v in stats.values()]}), hide_index=True, use_container_width=True)
    with right:
        a, b = st.tabs(["Histogram", "Boxplot"])
        with a:
            bins = st.slider("Histogram bins", 3, 30, 8)
            st.plotly_chart(px.histogram(x=x, nbins=bins, labels={"x": str(column)}), use_container_width=True)
        with b: st.plotly_chart(px.box(x=x, points="all", labels={"x": str(column)}), use_container_width=True)
    st.markdown("#### Interpretation")
    st.write(f"Mean: **{fmt(stats['Mean'])}** · Median: **{fmt(stats['Median'])}**")
    skew = stats.get("Skewness")
    if skew is not None:
        st.write("Positive skew." if skew > .5 else "Negative skew." if skew < -.5 else "Skewness is relatively small (between -0.5 and 0.5).")

def main():
    st.set_page_config(page_title="Student M Statistic", page_icon="📊", layout="wide")
    st.markdown(STYLE + HEADER, unsafe_allow_html=True)
    P = st.Page
    PAGES.update({
        "account": P(account.account_page, title="Sign In / Create Account", icon="🔐", url_path="account"),
        "home": P(home_page, title="Dashboard", icon="🏠", url_path="dashboard", default=True),
        "manage_data": P(data_management_page, title="Data Management", icon="📁", url_path="data-management"),
        "check": P(analysis_lab.data_check_page, title="Smart Data Check", icon="🧹", url_path="data-check"),
        "data": P(data_page, title="Data & Descriptive Statistics", icon="📊", url_path="descriptive-statistics"),
        "dist": P(distributions.page, title="Probability & Distributions", icon="🔔", url_path="distributions"),
        "prob": P(probability.page, title="Probability and Bayes", icon="🎯", url_path="probability"),
        "normal": P(inference.normal_page, title="Normal Distribution", icon="📐", url_path="normal"),
        "clt": P(sampling.clt_page, title="Sampling & CLT", icon="🎲", url_path="clt"),
        "ci": P(sampling.ci_page, title="Confidence Intervals", icon="📏", url_path="confidence-intervals"),
        "tests": P(inference.test_page, title="Z and t Tests", icon="🧪", url_path="tests"),
        "anim": P(inference.t_animation_page, title="t Curve Animation", icon="🎬", url_path="t-animation"),
        "htests": P(htests.page, title="Statistical Inference", icon="🔬", url_path="statistical-inference"),
        "regression": P(regression.page, title="Regression & Correlation", icon="📉", url_path="regression"),
        "ts": P(timeseries.page, title="Time Series", icon="🕒", url_path="time-series"),
        "visual": P(visual.page, title="Visualization Studio", icon="🎨", url_path="visualization"),
        "guide": P(learn.guide_page, title="Which Test Should I Use?", icon="🧭", url_path="which-test"),
        "notes": P(learn.notes_page, title="Notes, Formulas & Quiz", icon="📝", url_path="notes"),
        "wizard": P(analysis_lab.test_selector_page, title="Test Selector Wizard", icon="🧭", url_path="test-selector"),
        "assume": P(analysis_lab.assumption_page, title="Assumption Checker", icon="✅", url_path="assumptions"),
        "hub": P(learn.sources_page, title="PBS / SBP Data Hub", icon="🇵🇰", url_path="data-hub"),
        "student": P(school.student_page, title="My Classes", icon="🎓", url_path="my-classes"),
        "teacher": P(school.teacher_page, title="Teacher Desk", icon="👩‍🏫", url_path="teacher-desk"),
        "admin": P(account.admin_page, title="Admin Approval Panel", icon="🛡️", url_path="admin"),
        "tutor": P(account.tutor_page, title="Statistics Help Desk", icon="🤖", url_path="ai-tutor"),
    })
    groups = {
        "🔐 Account": ["account"],
        "Start": ["home", "manage_data", "check", "data", "visual"],
        "Analysis Lab": ["wizard", "assume"],
        "Probability & Distributions": ["dist", "prob", "normal"],
        "Sampling & Inference": ["clt", "ci", "tests", "anim", "htests"],
        "Relationships & Time": ["regression", "ts"],
        "Learning": ["guide", "notes", "hub", "tutor"],
        "Classes": ["student", "teacher"],
        "Administration": ["admin"],
    }
    analysis_lab.PAGES.update(PAGES)
    navigation = st.navigation({title: [PAGES[k] for k in keys] for title, keys in groups.items()})
    account.sidebar_status()
    st.sidebar.caption("Student M Statistic · Created with ❤️ by Maryam Qadeer")
    navigation.run()


if __name__ == "__main__":
    main()
