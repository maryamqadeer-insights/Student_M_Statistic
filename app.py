"""
Student M Statistic
Collect. Analyze. Interpret. Discover.
Made with Heart by Maryam Qadeer

Free-first Streamlit application foundation.
Run locally: streamlit run app.py

Optional packages for Excel and statistical tests are listed in requirements.txt.
"""

from __future__ import annotations

import io
import re
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


# ---------------------------------------------------------------------
# Page setup and visual identity
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Student M Statistic",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_NAME = "Student M Statistic"
TAGLINE = "Collect. Analyze. Interpret. Discover."
CREATOR = "Made with Heart by Maryam Qadeer"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f6f8fc; }
    [data-testid="stSidebar"] { background: #111a35; }
    [data-testid="stSidebar"] * { color: #eef2ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 9px; border-radius: 9px; }
    .hero {
        background: linear-gradient(115deg, #14213d 0%, #244b82 55%, #4d63a8 100%);
        border-radius: 22px; padding: 28px 32px; color: white; margin: 2px 0 22px 0;
        box-shadow: 0 12px 30px rgba(28, 54, 100, .13);
    }
    .hero h1 { color: white; font-family: Manrope,sans-serif; font-size: 2.25rem;
        font-weight: 800; margin: 0 0 5px 0; letter-spacing: -.7px; }
    .hero p { color: #e5edff; font-size: 1.02rem; margin: 0; }
    .hero .creator { color: #c8d7ff; font-size: .82rem; margin-top: 13px; }
    .section-kicker { color: #536b96; font-size: .75rem; font-weight: 800;
        letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 3px; }
    .section-title { color: #172746; font-family: Manrope,sans-serif;
        font-size: 1.45rem; font-weight: 800; margin: 0 0 5px 0; }
    .muted { color: #64748b; font-size: .92rem; }
    .feature-card {
        background: white; border: 1px solid #e2e8f3; border-radius: 16px;
        padding: 18px 18px 16px 18px; min-height: 150px;
        box-shadow: 0 4px 14px rgba(28, 48, 82, .035);
    }
    .feature-icon { font-size: 1.55rem; margin-bottom: 7px; }
    .feature-title { color: #1c2d4e; font-size: 1rem; font-weight: 800; margin-bottom: 5px; }
    .feature-copy { color: #64748b; font-size: .84rem; line-height: 1.45; }
    .pill {
        display:inline-block; background:#eaf0ff; color:#31518c;
        padding:4px 9px; border-radius:20px; font-size:.73rem; font-weight:700;
    }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf4; padding: 14px 16px;
        border-radius: 14px; box-shadow: 0 3px 12px rgba(28,48,82,.03);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px; font-weight: 700; min-height: 2.6rem;
    }
    div[data-testid="stDataFrame"] { border: 1px solid #e4eaf4; border-radius: 12px; }
    hr { border-color: #e5eaf2; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
      <div class="pill">STATISTICS • DATA • LEARNING</div>
      <h1>📊 {APP_NAME}</h1>
      <p>{TAGLINE}</p>
      <div class="creator">{CREATOR}</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Session state and demo access
# ---------------------------------------------------------------------
if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "user_name" not in st.session_state:
    st.session_state.user_name = ""
if "dataset" not in st.session_state:
    st.session_state.dataset = None
if "dataset_name" not in st.session_state:
    st.session_state.dataset_name = "No dataset selected"
if "notes" not in st.session_state:
    st.session_state.notes = ""


def credentials():
    """Read optional demo credentials from Streamlit secrets."""
    defaults = {
        "student": {"username": "student", "password": "student123"},
        "teacher": {"username": "maryam", "password": "teacher123"},
    }
    try:
        configured = st.secrets.get("accounts", {})
        for role in ("student", "teacher"):
            if role in configured:
                defaults[role] = {
                    "username": str(configured[role]["username"]),
                    "password": str(configured[role]["password"]),
                }
    except Exception:
        pass
    return defaults


def login_panel():
    st.markdown('<div class="section-kicker">WELCOME</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Sign in to your learning space</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Choose your account type to open the platform.</p>', unsafe_allow_html=True)
    left, right = st.columns([1.05, 1])
    with left:
        role = st.selectbox("Account type", ["Student", "Teacher"])
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Sign in", type="primary", use_container_width=True):
            key = role.lower()
            account = credentials()[key]
            if username == account["username"] and password == account["password"]:
                st.session_state.user_role = key
                st.session_state.user_name = username
                st.rerun()
            else:
                st.error("Username or password is incorrect.")
    with right:
        st.markdown(
            """
            <div class="feature-card">
              <div class="feature-icon">🔐</div>
              <div class="feature-title">Separate learning spaces</div>
              <div class="feature-copy">
                Student and teacher views are separated in this starter version.
                For a public deployment, connect Supabase Authentication and store
                user accounts securely; do not use demo passwords for real users.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Demo access for testing"):
            st.write("Student: `student` / `student123`")
            st.write("Teacher: `maryam` / `teacher123`")
    st.stop()


if st.session_state.user_role is None:
    login_panel()


# ---------------------------------------------------------------------
# Data utilities
# ---------------------------------------------------------------------
def sample_data() -> pd.DataFrame:
    return pd.DataFrame({
        "Student": [f"S{i:02d}" for i in range(1, 21)],
        "Marks": [45, 52, 58, 61, 61, 67, 70, 74, 82, 95,
                  49, 55, 63, 68, 72, 77, 80, 84, 88, 91],
        "Study Hours": [1, 2, 2, 3, 3, 4, 4, 5, 6, 7,
                        1, 2, 3, 3, 4, 5, 5, 6, 6, 7],
        "Section": ["A", "B"] * 10,
    })


def parse_numeric_text(raw: str) -> tuple[list[float], list[str]]:
    valid, invalid = [], []
    for token in re.split(r"[,;\s]+", raw.strip()):
        if not token:
            continue
        try:
            number = float(token.replace(",", ""))
            if not np.isfinite(number):
                invalid.append(token)
            else:
                valid.append(number)
        except ValueError:
            invalid.append(token)
    return valid, invalid


def read_upload(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    raw = uploaded.getvalue()
    if name.endswith(".csv"):
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("The CSV encoding could not be identified.")
    if name.endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(raw))
    raise ValueError("Please upload a CSV or XLSX file.")


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [
        c for c in frame.columns
        if pd.api.types.is_numeric_dtype(frame[c])
        and not pd.api.types.is_bool_dtype(frame[c])
    ]


def descriptive_summary(series: pd.Series) -> pd.DataFrame:
    x = pd.to_numeric(series, errors="coerce").dropna()
    n = len(x)
    if n == 0:
        return pd.DataFrame({"Statistic": [], "Value": []})
    counts = x.value_counts()
    mode_text = "No mode" if counts.max() == 1 else ", ".join(f"{v:g}" for v in x.mode().tolist())
    results = [
        ("Count (n)", n),
        ("Mean", x.mean()),
        ("Median", x.median()),
        ("Mode", mode_text),
        ("Minimum", x.min()),
        ("Maximum", x.max()),
        ("Range", x.max() - x.min()),
        ("First quartile (Q1)", x.quantile(.25)),
        ("Third quartile (Q3)", x.quantile(.75)),
        ("Interquartile range (IQR)", x.quantile(.75) - x.quantile(.25)),
        ("Sample variance", x.var(ddof=1) if n > 1 else np.nan),
        ("Sample standard deviation", x.std(ddof=1) if n > 1 else np.nan),
        ("Skewness", x.skew() if n > 2 and x.nunique() > 1 else np.nan),
        ("Kurtosis (excess)", x.kurt() if n > 3 and x.nunique() > 1 else np.nan),
    ]
    return pd.DataFrame(results, columns=["Statistic", "Value"])


def safe_numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for col in out.columns:
        if out[col].dtype == "object":
            converted = pd.to_numeric(out[col], errors="coerce")
            if converted.notna().sum() >= max(3, int(.8 * out[col].notna().sum())):
                out[col] = converted
    return out


def set_dataset(frame: pd.DataFrame, label: str):
    st.session_state.dataset = frame.copy()
    st.session_state.dataset_name = label


# ---------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 Student M Statistic")
    st.caption(TAGLINE)
    st.divider()
    st.markdown(f"**Signed in:** {st.session_state.user_name}")
    st.markdown(f"**Role:** {st.session_state.user_role.title()}")
    pages = [
        "🏠 Dashboard",
        "🗂️ Data Workspace",
        "📐 Descriptive Statistics",
        "📊 Visualization Studio",
        "🇵🇰 Official Data Sources",
        "📝 Notes & Learning",
    ]
    if st.session_state.user_role == "teacher":
        pages.append("👩‍🏫 Teacher Corner")
    page = st.radio("NAVIGATION", pages, label_visibility="collapsed")
    st.divider()
    if st.button("Sign out", use_container_width=True):
        st.session_state.user_role = None
        st.session_state.user_name = ""
        st.rerun()
    st.caption("Free-first • Built with Python & Streamlit")


# ---------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------
if page == "🏠 Dashboard":
    st.markdown('<div class="section-kicker">YOUR STATISTICS WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">A clear workspace to bring data in, explore it, and understand what it tells you.</p>', unsafe_allow_html=True)

    df = st.session_state.dataset
    a, b, c, d = st.columns(4)
    a.metric("Current dataset", "Loaded" if df is not None else "Not loaded")
    b.metric("Observations", f"{len(df):,}" if df is not None else "—")
    c.metric("Variables", f"{df.shape[1]:,}" if df is not None else "—")
    d.metric("Your space", st.session_state.user_role.title())

    st.markdown("### Start working")
    cards = st.columns(3)
    items = [
        ("🗂️", "Data Workspace", "Enter data manually, upload CSV/Excel, or start with sample data."),
        ("📐", "Descriptive Statistics", "Explore central tendency, dispersion, position and shape."),
        ("📊", "Visualization Studio", "Build histograms, boxplots, bar charts and scatter plots."),
    ]
    for col, (icon, title, desc) in zip(cards, items):
        with col:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                f'<div class="feature-title">{title}</div><div class="feature-copy">{desc}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown("### Your current data")
    if df is None:
        st.info("No dataset is active yet. Open **Data Workspace** to load or enter data.")
        if st.button("Load sample dataset", type="primary"):
            set_dataset(sample_data(), "Student performance sample")
            st.rerun()
    else:
        st.caption(f"Active dataset: {st.session_state.dataset_name}")
        st.dataframe(df.head(8), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# Data workspace
# ---------------------------------------------------------------------
elif page == "🗂️ Data Workspace":
    st.markdown('<div class="section-kicker">STEP 01 • COLLECT</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Data Workspace</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Bring your own data, type observations, or practise with a ready-made dataset.</p>', unsafe_allow_html=True)

    method = st.radio(
        "Choose how to add data",
        ["Sample dataset", "Manual entry", "Upload CSV / Excel"],
        horizontal=True,
    )
    if method == "Sample dataset":
        st.info("Practice dataset: student marks, study hours and section. These values are illustrative.")
        if st.button("Use sample dataset", type="primary"):
            set_dataset(sample_data(), "Student performance sample")
            st.success("Sample dataset loaded.")
        st.dataframe(sample_data(), use_container_width=True, hide_index=True)

    elif method == "Manual entry":
        st.caption("Create a small table below. Add or remove rows and columns in the editor.")
        starter = pd.DataFrame({
            "Observation": [1, 2, 3, 4, 5],
            "Value": [12.0, 15.0, 18.0, 16.0, 21.0],
        })
        edited = st.data_editor(
            starter, num_rows="dynamic", use_container_width=True, key="manual_editor"
        )
        label = st.text_input("Dataset name", "My manually entered data")
        if st.button("Save this dataset", type="primary"):
            if edited.empty or len(edited.columns) == 0:
                st.error("Please enter at least one column and one row.")
            else:
                set_dataset(edited, label.strip() or "Manual dataset")
                st.success("Your data is now active in the workspace.")

    else:
        uploaded = st.file_uploader("Choose a CSV or Excel (.xlsx) file", type=["csv", "xlsx"])
        if uploaded is not None:
            try:
                preview = read_upload(uploaded)
                st.write("File preview")
                st.dataframe(preview.head(12), use_container_width=True, hide_index=True)
                st.caption(f"{len(preview):,} rows • {len(preview.columns):,} columns")
                if st.button("Use uploaded dataset", type="primary"):
                    set_dataset(preview, uploaded.name)
                    st.success("Uploaded dataset is now active.")
            except Exception as exc:
                st.error(f"Could not read this file: {exc}")

    st.divider()
    active = st.session_state.dataset
    if active is not None:
        st.markdown("### Active dataset • clean and inspect")
        st.caption(st.session_state.dataset_name)
        cleaned = safe_numeric_frame(active)
        missing = int(cleaned.isna().sum().sum())
        x1, x2, x3 = st.columns(3)
        x1.metric("Rows", f"{len(cleaned):,}")
        x2.metric("Columns", f"{len(cleaned.columns):,}")
        x3.metric("Missing cells", f"{missing:,}")
        with st.expander("Inspect complete dataset", expanded=True):
            st.dataframe(cleaned, use_container_width=True, hide_index=True)
        left, right = st.columns(2)
        with left:
            if st.button("Drop rows with missing values", use_container_width=True):
                set_dataset(cleaned.dropna().reset_index(drop=True), st.session_state.dataset_name)
                st.rerun()
        with right:
            csv = cleaned.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download current data as CSV",
                data=csv,
                file_name="student_m_statistic_data.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.caption("Note: cleaning changes are applied only when you choose the cleaning action.")


# ---------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------
elif page == "📐 Descriptive Statistics":
    st.markdown('<div class="section-kicker">STEP 02 • ANALYZE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Summarise your dataset and understand its centre, spread and shape.</p>', unsafe_allow_html=True)

    df = st.session_state.dataset
    if df is None:
        st.warning("Load a dataset first in Data Workspace.")
    else:
        st.caption(f"Dataset: {st.session_state.dataset_name}")
        col = st.selectbox("Select a variable", list(df.columns))
        series = df[col].dropna()
        if series.empty:
            st.warning("This variable has no non-missing observations.")
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            summary = descriptive_summary(series)
            n = len(series)
            mean = series.mean()
            median = series.median()
            mode = series.mode().tolist()
            q1, q3 = series.quantile([.25, .75])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean", f"{mean:,.3f}")
            m2.metric("Median", f"{median:,.3f}")
            m3.metric("Std. deviation", f"{series.std(ddof=1):,.3f}" if n > 1 else "—")
            m4.metric("Valid observations", f"{n:,}")
            left, right = st.columns([1, 1.25])
            with left:
                st.markdown("### Complete summary")
                display = summary.copy()
                display["Value"] = display["Value"].apply(
                    lambda v: f"{v:,.4f}".rstrip("0").rstrip(".") if isinstance(v, (int, float, np.number)) and pd.notna(v) else str(v)
                )
                st.dataframe(display, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download statistics (CSV)",
                    summary.to_csv(index=False).encode("utf-8"),
                    "descriptive_statistics.csv",
                    "text/csv",
                )
            with right:
                st.markdown("### Distribution")
                tab1, tab2, tab3 = st.tabs(["Histogram", "Boxplot", "Density"])
                with tab1:
                    bins = st.slider("Histogram bins", 3, 40, 10)
                    fig = px.histogram(series, nbins=bins, labels={"value": col}, title=f"Distribution of {col}")
                    fig.update_layout(bargap=.08)
                    st.plotly_chart(fig, use_container_width=True)
                with tab2:
                    st.plotly_chart(px.box(y=series, points="all", title=f"Boxplot of {col}"), use_container_width=True)
                with tab3:
                    st.plotly_chart(px.histogram(series, histnorm="probability density", marginal="rug",
                                                title=f"Density view of {col}"), use_container_width=True)
            st.markdown("### Interpretation")
            st.write(f"There are **{n}** valid observations. The mean is **{mean:.3f}** and the median is **{median:.3f}**.")
            if mean > median:
                st.info("The mean is greater than the median. This can be consistent with right-skewness; inspect the graph before concluding.")
            elif mean < median:
                st.info("The mean is less than the median. This can be consistent with left-skewness; inspect the graph before concluding.")
            else:
                st.info("The mean and median are equal in this sample.")
            st.caption("Statistics describe the selected data. They do not, by themselves, establish causation or population-wide conclusions.")
        else:
            freq = series.astype(str).value_counts(dropna=False).rename_axis("Category").reset_index(name="Frequency")
            freq["Percent"] = (100 * freq["Frequency"] / len(series)).round(2)
            st.markdown("### Frequency distribution")
            st.dataframe(freq, use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(freq, x="Category", y="Frequency", text="Frequency",
                                   title=f"Frequency of {col}"), use_container_width=True)
            st.download_button("Download frequency table", freq.to_csv(index=False).encode("utf-8"),
                               "frequency_table.csv", "text/csv")


# ---------------------------------------------------------------------
# Visualization studio
# ---------------------------------------------------------------------
elif page == "📊 Visualization Studio":
    st.markdown('<div class="section-kicker">STEP 03 • VISUALIZE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Visualization Studio</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Choose a chart, select variables and explore patterns in your data.</p>', unsafe_allow_html=True)

    df = st.session_state.dataset
    if df is None:
        st.warning("Load a dataset first in Data Workspace.")
    else:
        numeric = numeric_columns(df)
        chart_type = st.selectbox(
            "Choose visualization",
            ["Histogram", "Boxplot", "Bar chart", "Scatter plot", "Line chart", "Correlation heatmap"],
        )
        if chart_type == "Histogram":
            y = st.selectbox("Numeric variable", numeric) if numeric else None
            if y:
                bins = st.slider("Bins", 3, 40, 10)
                st.plotly_chart(px.histogram(df, x=y, nbins=bins, marginal="box",
                                             title=f"Histogram: {y}"), use_container_width=True)
            else:
                st.info("This chart requires at least one numeric variable.")
        elif chart_type == "Boxplot":
            y = st.selectbox("Numeric variable", numeric) if numeric else None
            groups = ["(No grouping)"] + [c for c in df.columns if c != y]
            group = st.selectbox("Optional grouping variable", groups)
            if y:
                fig = px.box(df, y=y, x=None if group == "(No grouping)" else group,
                             points="all", title=f"Boxplot: {y}")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("This chart requires at least one numeric variable.")
        elif chart_type == "Bar chart":
            cat = st.selectbox("Category variable", list(df.columns))
            counts = df[cat].astype(str).value_counts().reset_index()
            counts.columns = [cat, "Frequency"]
            st.plotly_chart(px.bar(counts, x=cat, y="Frequency", text="Frequency",
                                   title=f"Frequency by {cat}"), use_container_width=True)
        elif chart_type == "Scatter plot":
            if len(numeric) >= 2:
                xcol, ycol = st.columns(2)
                xvar = xcol.selectbox("X variable", numeric, index=0)
                yvar = ycol.selectbox("Y variable", numeric, index=1)
                color = st.selectbox("Colour by (optional)", ["None"] + [c for c in df.columns if c not in [xvar, yvar]])
                fig = px.scatter(df, x=xvar, y=yvar, color=None if color == "None" else color,
                                 trendline="ols" if scipy_stats is not None else None,
                                 title=f"{yvar} against {xvar}")
                st.plotly_chart(fig, use_container_width=True)
                corr = df[[xvar, yvar]].corr().iloc[0, 1]
                st.metric("Pearson correlation (r)", f"{corr:.4f}" if pd.notna(corr) else "Not available")
            else:
                st.info("A scatter plot requires at least two numeric variables.")
        elif chart_type == "Line chart":
            xvar = st.selectbox("X variable (often time or sequence)", list(df.columns))
            if numeric:
                yvar = st.selectbox("Y variable", numeric)
                st.plotly_chart(px.line(df, x=xvar, y=yvar, markers=True,
                                        title=f"{yvar} across {xvar}"), use_container_width=True)
            else:
                st.info("A line chart requires a numeric Y variable.")
        elif chart_type == "Correlation heatmap":
            if len(numeric) >= 2:
                corr = df[numeric].corr(numeric_only=True)
                fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                                zmin=-1, zmax=1, title="Pearson correlation matrix")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("A correlation heatmap requires at least two numeric variables.")


# ---------------------------------------------------------------------
# Official data sources
# ---------------------------------------------------------------------
elif page == "🇵🇰 Official Data Sources":
    st.markdown('<div class="section-kicker">OFFICIAL SECONDARY DATA</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Pakistan Data Sources</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Open official data portals, download a dataset, then upload it into this workspace to manipulate and analyze it here.</p>', unsafe_allow_html=True)

    st.markdown("### Pakistan Bureau of Statistics (PBS)")
    st.markdown(
        """
        <div class="feature-card">
          <div class="feature-icon">🇵🇰</div>
          <div class="feature-title">Pakistan Bureau of Statistics</div>
          <div class="feature-copy">Official statistics including prices, CPI, labour force, population, agriculture, trade and national accounts.</div>
          <br><a href="https://www.pbs.gov.pk/" target="_blank">Open PBS official website ↗</a>
          &nbsp; • &nbsp; <a href="https://www.pbs.gov.pk/content/price-statistics" target="_blank">Price statistics ↗</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### State Bank of Pakistan (SBP)")
    st.markdown(
        """
        <div class="feature-card">
          <div class="feature-icon">🏦</div>
          <div class="feature-title">State Bank of Pakistan</div>
          <div class="feature-copy">Official economic, monetary, banking, exchange-rate and financial time-series data.</div>
          <br><a href="https://easydata.sbp.org.pk/" target="_blank">Open SBP EasyData ↗</a>
          &nbsp; • &nbsp; <a href="https://www.sbp.org.pk/" target="_blank">Open SBP website ↗</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Data workflow: (1) open the official portal, (2) download CSV/Excel where available, "
        "(3) return to Data Workspace and upload it, (4) clean, filter, calculate and visualize "
        "the same dataset inside Student M Statistic."
    )
    st.warning(
        "Direct automated PBS/SBP fetching is not switched on in this starter file. "
        "A reliable live connector needs a verified API or stable download endpoint for each dataset; "
        "this avoids silently importing outdated or incorrectly structured data."
    )


# ---------------------------------------------------------------------
# Notes and learning
# ---------------------------------------------------------------------
elif page == "📝 Notes & Learning":
    st.markdown('<div class="section-kicker">LEARN • REVISE • SAVE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Notes & Learning</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">Keep short study notes alongside your statistics practice.</p>', unsafe_allow_html=True)
    st.session_state.notes = st.text_area(
        "My statistics notes",
        value=st.session_state.notes,
        height=220,
        placeholder="Write definitions, formulas, interpretations or questions here...",
    )
    st.download_button(
        "Download my notes",
        data=st.session_state.notes.encode("utf-8"),
        file_name="student_m_statistic_notes.txt",
        mime="text/plain",
    )
    st.markdown("### Quick reference")
    with st.expander("Measures of central tendency"):
        st.write("Mean: sum of observations divided by the number of observations.")
        st.latex(r"\\bar{x}=\\frac{\\sum_{i=1}^{n}x_i}{n}")
        st.write("Median: the middle value after sorting the observations.")
        st.write("Mode: the most frequently occurring value(s).")
    with st.expander("Measures of dispersion"):
        st.write("Range: maximum minus minimum.")
        st.latex(r"\\text{Range}=x_{\\max}-x_{\\min}")
        st.write("Sample variance and sample standard deviation describe spread around the sample mean.")
        st.latex(r"s^2=\\frac{\\sum_{i=1}^{n}(x_i-\\bar{x})^2}{n-1}")
    with st.expander("Correlation"):
        st.write("Pearson's correlation describes the strength and direction of a linear association between two numeric variables. Correlation does not prove causation.")
        st.latex(r"-1\\leq r\\leq 1")


# ---------------------------------------------------------------------
# Teacher corner
# ---------------------------------------------------------------------
elif page == "👩‍🏫 Teacher Corner":
    st.markdown('<div class="section-kicker">TEACHER WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Teacher Corner</div>', unsafe_allow_html=True)
    st.markdown('<p class="muted">A simple starting space for preparing class material and reviewing sample datasets.</p>', unsafe_allow_html=True)
    st.info("Teacher access is currently a role-based demonstration. Connect Supabase Authentication and database policies before using this with real student accounts.")
    st.markdown("### Teaching resources")
    st.write("- Prepare notes and examples for statistics topics.")
    st.write("- Share practice datasets with students.")
    st.write("- Demonstrate descriptive analysis and graphs.")
    st.write("- Introduce interpretation, assumptions and responsible conclusions.")
    if st.session_state.dataset is not None:
        st.markdown("### Active dataset overview")
        st.dataframe(st.session_state.dataset.head(10), use_container_width=True, hide_index=True)
        st.download_button(
            "Download active dataset for class",
            st.session_state.dataset.to_csv(index=False).encode("utf-8"),
            "class_dataset.csv",
            "text/csv",
        )


# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------
st.divider()
st.markdown(
    f"<div style='text-align:center;color:#718096;font-size:.82rem;padding:8px 0 18px 0;'>"
    f"<b>{APP_NAME}</b> · {TAGLINE}<br>{CREATOR}</div>",
    unsafe_allow_html=True,
)
