"""Student M Statistic — integrated free-first statistics learning platform.

Run:
    pip install -r requirements.txt
    streamlit run app.py

PBS/SBP files:
    Put verified official CSV/XLSX files in data/pbs/ or data/sbp/.
    The app loads these files into the in-app analysis workspace.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import clean
import inference

APP_NAME = "Student M Statistic"
TAGLINE = "Collect. Analyze. Interpret. Discover."
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title=APP_NAME, page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif}
.stApp {background:#f5f7fb}
[data-testid="stSidebar"] {background:#14213d}
[data-testid="stSidebar"] * {color:#eef3ff}
.hero {background:linear-gradient(115deg,#14213d,#244b82 58%,#5b66ad);
 color:white;border-radius:20px;padding:25px 30px;margin-bottom:20px}
.hero h1 {color:white;font-family:Manrope,sans-serif;font-size:2.1rem;margin:0;font-weight:800}
.hero p {color:#e5edff;margin:5px 0 0}
.hero small {color:#cbd8f5}
.kicker {color:#55719f;font-size:.74rem;font-weight:800;letter-spacing:1.5px}
h2,h3 {font-family:Manrope,sans-serif;color:#1b2d4d}
div[data-testid="stMetric"] {background:white;border:1px solid #e4eaf3;border-radius:13px;padding:12px}
div[data-testid="stDataFrame"] {border:1px solid #e4eaf3;border-radius:12px}
.stButton>button,.stDownloadButton>button {border-radius:10px;font-weight:700}
.info-card {background:white;border:1px solid #e3eaf4;border-radius:15px;padding:16px;min-height:125px}
.info-card b {color:#1e355d}.info-card p {color:#63738b;font-size:.88rem}
footer {visibility:hidden}
</style>
""", unsafe_allow_html=True)

st.markdown(
    f'<div class="hero"><h1>📊 {APP_NAME}</h1>'
    f'<p>{TAGLINE}</p><small>Made with Heart by Maryam Qadeer</small></div>',
    unsafe_allow_html=True,
)

# ----------------------------- State ---------------------------------
defaults = {
    "data": None, "data_name": "No dataset loaded", "clean_report": None,
    "notes": "", "history": [], "role": "Student",
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def active_data():
    return st.session_state.data


def save_data(df: pd.DataFrame, name: str):
    st.session_state.data = df.copy()
    st.session_state.data_name = name
    st.session_state.history.append(f"Loaded {name} ({len(df)} rows × {len(df.columns)} columns)")


def need_data():
    df = active_data()
    if df is None:
        st.warning("First load data from **Data Workspace**.")
        return None
    if df.empty:
        st.warning("The active dataset is empty.")
        return None
    return df


def num_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]


def download_csv(df, filename, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"),
                       filename, "text/csv")


def fmt(v, digits=4):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "Not available"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return f"{v:,.{digits}f}"
    return str(v)


def sample_frame():
    rng = np.random.default_rng(42)
    n = 50
    hours = np.round(rng.uniform(1, 8, n), 1)
    marks = np.clip(np.round(35 + hours * 7 + rng.normal(0, 8, n), 0), 0, 100)
    return pd.DataFrame({
        "Student_ID": [f"ST{i:03d}" for i in range(1, n + 1)],
        "Marks": marks.astype(int),
        "Study_Hours": hours,
        "Section": rng.choice(["A", "B"], n),
    })


def load_uploaded(upload):
    raw = upload.getvalue()
    if upload.name.lower().endswith(".csv"):
        errors = []
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", encoding=enc)
            except Exception as e:
                errors.append(str(e))
        raise ValueError(errors[-1])
    return pd.read_excel(io.BytesIO(raw))


PBS_MONTHLY_CSV = """Month,National_CPI_YoY,National_CPI_MoM,Urban_CPI_YoY,Urban_CPI_MoM,Rural_CPI_YoY,Rural_CPI_MoM,Urban_Food_CPI_YoY,Urban_Food_CPI_MoM,Rural_Food_CPI_YoY,Rural_Food_CPI_MoM,Urban_NonFood_CPI_YoY,Urban_NonFood_CPI_MoM,Rural_NonFood_CPI_YoY,Rural_NonFood_CPI_MoM,SPI_YoY,SPI_MoM,WPI_YoY,WPI_MoM
Feb-25,1.5,-0.8,1.8,-0.7,1.1,-1.1,-0.9,-1.8,-4.3,-2.5,3.6,0.1,6.6,0.3,-0.2,-1.6,-0.7,-0.2
Mar-25,0.7,0.9,1.2,0.8,0.0,1.1,-1.7,1.6,-5.4,1.6,3.1,0.2,5.6,0.5,-2.3,-0.1,-1.6,0.3
Apr-25,0.3,-0.8,0.5,-0.7,-0.1,-1.0,-1.9,-1.6,-4.6,-1.8,2.2,-0.1,4.4,-0.4,-3.6,-2.1,-2.2,-1.3
May-25,3.5,-0.2,3.5,0.1,3.4,-0.5,-5.3,0.6,2.1,-1.0,2.4,-0.3,4.6,-0.1,-0.6,-1.0,0.4,0.0
June-25,3.2,0.2,3.0,0.1,3.6,0.5,4.2,-0.6,2.4,0.1,2.2,0.5,4.7,0.8,-1.9,0.0,0.6,0.6
July-25,4.1,2.9,4.4,3.4,3.5,2.2,2.2,2.4,1.5,2.7,5.9,4.1,5.4,1.6,-0.9,3.1,-0.5,1.2
Aug-25,3.1,-0.6,3.5,-0.7,2.5,-0.5,-0.5,-1.3,-0.5,-0.7,6.1,-0.3,5.3,-0.3,2.6,3.2,-1.0,-0.2
Sep-25,5.8,2.1,5.7,1.6,5.9,2.8,4.4,4.0,6.0,5.5,6.5,0.1,5.8,0.4,4.5,2.0,0.6,0.5
Oct-25,6.2,1.7,6.0,1.4,6.6,2.1,4.5,1.7,6.8,3.0,7.0,1.1,6.4,1.3,4.8,0.9,1.1,0.5
Nov-25,6.1,0.4,6.1,0.5,6.3,0.2,5.0,0.3,5.9,-0.7,6.7,0.7,6.7,1.0,4.2,0.4,1.1,-0.2
Dec-25,5.6,-0.4,5.8,-0.4,5.4,-0.6,3.2,-1.7,3.8,-1.9,7.5,0.5,6.9,0.7,2.5,-0.8,0.6,-0.9
Jan-26,5.8,0.4,5.8,0.2,5.8,0.6,3.3,-0.2,4.7,0.4,7.4,0.5,6.9,0.8,3.3,-0.8,0.2,-0.2
Feb-26,7.0,0.3,6.8,0.3,7.3,0.3,4.4,-0.8,6.8,-0.5,8.3,0.9,7.7,1.0,4.8,-0.1,1.0,0.7
Mar-26,7.3,1.2,7.4,1.3,7.2,1.0,2.9,0.1,4.5,-0.6,10.3,2.1,9.7,2.4,5.6,0.7,6.7,5.9
Apr-26,10.9,2.5,11.1,2.7,10.6,2.1,6.9,2.3,7.3,0.9,13.8,3.0,13.6,3.2,10.1,2.0,13.6,5.1
May-26,11.7,0.5,11.8,0.7,11.5,0.3,6.5,0.2,8.5,0.2,15.2,1.0,14.2,0.4,12.0,0.7,12.7,-0.8
June-26,11.1,-0.3,11.2,-0.5,10.9,0.0,8.2,1.0,9.4,0.9,13.1,-1.4,12.3,-0.9,12.8,0.7,10.7,-1.2
July-26,9.2,1.2,8.7,1.2,9.9,1.2,9.6,3.7,10.2,3.4,8.2,-0.4,9.7,-0.7,12.0,2.4,9.4,0.0
Aug-26,11.1,1.2,10.4,0.9,12.2,1.6,12.1,1.0,13.2,2.1,9.4,0.9,11.3,1.1,9.5,0.9,11.8,2.0
Sep-26,10.3,1.3,10.1,1.3,10.5,1.2,8.1,0.2,7.7,0.3,11.5,2.0,13.1,2.1,8.4,1.0,13.3,1.9
Oct-26,9.6,1.1,9.5,0.8,9.8,1.5,7.8,1.5,7.1,2.5,10.6,0.4,12.3,0.6,8.7,1.3,13.8,0.9
Nov-26,9.7,0.5,9.3,0.3,10.4,0.8,8.7,1.1,9.4,1.5,9.6,-0.2,11.4,0.2,9.2,0.9,13.0,-0.9
"""


def bundled_pbs_monthly():
    """PBS Table 1.a monthly percentage changes, Feb 2025–Nov 2026."""
    return pd.read_csv(io.StringIO(PBS_MONTHLY_CSV))


def local_official_files(source):
    folder = DATA_DIR / source.lower()
    folder.mkdir(parents=True, exist_ok=True)
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in (".csv", ".xlsx", ".xls")])


def interpretation(series):
    x = pd.to_numeric(series, errors="coerce").dropna()
    if len(x) == 0:
        return ["No valid numeric observations are available."]
    out = [f"There are {len(x)} valid observations.",
           f"The sample mean is {x.mean():.3f}; the median is {x.median():.3f}."]
    if x.mean() > x.median():
        out.append("Mean exceeds median; this can indicate right-skewness. Confirm with a graph and skewness statistic.")
    elif x.mean() < x.median():
        out.append("Mean is below median; this can indicate left-skewness. Confirm with a graph and skewness statistic.")
    else:
        out.append("Mean and median are equal in this dataset.")
    if x.nunique() > 1:
        sk = x.skew()
        if sk > .5:
            out.append(f"Skewness ({sk:.3f}) suggests a longer right tail.")
        elif sk < -.5:
            out.append(f"Skewness ({sk:.3f}) suggests a longer left tail.")
        else:
            out.append(f"Skewness ({sk:.3f}) is relatively close to zero.")
    out.append("These are descriptive observations, not proof of causation or population-wide claims.")
    return out


# ----------------------------- Sidebar --------------------------------
with st.sidebar:
    st.markdown("## 📊 Student M Statistic")
    st.caption(TAGLINE)
    st.divider()
    st.session_state.role = st.selectbox("Workspace view", ["Student", "Teacher"])
    pages = [
        "🏠 Dashboard", "🗂️ Data Workspace", "🧹 Data Cleaning",
        "📐 Descriptive Statistics", "📊 Visualization Studio",
        "🎲 Probability & Distributions", "🧪 Hypothesis Testing",
        "📏 Confidence Intervals", "🎯 Sampling & CLT",
        "📈 Regression & Correlation", "🕒 Time Series",
        "🇵🇰 PBS / SBP Data", "🤖 Statistics Assistant",
        "📝 Notes & Learning",
    ]
    if st.session_state.role == "Teacher":
        pages.append("👩‍🏫 Teacher Corner")
    page = st.radio("NAVIGATION", pages, label_visibility="collapsed")
    st.divider()
    if active_data() is not None:
        st.success(f"Active: {st.session_state.data_name}")
        st.caption(f"{len(active_data())} rows · {len(active_data().columns)} columns")
    else:
        st.caption("No active dataset")
    st.caption("Free-first • Streamlit + Python")


# ----------------------------- Dashboard ------------------------------
if page == "🏠 Dashboard":
    st.markdown('<div class="kicker">YOUR STATISTICS WORKSPACE</div>', unsafe_allow_html=True)
    st.title("Dashboard")
    st.write("A connected workflow: bring data in, clean it, analyze it, visualize it and explain the results.")
    df = active_data()
    a, b, c, d = st.columns(4)
    a.metric("Dataset", "Loaded" if df is not None else "Not loaded")
    b.metric("Observations", f"{len(df):,}" if df is not None else "—")
    c.metric("Variables", f"{len(df.columns):,}" if df is not None else "—")
    d.metric("Workspace", st.session_state.role)
    st.markdown("### Learning and analysis modules")
    modules = [
        ("🗂️ Data Workspace", "Manual entry, CSV, Excel and sample data."),
        ("🧹 Data Cleaning", "Automatic cleaning suggestions and controlled cleaning."),
        ("📐 Descriptive Statistics", "Centre, spread, quartiles, shape and interpretation."),
        ("🎲 Probability & Distributions", "Normal, t, binomial, Poisson, exponential, uniform, chi-square and F."),
        ("🧪 Hypothesis Testing", "Z, t, chi-square, F and one-way ANOVA with p-values."),
        ("🎯 Sampling & CLT", "Sampling distribution simulation and standard error."),
        ("📏 Confidence Intervals", "Mean and proportion intervals."),
        ("📈 Regression & Correlation", "Simple/multiple OLS, diagnostics and correlation."),
    ]
    cols = st.columns(4)
    for i, (title, desc) in enumerate(modules):
        with cols[i % 4]:
            st.markdown(f'<div class="info-card"><b>{title}</b><p>{desc}</p></div>', unsafe_allow_html=True)
    st.markdown("### Current data preview")
    if df is None:
        st.info("Start by opening Data Workspace. A 50-row practice dataset is available.")
        if st.button("Load practice dataset", type="primary"):
            save_data(sample_frame(), "Practice student performance (synthetic)")
            st.rerun()
    else:
        st.caption(st.session_state.data_name)
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)


# ----------------------------- Data Workspace -------------------------
elif page == "🗂️ Data Workspace":
    st.markdown('<div class="kicker">STEP 01 • COLLECT</div>', unsafe_allow_html=True)
    st.title("Data Workspace")
    method = st.radio("Choose data input method",
                      ["Manual editable table", "Upload CSV / Excel", "Sample data"],
                      horizontal=True)
    if method == "Manual editable table":
        st.write("Enter values directly in the grid, or paste a complete CSV / tab-separated table below. The first row must contain variable names.")
        if "manual_data_editor" not in st.session_state:
            st.session_state.manual_data_editor = pd.DataFrame(columns=["Variable_1", "Variable_2"])

        with st.expander("Paste data from Excel, Google Sheets, or CSV", expanded=True):
            pasted = st.text_area(
                "Paste table (comma-separated CSV or tab-separated cells)",
                key="manual_paste_text", height=130,
                placeholder="Gender,Result\nMale,Pass\nFemale,Fail"
            )
            if st.button("Parse pasted data into editable columns", key="parse_manual_paste"):
                if not pasted.strip():
                    st.warning("Paste some data first.")
                else:
                    try:
                        # Auto-detect comma, tab, semicolon or pipe delimiters.
                        parsed = pd.read_csv(io.StringIO(pasted.strip()), sep=None, engine="python")
                        if parsed.shape[1] < 2:
                            st.error("Only one column was detected. Check that your data has commas or tabs between variables, and a header row.")
                        elif parsed.empty:
                            st.error("No observation rows were found. Include a header row and at least one data row.")
                        else:
                            st.session_state.manual_data_editor = parsed
                            st.success(f"Detected {len(parsed)} rows and {len(parsed.columns)} variables. Review the editable table below.")
                            st.rerun()
                    except Exception as exc:
                        st.error(f"Could not parse pasted data: {exc}")

        st.caption("Tip: Copy a rectangular range from Excel/Sheets and paste it here, or paste CSV text with commas. Do not paste the whole CSV into a single grid cell.")
        st.markdown("**Editable data grid**")
        edited = st.data_editor(
            st.session_state.manual_data_editor,
            num_rows="dynamic", use_container_width=True,
            key="editable_data_" + "_".join(map(str, st.session_state.manual_data_editor.columns)), hide_index=True,
            column_config={c: st.column_config.TextColumn(c) for c in st.session_state.manual_data_editor.columns}
        )

        c_add, c_remove = st.columns([2, 3])
        with c_add:
            new_col = st.text_input("New variable name", key="manual_new_column", placeholder="e.g. Age")
            if st.button("Add column", key="manual_add_column"):
                clean_name = new_col.strip()
                if not clean_name:
                    st.warning("Enter a variable name first.")
                elif clean_name in edited.columns:
                    st.warning("That variable name already exists.")
                else:
                    updated = edited.copy()
                    updated[clean_name] = pd.NA
                    st.session_state.manual_data_editor = updated
                    st.rerun()
        with c_remove:
            if len(edited.columns) > 1:
                remove_col = st.selectbox("Remove variable", list(edited.columns), key="manual_remove_column_select")
                if st.button("Remove selected column", key="manual_remove_column"):
                    updated = edited.drop(columns=[remove_col])
                    st.session_state.manual_data_editor = updated
                    st.rerun()

        label = st.text_input("Dataset name", "Manually entered dataset")
        if st.button("Save data to workspace", type="primary"):
            # Remove completely blank rows while preserving legitimate zero values.
            cleaned_entry = edited.dropna(how="all").copy()
            if cleaned_entry.empty or cleaned_entry.dropna(how="all").shape[1] == 0:
                st.error("Enter at least one observation before saving.")
            elif len(cleaned_entry.columns) < 1:
                st.error("Add at least one variable column.")
            else:
                # Convert numeric-looking columns without forcing categorical text to numbers.
                for col in cleaned_entry.columns:
                    converted = pd.to_numeric(cleaned_entry[col], errors="coerce")
                    nonblank = cleaned_entry[col].notna() & cleaned_entry[col].astype(str).str.strip().ne("")
                    if nonblank.any() and converted[nonblank].notna().all():
                        cleaned_entry[col] = converted
                save_data(cleaned_entry, label.strip() or "Manual dataset")
                st.success(f"Saved {len(cleaned_entry)} observations and {len(cleaned_entry.columns)} variables to the active workspace.")
    elif method == "Upload CSV / Excel":
        uploaded = st.file_uploader("Choose CSV or Excel file", type=["csv", "xlsx", "xls"])
        if uploaded:
            try:
                preview = load_uploaded(uploaded)
                st.caption(f"Preview: {len(preview)} rows × {len(preview.columns)} columns")
                st.dataframe(preview.head(15), use_container_width=True, hide_index=True)
                if st.button("Import and automatically clean", type="primary"):
                    cleaned, report = clean.auto_clean(preview)
                    save_data(cleaned, uploaded.name)
                    st.session_state.clean_report = report
                    st.success("File imported and basic automatic cleaning completed.")
                    st.json(report)
            except Exception as exc:
                st.error(f"Unable to read this file: {exc}")
    else:
        st.info("This is synthetic practice data, not official survey data.")
        preview = sample_frame()
        st.dataframe(preview, use_container_width=True, hide_index=True)
        if st.button("Use 50-row practice dataset", type="primary"):
            save_data(preview, "Synthetic student performance practice data")
            st.success("Practice data loaded.")
    df = active_data()
    if df is not None:
        st.divider()
        st.subheader("Active dataset")
        st.caption(st.session_state.data_name)
        st.dataframe(df, use_container_width=True, hide_index=True)
        download_csv(df, "active_dataset.csv", "Download active dataset as CSV")


# ----------------------------- Data Cleaning --------------------------
elif page == "🧹 Data Cleaning":
    st.markdown('<div class="kicker">STEP 02 • PREPARE</div>', unsafe_allow_html=True)
    st.title("Data Cleaning & Preparation")
    df = need_data()
    if df is not None:
        report = clean.quality_report(df)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", len(df))
        m2.metric("Columns", len(df.columns))
        m3.metric("Missing cells", int(df.isna().sum().sum()))
        m4.metric("Duplicate rows", int(df.duplicated().sum()))
        st.subheader("Data quality report")
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.caption("Automatic import cleaning standardizes column names, trims text, converts common numeric strings and removes fully blank rows. It does not silently delete outliers or impute missing observations.")
        st.subheader("Choose cleaning actions")
        missing_action = st.selectbox("Missing values", ["Keep missing values", "Drop rows with any missing values", "Fill numeric with median and text with mode"])
        duplicate_action = st.checkbox("Remove duplicate rows", value=True)
        trim_text = st.checkbox("Trim spaces in text fields", value=True)
        apply = st.button("Apply selected cleaning", type="primary")
        if apply:
            result = df.copy()
            if trim_text:
                result = clean.trim_text(result)
            if duplicate_action:
                result = result.drop_duplicates()
            if missing_action == "Drop rows with any missing values":
                result = result.dropna()
            elif missing_action.startswith("Fill"):
                result = clean.fill_missing(result)
            result = result.reset_index(drop=True)
            save_data(result, st.session_state.data_name + " (cleaned)")
            st.success("Selected cleaning actions applied.")
            st.dataframe(result, use_container_width=True, hide_index=True)
            download_csv(result, "cleaned_dataset.csv", "Download cleaned data")
        st.subheader("Outlier inspection (IQR rule)")
        numeric = num_cols(df)
        if numeric:
            col = st.selectbox("Numeric variable to inspect", numeric)
            x = pd.to_numeric(df[col], errors="coerce").dropna()
            q1, q3 = x.quantile([.25, .75])
            iqr = q3 - q1
            flagged = x[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)]
            st.write(f"Potential outliers: **{len(flagged)}**. These are flags for review, not automatic errors.")
            if len(flagged):
                st.dataframe(flagged.rename("Potential outlier").reset_index(), use_container_width=True)


# ----------------------------- Descriptive ----------------------------
elif page == "📐 Descriptive Statistics":
    st.markdown('<div class="kicker">STEP 03 • DESCRIBE</div>', unsafe_allow_html=True)
    st.title("Descriptive Statistics")
    df = need_data()
    if df is not None:
        variable = st.selectbox("Select a variable", list(df.columns))
        x = df[variable].dropna()
        if pd.api.types.is_numeric_dtype(x) and len(x):
            result = inference.descriptive_stats(x)
            st.dataframe(result, use_container_width=True, hide_index=True)
            st.markdown("### Visual summary")
            left, right = st.columns(2)
            with left:
                st.plotly_chart(px.histogram(x=x, nbins=st.slider("Histogram bins", 3, 40, 10),
                                             title=f"Distribution of {variable}"), use_container_width=True)
            with right:
                st.plotly_chart(px.box(y=x, points="all", title=f"Boxplot of {variable}"), use_container_width=True)
            st.markdown("### Step-by-step interpretation")
            for line in interpretation(x):
                st.write("• " + line)
            download_csv(result, "descriptive_statistics.csv", "Download descriptive statistics")
        else:
            freq = inference.frequency_table(x.astype(str))
            st.dataframe(freq, use_container_width=True, hide_index=True)
            st.plotly_chart(px.bar(freq, x="Category", y="Frequency", title=f"Frequency: {variable}"),
                            use_container_width=True)
            download_csv(freq, "frequency_table.csv", "Download frequency table")


# ----------------------------- Visualization -------------------------
elif page == "📊 Visualization Studio":
    st.markdown('<div class="kicker">STEP 04 • VISUALIZE</div>', unsafe_allow_html=True)
    st.title("Visualization Studio")
    df = need_data()
    if df is not None:
        numeric = num_cols(df)
        kind = st.selectbox("Chart type", ["Histogram", "Boxplot", "Bar chart", "Scatter plot",
                                           "Line chart", "Correlation heatmap"])
        if kind == "Histogram" and numeric:
            var = st.selectbox("Variable", numeric)
            bins = st.slider("Bins", 3, 50, 12)
            st.plotly_chart(px.histogram(df, x=var, nbins=bins, marginal="box"), use_container_width=True)
        elif kind == "Boxplot" and numeric:
            var = st.selectbox("Numeric variable", numeric)
            groups = ["No grouping"] + [c for c in df.columns if c != var]
            group = st.selectbox("Group by (optional)", groups)
            st.plotly_chart(px.box(df, y=var, x=None if group == "No grouping" else group,
                                   points="all"), use_container_width=True)
        elif kind == "Bar chart":
            var = st.selectbox("Category", list(df.columns))
            freq = df[var].astype(str).value_counts().rename_axis("Category").reset_index(name="Frequency")
            st.plotly_chart(px.bar(freq, x="Category", y="Frequency"), use_container_width=True)
        elif kind == "Scatter plot" and len(numeric) >= 2:
            a, b = st.columns(2)
            xv = a.selectbox("X variable", numeric)
            yv = b.selectbox("Y variable", numeric, index=1 if len(numeric) > 1 else 0)
            colour = st.selectbox("Colour by (optional)", ["None"] + [c for c in df.columns if c not in (xv, yv)])
            st.plotly_chart(px.scatter(df, x=xv, y=yv,
                                       color=None if colour == "None" else colour,
                                       trendline="ols"), use_container_width=True)
        elif kind == "Line chart" and numeric:
            xv = st.selectbox("X axis", list(df.columns))
            yv = st.selectbox("Y variable", numeric)
            st.plotly_chart(px.line(df, x=xv, y=yv, markers=True), use_container_width=True)
        elif kind == "Correlation heatmap" and len(numeric) >= 2:
            corr = df[numeric].corr()
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("This chart needs one or more numeric variables; check your dataset.")


# ----------------------------- Distributions -------------------------
elif page == "🎲 Probability & Distributions":
    st.markdown('<div class="kicker">PROBABILITY • RANDOM VARIABLES</div>', unsafe_allow_html=True)
    st.title("Probability & Distribution Explorer")
    family = st.selectbox("Choose distribution",
                          ["Normal", "Student t", "Binomial", "Poisson", "Exponential",
                           "Uniform", "Chi-square", "F distribution"])
    st.caption("Adjust parameters and calculate probabilities. The plotted curve/PMF is theoretical.")
    if family == "Normal":
        c1, c2 = st.columns(2)
        mu = c1.number_input("Mean (μ)", value=0.0)
        sigma = c2.number_input("Standard deviation (σ)", min_value=0.0001, value=1.0)
        lo, hi = st.columns(2)
        lower = lo.number_input("Lower bound", value=-1.0)
        upper = hi.number_input("Upper bound", value=1.0)
        if lower > upper:
            st.error("Lower bound must not exceed upper bound.")
        else:
            prob = inference.normal_probability(lower, upper, mu, sigma)
            st.metric("P(lower ≤ X ≤ upper)", f"{prob:.6f}")
            xx = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
            yy = inference.normal_pdf(xx, mu, sigma)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=xx, y=yy, mode="lines", name="Normal density"))
            mask = (xx >= lower) & (xx <= upper)
            fig.add_trace(go.Scatter(x=xx[mask], y=yy[mask], fill="tozeroy", mode="lines",
                                     name="Selected area"))
            fig.update_layout(title="Normal curve", xaxis_title="x", yaxis_title="Density")
            st.plotly_chart(fig, use_container_width=True)
    elif family == "Student t":
        dfree = st.number_input("Degrees of freedom", min_value=1, value=10)
        bound = st.number_input("Positive t bound", min_value=0.0, value=2.0)
        xx = np.linspace(-5, 5, 500)
        yy = inference.t_pdf(xx, dfree)
        st.metric("Two-tailed probability beyond ±t", f"{inference.t_two_tail(bound, dfree):.6f}")
        st.plotly_chart(go.Figure(go.Scatter(x=xx, y=yy, mode="lines", name="t density")).update_layout(
            title="Student t curve", xaxis_title="t", yaxis_title="Density"), use_container_width=True)
        if st.button("Show interactive t-curve animation"):
            dfs = [1, 2, 3, 5, 10, 20, 30, 60]
            frames = [go.Frame(
                data=[go.Scatter(x=xx, y=inference.t_pdf(xx, d), mode="lines",
                                 line={"width": 3})],
                name=str(d),
                layout=go.Layout(title_text=f"Student t distribution · df = {d}")
            ) for d in dfs]
            fig_anim = go.Figure(
                data=[go.Scatter(x=xx, y=inference.t_pdf(xx, dfs[0]), mode="lines",
                                 line={"width": 3})],
                frames=frames
            )
            fig_anim.update_layout(
                title=f"Student t distribution · df = {dfs[0]}",
                xaxis_title="t", yaxis_title="Density",
                updatemenus=[{"type":"buttons","showactive":False,
                    "buttons":[{"label":"▶ Play","method":"animate",
                    "args":[None,{"frame":{"duration":650,"redraw":True},
                                  "transition":{"duration":250},
                                  "fromcurrent":True}]},
                    {"label":"Ⅱ Pause","method":"animate",
                    "args":[[None],{"mode":"immediate",
                    "frame":{"duration":0,"redraw":False},
                    "transition":{"duration":0}}]}]}]
            )
            st.plotly_chart(fig_anim, use_container_width=True)
    elif family == "Binomial":
        n = st.number_input("Number of trials (n)", min_value=1, max_value=500, value=10)
        p = st.slider("Success probability (p)", 0.0, 1.0, .5)
        k = st.number_input("Calculate P(X ≤ k)", min_value=0, max_value=int(n), value=min(5, int(n)))
        st.metric("P(X ≤ k)", f"{inference.binom_cdf(int(k), int(n), p):.6f}")
        xx = np.arange(int(n)+1)
        st.plotly_chart(px.bar(x=xx, y=inference.binom_pmf(xx, int(n), p),
                               labels={"x":"Number of successes","y":"Probability"},
                               title="Binomial probability mass function"), use_container_width=True)
    elif family == "Poisson":
        lam = st.number_input("Rate parameter (λ)", min_value=.0001, value=3.0)
        k = st.number_input("Calculate P(X ≤ k)", min_value=0, value=4)
        st.metric("P(X ≤ k)", f"{inference.poisson_cdf(int(k), lam):.6f}")
        xx = np.arange(0, max(15, int(lam + 5*np.sqrt(lam)) + 1))
        st.plotly_chart(px.bar(x=xx, y=inference.poisson_pmf(xx, lam),
                               labels={"x":"Count","y":"Probability"},
                               title="Poisson probability mass function"), use_container_width=True)
    elif family == "Exponential":
        rate = st.number_input("Rate (λ)", min_value=.0001, value=1.0)
        upper = st.number_input("Calculate P(X ≤ x)", min_value=0.0, value=2.0)
        st.metric("P(X ≤ x)", f"{inference.exponential_cdf(upper, rate):.6f}")
        xx = np.linspace(0, max(5/rate, upper, .1), 400)
        st.plotly_chart(go.Figure(go.Scatter(x=xx, y=inference.exponential_pdf(xx, rate),
            mode="lines")).update_layout(title="Exponential density"), use_container_width=True)
    elif family == "Uniform":
        a, b = st.columns(2)
        low = a.number_input("Minimum (a)", value=0.0)
        high = b.number_input("Maximum (b)", value=1.0)
        if high <= low:
            st.error("Maximum must be greater than minimum.")
        else:
            x0, x1 = st.columns(2)
            l = x0.number_input("Lower bound", value=0.2)
            u = x1.number_input("Upper bound", value=0.8)
            st.metric("Probability in interval", f"{inference.uniform_probability(l, u, low, high):.6f}")
            xx = np.linspace(low-1, high+1, 400)
            st.plotly_chart(go.Figure(go.Scatter(x=xx, y=inference.uniform_pdf(xx, low, high),
                mode="lines")).update_layout(title="Uniform density"), use_container_width=True)
    elif family == "Chi-square":
        dfree = st.number_input("Degrees of freedom", min_value=1, value=5)
        xval = st.number_input("x value", min_value=0.0, value=8.0)
        st.metric("Right-tail probability P(X ≥ x)", f"{inference.chi2_sf(xval, dfree):.6f}")
        xx = np.linspace(.001, max(20, xval*1.5), 400)
        st.plotly_chart(go.Figure(go.Scatter(x=xx, y=inference.chi2_pdf(xx, dfree),
            mode="lines")).update_layout(title="Chi-square density"), use_container_width=True)
    else:
        d1 = st.number_input("Numerator degrees of freedom", min_value=1, value=5)
        d2 = st.number_input("Denominator degrees of freedom", min_value=1, value=10)
        xval = st.number_input("F value", min_value=0.0, value=2.0)
        st.metric("Right-tail probability", f"{inference.f_sf(xval, d1, d2):.6f}")
        xx = np.linspace(.001, 6, 400)
        st.plotly_chart(go.Figure(go.Scatter(x=xx, y=inference.f_pdf(xx, d1, d2),
            mode="lines")).update_layout(title="F density"), use_container_width=True)


# ----------------------------- Hypothesis testing ---------------------
elif page == "🧪 Hypothesis Testing":
    st.markdown('<div class="kicker">INFERENTIAL STATISTICS</div>', unsafe_allow_html=True)
    st.title("Hypothesis Testing")
    df = need_data()
    if df is not None and not num_cols(df):
        st.warning("The selected dataset has no numeric variables. Load numeric data to run these tests.")
        st.stop()
    if df is not None:
        test = st.selectbox("Select test", ["One-sample Z test for mean",
            "One-sample t test", "Independent two-sample t test",
            "Paired t test", "Chi-square goodness-of-fit",
            "Chi-square test of independence", "One-way ANOVA"])
        alpha = st.selectbox("Significance level (α)", [.10, .05, .01], index=1)
        if test in ("One-sample Z test for mean", "One-sample t test"):
            col = st.selectbox("Numeric variable", num_cols(df))
            x = pd.to_numeric(df[col], errors="coerce").dropna()
            mu0 = st.number_input("Hypothesized population mean (μ₀)", value=float(x.mean()) if len(x) else 0.0)
            alternative = st.selectbox("Alternative hypothesis", ["two-sided", "greater", "less"])
            if test.startswith("One-sample Z"):
                sigma = st.number_input("Known population SD (σ)", min_value=.000001, value=float(x.std(ddof=1) or 1))
                result = inference.one_sample_z(x, mu0, sigma, alternative, alpha)
            else:
                result = inference.one_sample_t(x, mu0, alternative, alpha)
        elif test == "Independent two-sample t test":
            col = st.selectbox("Numeric outcome", num_cols(df))
            group = st.selectbox("Grouping variable", [c for c in df.columns if c != col])
            levels = list(df[group].dropna().unique())
            if len(levels) < 2:
                st.error("The grouping variable must contain at least two groups.")
                result = None
            else:
                g1, g2 = st.columns(2)
                first = g1.selectbox("Group 1", levels, index=0)
                second = g2.selectbox("Group 2", levels, index=1 if len(levels)>1 else 0)
                equal = st.checkbox("Assume equal variances (pooled t-test)", value=False)
                alternative = st.selectbox("Alternative", ["two-sided", "greater", "less"])
                result = inference.independent_t(df.loc[df[group] == first, col],
                    df.loc[df[group] == second, col], equal, alternative, alpha) if first != second else None
        elif test == "Paired t test":
            c1, c2 = st.columns(2)
            first = c1.selectbox("First measurement", num_cols(df))
            second = c2.selectbox("Second measurement", [c for c in num_cols(df) if c != first])
            result = inference.paired_t(df[first], df[second], alpha)
        elif test == "Chi-square goodness-of-fit":
            cat = st.selectbox("Categorical variable", list(df.columns))
            observed = df[cat].dropna().astype(str).value_counts()
            expected_mode = st.radio("Expected proportions", ["Equal proportions"], horizontal=True)
            result = inference.chi_square_gof(observed.values, alpha)
            result["Categories"] = ", ".join(observed.index.astype(str))
        elif test == "Chi-square test of independence":
            c1, c2 = st.columns(2)
            first = c1.selectbox("First categorical variable", list(df.columns))
            second = c2.selectbox("Second categorical variable", [c for c in df.columns if c != first])
            result = inference.chi_square_independence(df[first], df[second], alpha)
        else:
            outcome = st.selectbox("Numeric outcome", num_cols(df))
            group = st.selectbox("Group variable", [c for c in df.columns if c != outcome])
            groups = [g[outcome].dropna().values for _, g in df.groupby(group)]
            result = inference.one_way_anova(groups, alpha)
        if result:
            st.subheader("Test result")
            cols = st.columns(4)
            cols[0].metric("Test statistic", fmt(result.get("statistic")))
            cols[1].metric("p-value", fmt(result.get("p_value"), 6))
            cols[2].metric("Critical value", fmt(result.get("critical_value")))
            cols[3].metric("Decision", result.get("decision", "Not available"))
            st.write(f"**Test:** {result.get('test_name','')}")
            st.write(f"**H₀:** {result.get('h0','')}")
            st.write(f"**H₁:** {result.get('h1','')}")
            st.write(f"**Critical region:** {result.get('critical_region','')}")
            st.write(f"**Interpretation:** {result.get('interpretation','')}")
            st.caption("Use the assumptions appropriate to the selected test. Statistical significance does not measure practical importance.")
        elif result is None:
            st.info("Select valid, distinct groups with enough usable observations.")


# ----------------------------- Confidence intervals ------------------
elif page == "📏 Confidence Intervals":
    st.markdown('<div class="kicker">ESTIMATION</div>', unsafe_allow_html=True)
    st.title("Confidence Intervals")
    df = need_data()
    if df is not None:
        if not num_cols(df):
            st.warning("A mean confidence interval requires at least one numeric variable. A proportion interval can be calculated from a categorical variable.")
        mode = st.radio("Interval type", ["Mean", "Proportion"], horizontal=True)
        level = st.selectbox("Confidence level", [.90, .95, .99], index=1)
        if mode == "Mean":
            col = st.selectbox("Numeric variable", num_cols(df))
            result = inference.mean_ci(df[col], level)
        else:
            col = st.selectbox("Binary variable", list(df.columns))
            success = st.text_input("Value counted as success (exact match)", "Yes")
            result = inference.proportion_ci(df[col], success, level)
        if result:
            a, b, c = st.columns(3)
            a.metric("Estimate", fmt(result["estimate"]))
            b.metric("Lower bound", fmt(result["lower"]))
            c.metric("Upper bound", fmt(result["upper"]))
            st.write(f"**{int(level*100)}% confidence interval:** ({result['lower']:.5f}, {result['upper']:.5f})")
            st.write(result["interpretation"])


# ----------------------------- Sampling & CLT ------------------------
elif page == "🎯 Sampling & CLT":
    st.markdown('<div class="kicker">SAMPLING DISTRIBUTIONS</div>', unsafe_allow_html=True)
    st.title("Sampling & Central Limit Theorem")
    df = need_data()
    if df is not None:
        numeric = num_cols(df)
        if numeric:
            col = st.selectbox("Population/source variable", numeric)
            x = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
            if len(x) >= 2:
                n = st.slider("Sample size", 2, max(2, min(100, len(x))), min(10, len(x)))
                reps = st.slider("Number of repeated samples", 100, 5000, 1000, step=100)
                if st.button("Simulate sampling distribution", type="primary"):
                    means = inference.simulate_sample_means(x, n, reps)
                    st.session_state["clt_means"] = means
                means = st.session_state.get("clt_means")
                if means is not None:
                    st.metric("Simulated mean of sample means", f"{np.mean(means):.4f}")
                    st.metric("Theoretical standard error (S/√n)", f"{np.std(x, ddof=1)/np.sqrt(n):.4f}")
                    st.plotly_chart(px.histogram(x=means, nbins=35,
                        title="Sampling distribution of the sample mean"), use_container_width=True)
                    st.write("As sample size increases, the sampling distribution of the mean often becomes more nearly normal under standard CLT conditions. Independence and finite variance assumptions matter.")
        else:
            st.warning("No numeric variables available.")


# ----------------------------- Regression ----------------------------
elif page == "📈 Regression & Correlation":
    st.markdown('<div class="kicker">RELATIONSHIPS & PREDICTION</div>', unsafe_allow_html=True)
    st.title("Regression & Correlation")
    df = need_data()
    if df is not None:
        numeric = num_cols(df)
        if len(numeric) >= 2:
            y = st.selectbox("Dependent variable (Y)", numeric)
            xs = st.multiselect("Independent variable(s) (X)", [c for c in numeric if c != y],
                                default=[c for c in numeric if c != y][:1])
            if xs and st.button("Fit OLS regression", type="primary"):
                try:
                    result = inference.ols_regression(df, y, xs)
                    st.metric("R-squared", f"{result['r_squared']:.4f}")
                    st.metric("Adjusted R-squared", f"{result['adjusted_r_squared']:.4f}")
                    st.text(result["summary"])
                    st.dataframe(result["coefficients"], use_container_width=True, hide_index=True)
                    if len(xs) == 1:
                        fig = px.scatter(df, x=xs[0], y=y, trendline="ols",
                                         title=f"{y} against {xs[0]}")
                        st.plotly_chart(fig, use_container_width=True)
                    st.write("Interpretation: R-squared is the proportion of sample variation in Y explained by the fitted model. Check assumptions and residual diagnostics before relying on predictions.")
                except Exception as exc:
                    st.error(f"Regression could not be fitted: {exc}")
            st.subheader("Correlation matrix")
            corr = df[numeric].corr()
            st.plotly_chart(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1,
                                      color_continuous_scale="RdBu_r"), use_container_width=True)
        else:
            st.warning("At least two numeric variables are required.")


# ----------------------------- Time series ----------------------------
elif page == "🕒 Time Series":
    st.markdown('<div class="kicker">TIME-ORDERED DATA</div>', unsafe_allow_html=True)
    st.title("Time Series Explorer")
    df = need_data()
    if df is not None:
        all_cols = list(df.columns)
        date_col = st.selectbox("Date/time or period column", all_cols)
        numeric = num_cols(df)
        if numeric:
            value_col = st.selectbox("Measure", numeric)
            temp = df[[date_col, value_col]].copy()
            temp[date_col] = pd.to_datetime(temp[date_col], errors="coerce")
            temp[value_col] = pd.to_numeric(temp[value_col], errors="coerce")
            temp = temp.dropna().sort_values(date_col)
            if len(temp) >= 2:
                window = st.slider("Moving average window", 2, min(24, len(temp)), min(3, len(temp)))
                temp["Moving_Average"] = temp[value_col].rolling(window).mean()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=temp[date_col], y=temp[value_col], mode="lines+markers", name=value_col))
                fig.add_trace(go.Scatter(x=temp[date_col], y=temp["Moving_Average"], mode="lines", name=f"{window}-period moving average"))
                st.plotly_chart(fig, use_container_width=True)
                st.caption("A moving average is a smoothing method, not a validated forecast. Date parsing must succeed for the selected period column.")
            else:
                st.info("Could not identify at least two valid date/value observations. Use a parseable date column.")
        else:
            st.warning("No numeric measure available.")


# ----------------------------- PBS / SBP ------------------------------
elif page == "🇵🇰 PBS / SBP Data":
    st.markdown('<div class="kicker">PAKISTAN OFFICIAL STATISTICS</div>', unsafe_allow_html=True)
    st.title("PBS & SBP Data Library")
    st.write("Load the bundled PBS monthly inflation series into the same workspace used by the analysis tools. This is an extracted subset of Table 1.a from the PBS Monthly Review, November 2026; consult the original report for definitions and footnotes.")
    st.caption("Bundled coverage: February 2025–November 2026 · 22 months · CPI (National/Urban/Rural), Food and Non-Food CPI, SPI and WPI · YoY and MoM · Base 2015–16.")
    if st.button("Load bundled PBS monthly inflation data", type="primary"):
        frame = bundled_pbs_monthly()
        cleaned, report = clean.auto_clean(frame)
        save_data(cleaned, "PBS Monthly Inflation · Table 1.a · Feb 2025–Nov 2026")
        st.session_state.clean_report = report
        st.success("PBS monthly inflation data loaded into your analysis workspace.")
    st.link_button("Open original PBS November 2026 report", "https://www.pbs.gov.pk/wp-content/uploads/2020/07/Monthly-Review-November2026.pdf")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Pakistan Bureau of Statistics")
        st.link_button("Open PBS official website", "https://www.pbs.gov.pk/")
        st.link_button("PBS price statistics", "https://www.pbs.gov.pk/content/price-statistics")
        pbs_files = local_official_files("pbs")
        st.caption("Additional verified PBS CSV/XLSX files can be placed in `data/pbs/`.")
        if pbs_files:
            selected = st.selectbox("Available PBS dataset", pbs_files, format_func=lambda p: p.name)
            if st.button("Load PBS dataset", type="primary"):
                frame = pd.read_csv(selected) if selected.suffix.lower() == ".csv" else pd.read_excel(selected)
                cleaned, report = clean.auto_clean(frame)
                save_data(cleaned, f"PBS: {selected.name}")
                st.session_state.clean_report = report
                st.success("PBS dataset loaded and basic cleaning applied.")
        else:
            st.info("No PBS files found yet. Add verified official downloads to `data/pbs/`.")
    with c2:
        st.markdown("### State Bank of Pakistan")
        st.link_button("Open SBP EasyData", "https://easydata.sbp.org.pk/")
        st.link_button("Open SBP website", "https://www.sbp.org.pk/")
        sbp_files = local_official_files("sbp")
        st.caption("Place verified SBP CSV/XLSX files in `data/sbp/`.")
        if sbp_files:
            selected2 = st.selectbox("Available SBP dataset", sbp_files, format_func=lambda p: p.name)
            if st.button("Load SBP dataset"):
                frame = pd.read_csv(selected2) if selected2.suffix.lower() == ".csv" else pd.read_excel(selected2)
                cleaned, report = clean.auto_clean(frame)
                save_data(cleaned, f"SBP: {selected2.name}")
                st.session_state.clean_report = report
                st.success("SBP dataset loaded and basic cleaning applied.")
        else:
            st.info("No SBP files found yet. Add verified official downloads to `data/sbp/`.")
    st.warning("The bundled PBS table is not a live feed. Additional PBS/SBP files can be imported from the folders. Automated live fetching requires a verified stable official endpoint.")


# ----------------------------- Assistant -----------------------------
elif page == "🤖 Statistics Assistant":
    st.markdown('<div class="kicker">LEARN FROM YOUR DATA</div>', unsafe_allow_html=True)
    st.title("Statistics Study Assistant")
    st.write("Ask about your active dataset. The built-in mode uses local calculations and does not require a paid AI API.")
    question = st.text_input("Ask a question", placeholder="e.g. Explain the average marks and possible skewness")
    df = active_data()
    if st.button("Ask assistant", type="primary") and question.strip():
        q = question.lower()
        if df is None:
            st.info("Load a dataset first so the assistant can use its context.")
        elif any(word in q for word in ["mean", "average", "median", "standard deviation", "sd", "skew"]):
            numeric = num_cols(df)
            if not numeric:
                st.info("The active dataset has no numeric columns.")
            else:
                col = next((c for c in numeric if c.lower() in q), numeric[0])
                x = pd.to_numeric(df[col], errors="coerce").dropna()
                st.markdown(f"**Using variable: {col}**")
                for line in interpretation(x):
                    st.write("• " + line)
                st.write(f"Sample standard deviation: **{fmt(x.std(ddof=1))}**")
        elif "missing" in q or "clean" in q or "duplicate" in q:
            st.write(f"Missing cells: **{int(df.isna().sum().sum())}**")
            st.write(f"Duplicate rows: **{int(df.duplicated().sum())}**")
            st.write("Review the Data Cleaning page to choose how to handle them.")
        elif "correlation" in q or "relationship" in q:
            numeric = num_cols(df)
            if len(numeric) >= 2:
                st.dataframe(df[numeric].corr(), use_container_width=True)
                st.write("Correlation measures linear association; it does not establish causation.")
            else:
                st.info("At least two numeric variables are needed.")
        else:
            st.write("I can currently explain descriptive statistics, missing values, duplicates and correlations using local calculations. For open-ended explanations of PDFs/images or advanced natural-language tutoring, connect an optional AI provider using a securely stored API key.")
    with st.expander("Optional AI provider integration"):
        st.write("A Groq API integration can be added using a free-tier key stored in Streamlit Secrets. Free-tier quotas and model availability can change; never put API keys directly in app.py or GitHub.")
        st.code('[groq]\\napi_key = "YOUR_KEY_IN_STREAMLIT_SECRETS"', language="toml")


# ----------------------------- Notes & learning ----------------------
elif page == "📝 Notes & Learning":
    st.markdown('<div class="kicker">STUDY SPACE</div>', unsafe_allow_html=True)
    st.title("Notes & Learning")
    st.session_state.notes = st.text_area("Your statistics notes", st.session_state.notes, height=220)
    st.download_button("Download notes", st.session_state.notes.encode("utf-8"),
                       "student_m_statistic_notes.txt", "text/plain")
    with st.expander("Central tendency"):
        st.write("Mean: sum of observations divided by the number of observations.")
        st.latex(r"\bar{x}=\frac{\sum_{i=1}^{n}x_i}{n}")
        st.write("Median is the middle ordered value; mode is the most frequent value.")
    with st.expander("Sample variance and standard deviation"):
        st.latex(r"s^2=\frac{\sum_{i=1}^{n}(x_i-\bar{x})^2}{n-1}")
        st.latex(r"s=\sqrt{s^2}")
    with st.expander("Hypothesis testing"):
        st.write("The p-value is the probability, under the null model, of a test statistic at least as extreme as the observed statistic. Reject H₀ when p-value ≤ α under the selected test procedure.")
    with st.expander("Correlation"):
        st.latex(r"-1\leq r\leq 1")
        st.write("Correlation measures linear association, not causation.")


# ----------------------------- Teacher corner ------------------------
elif page == "👩‍🏫 Teacher Corner":
    st.markdown('<div class="kicker">TEACHER WORKSPACE</div>', unsafe_allow_html=True)
    st.title("Teacher Corner")
    st.info("This is a teacher-view prototype, not secure authentication. Real teacher/student accounts and private records require Supabase Auth and row-level security.")
    st.subheader("Prepare a practice dataset")
    if st.button("Generate class practice dataset"):
        save_data(sample_frame(), "Teacher class practice dataset")
        st.success("Practice dataset loaded in the current session.")
    if active_data() is not None:
        st.dataframe(active_data().head(15), use_container_width=True, hide_index=True)
        download_csv(active_data(), "teacher_class_dataset.csv", "Download class dataset")
    st.subheader("Teaching checklist")
    st.write("- Introduce the research question and variable types.")
    st.write("- Explain cleaning decisions before removing or changing observations.")
    st.write("- Ask students to justify the statistical test and its assumptions.")
    st.write("- Interpret confidence intervals and p-values in context.")


st.divider()
st.markdown(
    f"<div style='text-align:center;color:#718096;font-size:.82rem;padding:6px 0 18px'>"
    f"<b>{APP_NAME}</b> · {TAGLINE}<br>Made with Heart by Maryam Qadeer</div>",
    unsafe_allow_html=True,
)
