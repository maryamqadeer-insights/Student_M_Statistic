"""Shared helpers: one active dataset is used by every page."""
import numpy as np
import pandas as pd
import streamlit as st


def sample_df():
    """Simulated practice data (not real survey data)."""
    rng = np.random.default_rng(42)
    n = 60
    hours = rng.uniform(1, 8, n).round(1)
    attendance = rng.uniform(60, 100, n).round(0)
    section = rng.choice(["A", "B", "C"], n)
    gender = rng.choice(["Female", "Male"], n)
    marks = (35 + 5 * hours + 0.15 * attendance + np.where(section == "B", 3, 0) + rng.normal(0, 6, n)).clip(0, 100).round(0)
    return pd.DataFrame({
        "Student": [f"S{i:02d}" for i in range(1, n + 1)],
        "Section": section,
        "Gender": gender,
        "Study hours": hours,
        "Attendance %": attendance,
        "Marks": marks,
        "Result": np.where(marks >= 50, "Pass", "Fail"),
    })


def sample_time_series():
    """Simulated monthly series with trend and yearly pattern."""
    rng = np.random.default_rng(7)
    t = np.arange(48)
    sales = 100 + 2 * t + 15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 4, 48)
    months = pd.date_range("2022-01-01", periods=48, freq="MS").strftime("%b-%Y")
    return pd.DataFrame({"Month": months, "Sales": sales.round(1)})


def set_dataset(df, name):
    """Load a NEW dataset. It becomes the untouched original and the undo history starts again."""
    import workspace
    workspace.load(st.session_state, df, name)


def clear_dataset():
    import workspace
    workspace.clear(st.session_state)


def get_dataset():
    return st.session_state.get("dataset"), st.session_state.get("dataset_name", "")


def numeric_columns(df):
    return [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def group_columns(df, max_levels=10):
    return [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= max_levels]


def need_data(extra_sample=None):
    """Return the active dataset, or show a friendly prompt and return None."""
    df, name = get_dataset()
    if df is None or df.empty:
        st.info("No data is loaded yet. Open **Data Management** to type, paste, upload or choose data, or use the sample below.")
        if st.button("Load sample data"):
            set_dataset(sample_df(), "Sample data (simulated)")
            st.rerun()
        if extra_sample is not None and st.button("Load sample monthly series"):
            set_dataset(extra_sample(), "Sample monthly series (simulated)")
            st.rerun()
        return None
    st.caption(f"Active dataset: **{name}** ({len(df)} rows, {df.shape[1]} columns). Change it in Data Management.")
    return df


def decision(p, alpha):
    if p <= alpha:
        st.success(f"p-value ({p:.4f}) ≤ α ({alpha}): reject H₀. The data give evidence against H₀.")
    else:
        st.info(f"p-value ({p:.4f}) > α ({alpha}): do not reject H₀. This does not prove H₀ is true.")


def fmt_p(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"
