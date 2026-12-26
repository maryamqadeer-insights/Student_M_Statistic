"""Check and clean uploaded data. Every change is shown to the student and logged."""
import re

import pandas as pd

JUNK = re.compile(r"(?i)\b(rs\.?|pkr|usd)\b|[$€£%,\s]")
MISSING_WORDS = {"", "na", "n/a", "nan", "null", "none", "-", "--", "?"}


def to_number(series, percent_as_fraction=False):
    """Convert text like '1,200', 'Rs 500' or '12%' to numbers. Unreadable values become NaN.
    '12%' becomes 12 by default, or 0.12 if percent_as_fraction is True."""
    text = series.astype(str).str.strip()
    text = text.where(~text.str.lower().isin(MISSING_WORDS))
    text = text.str.replace("(", "-", regex=False).str.replace(")", "", regex=False)
    is_percent = text.str.endswith("%", na=False)
    values = pd.to_numeric(text.str.replace(JUNK, "", regex=True), errors="coerce")
    if percent_as_fraction:
        values = values.where(~is_percent, values / 100)
    return values


def text_columns_that_are_numbers(df):
    found = []
    for col in df.select_dtypes(include=["object", "string"]):
        values = df[col].dropna()
        values = values[~values.astype(str).str.strip().str.lower().isin(MISSING_WORDS)]
        if len(values) >= 3 and to_number(values).notna().mean() >= 0.8:
            found.append(col)
    return found


def inconsistent_text_columns(df):
    found = []
    for col in df.select_dtypes(include=["object", "string"]):
        values = df[col].dropna().astype(str).str.strip()
        if 0 < values.nunique() <= max(30, len(values) // 2) and values.str.lower().nunique() < values.nunique():
            found.append(col)
    return found


def outlier_counts(df):
    result = {}
    for col in df.select_dtypes(include="number"):
        x = df[col].dropna()
        if len(x) >= 8:
            q1, q3 = x.quantile([0.25, 0.75])
            n = int(((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum())
            if n:
                result[col] = n
    return result


def diagnose(df):
    tidy = df.dropna(how="all").dropna(axis=1, how="all")
    return {
        "empty": (len(df) - len(df.dropna(how="all")), df.shape[1] - tidy.shape[1]),
        "spaces": any(str(c) != str(c).strip() for c in df.columns) or any(
            df[c].dropna().astype(str).ne(df[c].dropna().astype(str).str.strip()).any() for c in df.select_dtypes(include=["object", "string"])),
        "numbers_as_text": text_columns_that_are_numbers(df),
        "duplicates": int(df.duplicated().sum()),
        "missing": df.isna().sum()[lambda s: s > 0].to_dict(),
        "case": inconsistent_text_columns(df),
        "outliers": outlier_counts(df),
    }


def apply_cleaning(df, steps, missing_rule):
    """steps: set of names. Returns (cleaned dataframe, list of log lines)."""
    out, log = df.copy(), []
    if "empty" in steps:
        rows, cols = len(out), out.shape[1]
        out = out.dropna(how="all").dropna(axis=1, how="all")
        log.append(f"Removed {rows - len(out)} empty row(s) and {cols - out.shape[1]} empty column(s).")
    if "spaces" in steps:
        out.columns = [str(c).strip() for c in out.columns]
        for col in out.select_dtypes(include=["object", "string"]):
            out[col] = out[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        log.append("Removed extra spaces from column names and text.")
    if "numbers" in steps:
        for col in text_columns_that_are_numbers(out):
            original = out[col]
            out[col] = to_number(original, "pct_fraction" in steps)
            lost = int((out[col].isna() & original.notna()
                        & ~original.astype(str).str.strip().str.lower().isin(MISSING_WORDS)).sum())
            log.append(f"Converted '{col}' to numbers" + (f" ({lost} unreadable value(s) became missing)." if lost else "."))
    if "case" in steps:
        for col in inconsistent_text_columns(out):
            clean = out[col].dropna().astype(str).str.strip()
            common = clean.groupby(clean.str.lower()).agg(lambda s: s.value_counts().index[0])
            out[col] = out[col].map(lambda v: common[str(v).strip().lower()] if isinstance(v, str) else v)
            log.append(f"Made spelling and capital letters consistent in '{col}'.")
    if "duplicates" in steps:
        n = int(out.duplicated().sum())
        out = out.drop_duplicates()
        log.append(f"Removed {n} duplicate row(s).")
    numeric = out.select_dtypes(include="number").columns
    if missing_rule == "Remove rows with missing values":
        n = len(out)
        out = out.dropna()
        log.append(f"Removed {n - len(out)} row(s) with missing values.")
    elif missing_rule in ("Fill numbers with the median", "Fill numbers with the mean"):
        fill = out[numeric].median() if "median" in missing_rule else out[numeric].mean()
        count = int(out[numeric].isna().sum().sum())
        out[numeric] = out[numeric].fillna(fill)
        log.append(f"Filled {count} missing number(s) using the {'median' if 'median' in missing_rule else 'mean'} of each column. Text columns were not filled.")
    return out.reset_index(drop=True), log


def clean_ui(df):
    import streamlit as st

    issues = diagnose(df)
    st.subheader("Step 1b: Check and clean your data")
    found = False
    steps = set()

    def option(key, label, default):
        if st.checkbox(label, value=default, key="clean_" + key):
            steps.add(key)

    if issues["empty"][0] or issues["empty"][1]:
        found = True
        option("empty", f"Remove {issues['empty'][0]} empty row(s) and {issues['empty'][1]} empty column(s)", True)
    if issues["spaces"]:
        found = True
        option("spaces", "Remove extra spaces in column names and text", True)
    if issues["numbers_as_text"]:
        found = True
        option("numbers", "Convert text to numbers in: " + ", ".join(map(str, issues["numbers_as_text"])), True)
        has_percent = any(df[c].astype(str).str.contains("%", regex=False).any() for c in issues["numbers_as_text"])
        if has_percent:
            option("pct_fraction", "Some values have a % sign. Tick to turn 12% into 0.12 (untick to keep 12)", False)
    if issues["case"]:
        found = True
        option("case", "Make spelling and capital letters consistent in: " + ", ".join(map(str, issues["case"])), True)
    if issues["duplicates"]:
        found = True
        option("duplicates", f"Remove {issues['duplicates']} duplicate row(s) (keep unticked if repeats are real data)", False)
    missing_rule = "Leave as it is"
    if issues["missing"]:
        found = True
        st.write("Missing values: " + ", ".join(f"{c} ({n})" for c, n in issues["missing"].items()))
        missing_rule = st.radio("What to do with missing values?",
                                ["Leave as it is", "Remove rows with missing values",
                                 "Fill numbers with the median", "Fill numbers with the mean"],
                                help="Filling with the mean or median reduces the spread of your data, so use it carefully.")
    if issues["outliers"]:
        st.info("Possible extreme values (1.5 × IQR rule), not removed: "
                + ", ".join(f"{c} ({n})" for c, n in issues["outliers"].items())
                + ". Check whether they are real before deleting anything.")
    if not found:
        st.success("No common problems found.")
        return df

    cleaned, log = apply_cleaning(df, steps, missing_rule)
    if log:
        with st.expander(f"What changed ({df.shape[0]}×{df.shape[1]} → {cleaned.shape[0]}×{cleaned.shape[1]})", expanded=True):
            for line in log:
                st.write("• " + line)
            st.download_button("Download cleaned CSV", cleaned.to_csv(index=False).encode("utf-8-sig"), "cleaned_data.csv", "text/csv")
    return cleaned
