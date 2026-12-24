"""Data validation and cleaning helpers for Student M Statistic."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    names = []
    for i, col in enumerate(out.columns):
        name = re.sub(r"\s+", "_", str(col).strip())
        name = re.sub(r"[^0-9A-Za-z_]", "", name)
        if not name:
            name = f"Variable_{i+1}"
        names.append(name)
    # Keep names unique after normalization.
    seen = {}
    unique = []
    for name in names:
        count = seen.get(name, 0)
        seen[name] = count + 1
        unique.append(name if count == 0 else f"{name}_{count+1}")
    out.columns = unique
    return out


def trim_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    return out


def convert_numeric_strings(df: pd.DataFrame, threshold: float = .85) -> pd.DataFrame:
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        original = out[col]
        cleaned = original.astype("string").str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
        converted = pd.to_numeric(cleaned, errors="coerce")
        valid_original = original.notna().sum()
        if valid_original and converted.notna().sum() / valid_original >= threshold:
            out[col] = converted
    return out


def auto_clean(df: pd.DataFrame):
    """Conservative automatic cleaning: normalize names, trim strings,
    convert clearly numeric text, remove wholly blank rows/columns.
    Does not drop partially missing rows, duplicates, or statistical outliers.
    """
    before = {"rows": int(len(df)), "columns": int(len(df.columns)),
              "missing_cells": int(df.isna().sum().sum()),
              "duplicate_rows": int(df.duplicated().sum())}
    out = normalize_column_names(df)
    out = trim_text(out)
    out = out.replace(r"^\s*$", np.nan, regex=True)
    out = convert_numeric_strings(out)
    out = out.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    after = {"rows": int(len(out)), "columns": int(len(out.columns)),
             "missing_cells": int(out.isna().sum().sum()),
             "duplicate_rows": int(out.duplicated().sum())}
    report = {"before": before, "after": after,
              "actions": ["standardized column names", "trimmed text whitespace",
                          "converted columns that were clearly numeric",
                          "removed fully blank rows and columns"],
              "not_done": ["did not impute missing values", "did not remove duplicate rows",
                           "did not delete outliers"]}
    return out, report


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append({
            "Variable": str(col),
            "Data type": str(s.dtype),
            "Valid values": int(s.notna().sum()),
            "Missing": int(s.isna().sum()),
            "Missing %": round(100*s.isna().mean(), 2),
            "Unique values": int(s.nunique(dropna=True)),
            "Potential numeric": bool(pd.api.types.is_numeric_dtype(s)),
        })
    return pd.DataFrame(rows)


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]):
            if out[col].notna().any():
                out[col] = out[col].fillna(out[col].median())
        elif out[col].notna().any():
            modes = out[col].mode(dropna=True)
            if len(modes):
                out[col] = out[col].fillna(modes.iloc[0])
    return out
