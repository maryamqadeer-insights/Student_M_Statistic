"""Data Workspace: original data, undo/redo, cleaning history, variable dictionary and safe column operations.

Design rules
- The dataset that was loaded is kept untouched in ss["ws_original"]. Nothing ever edits it.
- Every change goes through apply(), which saves an undo step and writes one history line.
- All functions take the session store `ss` (Streamlit's st.session_state, or a plain dict in tests).
- Operations return NEW data frames. They never modify the frame they receive.
"""
import copy
import datetime as dt
import io

import numpy as np
import pandas as pd

MAX_UNDO = 10
MAX_VERSIONS = 5

SCALES = ["Not set", "Nominal", "Ordinal", "Interval", "Ratio"]
ROLES = ["Not set", "ID", "Dependent variable", "Independent variable", "Grouping variable", "Control variable"]
DICT_FIELDS = ["description", "unit", "scale", "role", "missing_codes"]


# ------------------------------------------------------------------ helpers
def _now():
    return dt.datetime.now().strftime("%H:%M:%S")


def _shape(df):
    return f"{df.shape[0]:,} x {df.shape[1]}"


def detect_kind(series):
    """numeric / category / date / id / text / empty (same rules as Smart Data Check)."""
    import analysis_lab
    return analysis_lab.column_kind(series)


def blank_entry():
    return {"description": "", "unit": "", "scale": "Not set", "role": "Not set", "missing_codes": ""}


def default_dictionary(df, old=None):
    """One entry per column. Keeps metadata from `old` for columns with the same name."""
    old = old or {}
    return {c: {**blank_entry(), **{k: v for k, v in old.get(c, {}).items() if k in DICT_FIELDS}} for c in df.columns}


# ------------------------------------------------------------------ session life cycle
def has_data(ss):
    return ss.get("dataset") is not None


def load(ss, df, name):
    """A new dataset is loaded: it becomes the untouched original and history starts again."""
    ss["dataset"] = df.copy()
    ss["dataset_name"] = name
    ss["ws_original"] = df.copy()
    ss["ws_original_name"] = name
    ss["ws_undo"], ss["ws_redo"], ss["ws_versions"] = [], [], []
    ss["ws_dictionary"] = default_dictionary(df)
    ss["ws_history"] = [{"Step": 1, "Time": _now(), "Action": "Loaded data", "Details": f"{name} ({_shape(df)})", "Size": _shape(df)}]


def clear(ss):
    for key in ("dataset", "dataset_name", "ws_original", "ws_original_name", "ws_undo", "ws_redo",
                "ws_versions", "ws_dictionary", "ws_history"):
        ss.pop(key, None)


def _log(ss, action, details, df):
    hist = ss.setdefault("ws_history", [])
    hist.append({"Step": len(hist) + 1, "Time": _now(), "Action": action, "Details": details, "Size": _shape(df)})


def _snapshot(ss):
    return {"df": ss["dataset"].copy(), "name": ss.get("dataset_name", ""), "dictionary": copy.deepcopy(ss.get("ws_dictionary", {}))}


def _ensure(ss):
    """Datasets set by older code paths get a workspace on first use."""
    if ss.get("dataset") is not None and "ws_original" not in ss:
        load(ss, ss["dataset"], ss.get("dataset_name", "Dataset"))


def apply(ss, new_df, action, details, name=None, dictionary=None):
    """Make new_df the active data as one undoable step."""
    _ensure(ss)
    undo_stack = ss.setdefault("ws_undo", [])
    undo_stack.append(_snapshot(ss))
    del undo_stack[:-MAX_UNDO]
    ss["ws_redo"] = []
    ss["dataset"] = new_df.reset_index(drop=True) if action.startswith("Removed") else new_df.copy()
    if name:
        ss["dataset_name"] = name
    ss["ws_dictionary"] = default_dictionary(new_df, dictionary if dictionary is not None else ss.get("ws_dictionary"))
    _log(ss, action, details, new_df)


def can_undo(ss):
    return bool(ss.get("ws_undo"))


def can_redo(ss):
    return bool(ss.get("ws_redo"))


def _restore(ss, snap):
    ss["dataset"] = snap["df"].copy()
    ss["dataset_name"] = snap["name"]
    ss["ws_dictionary"] = copy.deepcopy(snap["dictionary"])


def undo(ss):
    if not can_undo(ss):
        return False
    ss.setdefault("ws_redo", []).append(_snapshot(ss))
    _restore(ss, ss["ws_undo"].pop())
    _log(ss, "Undo", "Went back one step", ss["dataset"])
    return True


def redo(ss):
    if not can_redo(ss):
        return False
    ss.setdefault("ws_undo", []).append(_snapshot(ss))
    _restore(ss, ss["ws_redo"].pop())
    _log(ss, "Redo", "Re-applied the step", ss["dataset"])
    return True


def restore_original(ss):
    """Bring back the untouched original as a new undoable step (so even this can be undone)."""
    if ss.get("ws_original") is None:
        return False
    apply(ss, ss["ws_original"], "Restored original", "Returned to the data exactly as loaded",
          name=ss.get("ws_original_name"), dictionary=ss.get("ws_dictionary"))
    return True


def is_changed(ss):
    orig, cur = ss.get("ws_original"), ss.get("dataset")
    if orig is None or cur is None:
        return False
    return not (orig.shape == cur.shape and list(orig.columns) == list(cur.columns) and orig.equals(cur))


# ------------------------------------------------------------------ named versions
def save_version(ss, label):
    label = (label or "").strip()
    if not label:
        raise ValueError("Give the version a short name.")
    versions = ss.setdefault("ws_versions", [])
    if any(v["label"] == label for v in versions):
        raise ValueError("A version with this name already exists. Choose another name.")
    snap = _snapshot(ss)
    snap["label"] = label
    snap["time"] = _now()
    versions.append(snap)
    del versions[:-MAX_VERSIONS]
    _log(ss, "Saved version", label, ss["dataset"])


def restore_version(ss, label):
    for v in ss.get("ws_versions", []):
        if v["label"] == label:
            apply(ss, v["df"], "Restored version", label, name=v["name"], dictionary=v["dictionary"])
            return True
    return False


# ------------------------------------------------------------------ column operations (pure: return new frames)
def clean_name(name):
    return " ".join(str(name).split())


def rename_columns(df, mapping):
    """mapping: {old: new}. Names must be non-empty and unique after renaming."""
    mapping = {k: clean_name(v) for k, v in mapping.items() if k in df.columns and clean_name(v) != str(k)}
    if not mapping:
        raise ValueError("No column names were changed.")
    new_names = [mapping.get(c, c) for c in df.columns]
    if any(not n for n in new_names):
        raise ValueError("A column name cannot be empty.")
    dup = sorted({n for n in new_names if new_names.count(n) > 1})
    if dup:
        raise ValueError("Column names must be different from each other. Repeated: " + ", ".join(map(str, dup)))
    out = df.copy()
    out.columns = new_names
    return out, mapping


def delete_columns(df, cols):
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise ValueError("Select at least one column to delete.")
    if len(cols) >= df.shape[1]:
        raise ValueError("You cannot delete every column. Keep at least one.")
    return df.drop(columns=cols)


def move_column(df, col, position):
    """position is 1-based (1 = first column)."""
    if col not in df.columns:
        raise ValueError("Column not found.")
    order = [c for c in df.columns if c != col]
    position = int(position)
    if not 1 <= position <= df.shape[1]:
        raise ValueError(f"Position must be between 1 and {df.shape[1]}.")
    order.insert(position - 1, col)
    if order == list(df.columns):
        raise ValueError("The column is already at that position.")
    return df[order]


CONVERSIONS = ["Number", "Text", "Category", "Date"]


def preview_conversion(df, col, to):
    """How many non-missing values would become missing if we convert?"""
    s = df[col]
    before = int(s.notna().sum())
    after = int(_convert_series(s, to).notna().sum())
    return before - after


def _convert_series(s, to):
    if to == "Number":
        text = s.astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False).str.strip()
        return pd.to_numeric(text.where(s.notna()), errors="coerce")
    if to == "Date":
        return pd.to_datetime(s, errors="coerce", format="mixed") if pd.api.types.is_object_dtype(s) else pd.to_datetime(s, errors="coerce")
    if to in ("Text", "Category"):
        out = s.astype(str).str.strip()
        return out.where(s.notna())
    raise ValueError("Unknown conversion.")


def convert_column(df, col, to):
    if col not in df.columns:
        raise ValueError("Column not found.")
    if to not in CONVERSIONS:
        raise ValueError("Unknown conversion.")
    lost = preview_conversion(df, col, to)
    out = df.copy()
    out[col] = _convert_series(df[col], to)
    return out, lost


# ------------------------------------------------------------------ missing-value codes
def parse_codes(text):
    return [t.strip() for t in str(text or "").replace(";", ",").split(",") if t.strip()]


def apply_missing_codes(df, dictionary):
    """Turn each column's missing-value codes (for example -99, 999, N/A) into real blanks."""
    out = df.copy()
    counts = {}
    for col in df.columns:
        codes = parse_codes(dictionary.get(col, {}).get("missing_codes", ""))
        if not codes:
            continue
        s = df[col]
        mask = s.astype(str).str.strip().isin(codes) & s.notna()
        if pd.api.types.is_numeric_dtype(s):
            numeric_codes = []
            for c in codes:
                try:
                    numeric_codes.append(float(c))
                except ValueError:
                    pass
            if numeric_codes:
                mask = mask | s.isin(numeric_codes)
        n = int(mask.sum())
        if n:
            out[col] = s.mask(mask)
            counts[col] = n
    if not counts:
        raise ValueError("No values matched the missing-value codes in the dictionary.")
    return out, counts


# ------------------------------------------------------------------ dictionary export / import
def dictionary_frame(df, dictionary):
    rows = []
    for c in df.columns:
        e = {**blank_entry(), **dictionary.get(c, {})}
        rows.append({"Variable": c, "Detected type": detect_kind(df[c]), "Description": e["description"], "Unit": e["unit"],
                     "Measurement scale": e["scale"], "Research role": e["role"], "Missing-value codes": e["missing_codes"]})
    return pd.DataFrame(rows)


def dictionary_from_frame(frame, current):
    """Write edited table rows back into the dictionary. Invalid scale/role values become 'Not set'."""
    out = copy.deepcopy(current)
    for _, r in frame.iterrows():
        name = r.get("Variable")
        if name not in out:
            continue
        scale = r.get("Measurement scale", "Not set")
        role = r.get("Research role", "Not set")
        out[name] = {"description": "" if pd.isna(r.get("Description")) else str(r.get("Description")),
                     "unit": "" if pd.isna(r.get("Unit")) else str(r.get("Unit")),
                     "scale": scale if scale in SCALES else "Not set",
                     "role": role if role in ROLES else "Not set",
                     "missing_codes": "" if pd.isna(r.get("Missing-value codes")) else str(r.get("Missing-value codes"))}
    return out


def dictionary_csv(df, dictionary):
    return dictionary_frame(df, dictionary).to_csv(index=False).encode("utf-8-sig")


def import_dictionary_csv(data, df, current):
    """Merge a dictionary CSV into the current one. Unknown variables are reported, never added."""
    frame = pd.read_csv(io.BytesIO(data) if isinstance(data, bytes) else data, encoding="utf-8-sig")
    needed = {"Variable"}
    if not needed.issubset(frame.columns):
        raise ValueError("The file needs a 'Variable' column (use the file you downloaded from this page).")
    known = [v for v in frame["Variable"] if v in df.columns]
    unknown = [v for v in frame["Variable"] if v not in df.columns]
    merged = dictionary_from_frame(frame[frame["Variable"].isin(known)], current)
    return merged, known, unknown


def role_problems(df, dictionary):
    """Gentle warnings about roles. Returns a list of strings (never blocks the user)."""
    msgs = []
    roles = {c: dictionary.get(c, {}).get("role", "Not set") for c in df.columns}
    ids = [c for c, r in roles.items() if r == "ID"]
    for c in ids:
        if df[c].duplicated().any():
            msgs.append(f"'{c}' is marked as ID but it has repeated values.")
    for c, r in roles.items():
        kind = detect_kind(df[c])
        if r == "Dependent variable" and kind in ("id", "text", "date"):
            msgs.append(f"'{c}' is a dependent variable but looks like {kind} data.")
        if r == "Grouping variable" and kind == "numeric" and df[c].nunique() > 10:
            msgs.append(f"'{c}' is a grouping variable but has {df[c].nunique()} different numeric values. Groups are usually a few categories.")
    if sum(r == "Dependent variable" for r in roles.values()) > 1:
        msgs.append("More than one dependent variable is marked. That is fine for several separate analyses, but each test uses one.")
    return msgs


# ------------------------------------------------------------------ original versus current
def compare(original, current):
    """Summary metrics and a per-column table (for columns that exist in both)."""
    def miss(d):
        return int(d.isna().sum().sum())

    summary = pd.DataFrame({
        "Measure": ["Rows", "Columns", "Missing cells", "Duplicate rows"],
        "Original": [len(original), original.shape[1], miss(original), int(original.duplicated().sum())],
        "Current": [len(current), current.shape[1], miss(current), int(current.duplicated().sum())]})
    summary["Change"] = summary["Current"] - summary["Original"]
    removed = [c for c in original.columns if c not in current.columns]
    added = [c for c in current.columns if c not in original.columns]
    rows = []
    for c in original.columns:
        if c not in current.columns:
            continue
        o, n = original[c], current[c]
        row = {"Column": c, "Missing (original)": int(o.isna().sum()), "Missing (current)": int(n.isna().sum())}
        if pd.api.types.is_numeric_dtype(o) and pd.api.types.is_numeric_dtype(n) and not pd.api.types.is_bool_dtype(o):
            row["Mean (original)"] = None if o.dropna().empty else round(float(o.mean()), 4)
            row["Mean (current)"] = None if n.dropna().empty else round(float(n.mean()), 4)
            row["SD (original)"] = None if o.dropna().shape[0] < 2 else round(float(o.std()), 4)
            row["SD (current)"] = None if n.dropna().shape[0] < 2 else round(float(n.std()), 4)
        rows.append(row)
    return {"summary": summary, "removed": removed, "added": added, "columns": pd.DataFrame(rows)}
