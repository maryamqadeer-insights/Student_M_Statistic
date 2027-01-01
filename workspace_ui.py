"""Screens for the Data Workspace. Used inside Data Management and Smart Data Check (no new menu items)."""
import pandas as pd
import streamlit as st

import workspace as W


def _ss():
    return st.session_state


def _ready():
    ss = _ss()
    if ss.get("dataset") is None:
        return False
    W._ensure(ss)
    return True


# ------------------------------------------------------------------ toolbar
def toolbar(key="tb"):
    """Undo / Redo / Restore original with a one-line status."""
    if not _ready():
        return
    ss = _ss()
    changed = W.is_changed(ss)
    c1, c2, c3, c4 = st.columns([1, 1, 1.4, 2.6])
    if c1.button("↩️ Undo", key=f"{key}_undo", disabled=not W.can_undo(ss), use_container_width=True):
        W.undo(ss)
        st.rerun()
    if c2.button("↪️ Redo", key=f"{key}_redo", disabled=not W.can_redo(ss), use_container_width=True):
        W.redo(ss)
        st.rerun()
    if c3.button("⏮️ Original", key=f"{key}_orig", disabled=not changed, use_container_width=True,
                 help="Go back to the data exactly as it was loaded. You can still undo this."):
        W.restore_original(ss)
        st.rerun()
    orig = ss["ws_original"]
    cur = ss["dataset"]
    if changed:
        c4.caption(f"✏️ Changed · now {len(cur):,} rows × {cur.shape[1]} cols (original {len(orig):,} × {orig.shape[1]})")
    else:
        c4.caption(f"✅ Original data · {len(cur):,} rows × {cur.shape[1]} cols")


# ------------------------------------------------------------------ variable dictionary
def dictionary_panel():
    if not _ready():
        return
    ss = _ss()
    df = ss["dataset"]
    st.caption("Describe each variable once. It is remembered while you move between pages, and it follows the column if you rename it.")
    frame = W.dictionary_frame(df, ss["ws_dictionary"])
    with st.form("ws_dict_form"):
        edited = st.data_editor(
            frame, hide_index=True, use_container_width=True, key="ws_dict_editor",
            disabled=["Variable", "Detected type"],
            column_config={
                "Measurement scale": st.column_config.SelectboxColumn(options=W.SCALES, required=True),
                "Research role": st.column_config.SelectboxColumn(options=W.ROLES, required=True),
                "Description": st.column_config.TextColumn(width="large"),
                "Missing-value codes": st.column_config.TextColumn(help="Codes that mean 'no answer', separated by commas. Example: -99, 999, N/A"),
            })
        saved = st.form_submit_button("💾 Save dictionary", type="primary")
    if saved:
        ss["ws_dictionary"] = W.dictionary_from_frame(edited, ss["ws_dictionary"])
        st.success("Dictionary saved.")
    for msg in W.role_problems(df, ss["ws_dictionary"]):
        st.warning(msg)
    coded = [c for c in df.columns if W.parse_codes(ss["ws_dictionary"].get(c, {}).get("missing_codes", ""))]
    if coded:
        st.info("Missing-value codes are set for: " + ", ".join(map(str, coded)) + ". Press the button to turn those values into real blanks "
                "(a new step you can undo).")
        if st.button("Convert missing-value codes to blanks"):
            try:
                new, counts = W.apply_missing_codes(df, ss["ws_dictionary"])
            except ValueError as exc:
                st.error(str(exc))
            else:
                W.apply(ss, new, "Missing-value codes applied", ", ".join(f"{k}: {v}" for k, v in counts.items()))
                st.rerun()
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download dictionary (CSV)", W.dictionary_csv(df, ss["ws_dictionary"]), "variable_dictionary.csv", "text/csv")
    up = d2.file_uploader("Upload a dictionary CSV", type=["csv"], key="ws_dict_upload", label_visibility="collapsed")
    if up is not None:
        try:
            merged, known, unknown = W.import_dictionary_csv(up.getvalue(), df, ss["ws_dictionary"])
        except Exception as exc:                                   # noqa: BLE001
            st.error(f"Could not read this dictionary: {exc}")
        else:
            if st.button(f"Apply dictionary for {len(known)} variable(s)"):
                ss["ws_dictionary"] = merged
                st.success("Dictionary updated." + (f" Not in this data and skipped: {', '.join(map(str, unknown))}." if unknown else ""))
                st.rerun()


# ------------------------------------------------------------------ columns
def columns_panel():
    if not _ready():
        return
    ss = _ss()
    df = ss["dataset"]
    op = st.radio("What do you want to do?", ["Rename", "Delete", "Reorder", "Change type"], horizontal=True, key="ws_col_op")
    if op == "Rename":
        col = st.selectbox("Column", list(df.columns), key="ws_ren_col")
        new = st.text_input("New name", value=str(col), key=f"ws_ren_new_{col}")
        if st.button("Rename column"):
            try:
                out, mapping = W.rename_columns(df, {col: new})
            except ValueError as exc:
                st.error(str(exc))
            else:
                d = {mapping.get(k, k): v for k, v in ss["ws_dictionary"].items()}
                W.apply(ss, out, "Renamed column", f"{col} → {mapping[col]}", dictionary=d)
                st.rerun()
    elif op == "Delete":
        pick = st.multiselect("Columns to delete", list(df.columns), key="ws_del_cols")
        if st.button("Delete selected columns…", disabled=not pick):
            ss["ws_del_pending"] = list(pick)
        pending = [c for c in ss.get("ws_del_pending", []) if c in df.columns]
        if pending:
            st.warning("You are about to delete: **" + ", ".join(map(str, pending)) + "**. You can undo this afterwards, "
                       "and the original data always stays safe.")
            y, n = st.columns(2)
            if y.button("✅ Yes, delete", type="primary"):
                try:
                    out = W.delete_columns(df, pending)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    W.apply(ss, out, "Deleted columns", ", ".join(map(str, pending)))
                    ss.pop("ws_del_pending", None)
                    st.rerun()
            if n.button("Cancel"):
                ss.pop("ws_del_pending", None)
                st.rerun()
    elif op == "Reorder":
        col = st.selectbox("Column to move", list(df.columns), key="ws_mv_col")
        pos = st.number_input("New position (1 = first)", 1, df.shape[1], 1, key="ws_mv_pos")
        if st.button("Move column"):
            try:
                out = W.move_column(df, col, pos)
            except ValueError as exc:
                st.error(str(exc))
            else:
                W.apply(ss, out, "Moved column", f"{col} → position {int(pos)}")
                st.rerun()
    else:
        col = st.selectbox("Column", list(df.columns), key="ws_cv_col")
        to = st.selectbox("Convert to", W.CONVERSIONS, key="ws_cv_to")
        lost = W.preview_conversion(df, col, to)
        if lost:
            st.warning(f"{lost:,} value(s) cannot be converted and would become blank.")
        else:
            st.caption("Every existing value can be converted.")
        if st.button("Convert column"):
            out, _ = W.convert_column(df, col, to)
            W.apply(ss, out, "Changed column type", f"{col} → {to}" + (f" ({lost} became blank)" if lost else ""))
            st.rerun()


# ------------------------------------------------------------------ history and comparison
def history_panel():
    if not _ready():
        return
    ss = _ss()
    hist = pd.DataFrame(ss.get("ws_history", []))
    if not hist.empty:
        st.dataframe(hist, hide_index=True, use_container_width=True)
        st.download_button("⬇️ Download cleaning log (CSV)", hist.to_csv(index=False).encode("utf-8-sig"), "cleaning_history.csv", "text/csv")
    st.markdown("**Save a named version**")
    c1, c2 = st.columns([3, 1])
    label = c1.text_input("Version name", key="ws_ver_name", label_visibility="collapsed", placeholder="e.g. after removing outliers")
    if c2.button("Save", use_container_width=True):
        try:
            W.save_version(ss, label)
            st.success("Version saved.")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    versions = ss.get("ws_versions", [])
    if versions:
        v = st.selectbox("Saved versions", [x["label"] for x in versions], key="ws_ver_pick")
        if st.button("Restore this version"):
            W.restore_version(ss, v)
            st.rerun()


def compare_panel():
    if not _ready():
        return
    ss = _ss()
    orig, cur = ss["ws_original"], ss["dataset"]
    if not W.is_changed(ss):
        st.success("The active data is identical to the original. Nothing has been changed yet.")
        return
    c = W.compare(orig, cur)
    st.dataframe(c["summary"], hide_index=True, use_container_width=True)
    if c["removed"]:
        st.caption("Columns no longer in the current data: " + ", ".join(map(str, c["removed"])))
    if c["added"]:
        st.caption("Columns only in the current data: " + ", ".join(map(str, c["added"])))
    if not c["columns"].empty:
        st.markdown("**Column by column**")
        st.dataframe(c["columns"], hide_index=True, use_container_width=True)
    st.caption("The original is kept exactly as loaded. Press **Original** above to return to it.")


def workspace_sections():
    """All tools in one place (used by Data Management)."""
    if not _ready():
        return
    toolbar("dm")
    t1, t2, t3, t4 = st.tabs(["📖 Variable dictionary", "🧱 Columns", "🕘 History", "🔍 Original vs current"])
    with t1:
        dictionary_panel()
    with t2:
        columns_panel()
    with t3:
        history_panel()
    with t4:
        compare_panel()
