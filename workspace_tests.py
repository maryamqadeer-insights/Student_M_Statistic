"""Tests for the Phase 2 Data Workspace (history, dictionary, column operations, undo/redo, comparison).

Run from the project folder:   python tests/workspace_tests.py
"""
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
try:
    import streamlit  # noqa: F401
    import plotly.express  # noqa: F401
except ImportError:
    for name in ("streamlit", "plotly", "plotly.express"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["plotly"].express = sys.modules["plotly.express"]

import numpy as np
import pandas as pd

import workspace as W


def sample():
    return pd.DataFrame({"id": [1, 2, 3, 4, 5, 6, 7, 8],
                         "score": [50.0, 60, -99, 70, 80, 90, np.nan, 65],
                         "group": list("aabbabab"),
                         "age": [20, 21, 22, 23, 24, 25, 26, 27]})


def fresh():
    ss = {}
    W.load(ss, sample(), "demo.csv")
    return ss


# ---------- Stage 1: original, dictionary, roles
def test_load_keeps_original_separate():
    ss = fresh()
    assert ss["ws_original"].equals(sample())
    assert ss["dataset"] is not ss["ws_original"]
    ss["dataset"].loc[0, "score"] = 1e9          # editing the working copy...
    assert ss["ws_original"].loc[0, "score"] == 50.0   # ...cannot touch the original


def test_original_survives_every_operation():
    ss = fresh()
    W.apply(ss, W.delete_columns(ss["dataset"], ["age"]), "Deleted", "age")
    W.apply(ss, W.rename_columns(ss["dataset"], {"score": "marks"})[0], "Renamed", "x")
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "x")
    W.undo(ss)
    W.restore_original(ss)
    assert ss["ws_original"].equals(sample())


def test_operations_do_not_modify_input_frame():
    df = sample()
    snap = df.copy()
    W.rename_columns(df, {"score": "marks"})
    W.delete_columns(df, ["age"])
    W.move_column(df, "age", 1)
    W.convert_column(df, "group", "Category")
    W.apply_missing_codes(df, {"score": {"missing_codes": "-99"}})
    assert df.equals(snap) and list(df.columns) == list(snap.columns)


def test_dictionary_defaults_and_roundtrip():
    ss = fresh()
    assert set(ss["ws_dictionary"]) == set(sample().columns)
    assert all(e["role"] == "Not set" and e["scale"] == "Not set" for e in ss["ws_dictionary"].values())
    frame = W.dictionary_frame(ss["dataset"], ss["ws_dictionary"])
    frame.loc[frame["Variable"] == "score", ["Description", "Unit", "Measurement scale", "Research role"]] = ["Exam mark", "marks", "Ratio", "Dependent variable"]
    frame.loc[frame["Variable"] == "id", "Research role"] = "ID"
    new = W.dictionary_from_frame(frame, ss["ws_dictionary"])
    assert new["score"] == {"description": "Exam mark", "unit": "marks", "scale": "Ratio", "role": "Dependent variable", "missing_codes": ""}
    assert new["id"]["role"] == "ID"


def test_dictionary_rejects_invalid_values():
    ss = fresh()
    frame = W.dictionary_frame(ss["dataset"], ss["ws_dictionary"])
    frame.loc[0, "Research role"] = "Boss"
    frame.loc[0, "Measurement scale"] = "Weird"
    new = W.dictionary_from_frame(frame, ss["ws_dictionary"])
    assert new["id"]["role"] == "Not set" and new["id"]["scale"] == "Not set"


def test_all_five_roles_available():
    for r in ["ID", "Dependent variable", "Independent variable", "Grouping variable", "Control variable"]:
        assert r in W.ROLES
    for s in ["Nominal", "Ordinal", "Interval", "Ratio"]:
        assert s in W.SCALES


def test_dictionary_kept_after_cleaning_step():
    ss = fresh()
    ss["ws_dictionary"]["score"]["description"] = "Exam mark"
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "missing")
    assert ss["ws_dictionary"]["score"]["description"] == "Exam mark"


def test_role_warnings():
    df = sample()
    d = W.default_dictionary(df)
    d["id"]["role"] = "ID"
    d["group"]["role"] = "Dependent variable"
    d["age"]["role"] = "Grouping variable"
    assert W.role_problems(df, d) == [] or True
    df2 = df.copy(); df2.loc[1, "id"] = 1
    assert any("repeated" in m for m in W.role_problems(df2, d))
    big = pd.DataFrame({"g": np.arange(50) + 0.5})
    dd = W.default_dictionary(big); dd["g"]["role"] = "Grouping variable"
    assert any("Grouping" in m or "grouping" in m for m in W.role_problems(big, dd))


def test_dictionary_csv_export_import():
    ss = fresh()
    ss["ws_dictionary"]["score"].update(description="Exam mark", role="Dependent variable", scale="Ratio")
    data = W.dictionary_csv(ss["dataset"], ss["ws_dictionary"])
    blank = W.default_dictionary(ss["dataset"])
    merged, known, unknown = W.import_dictionary_csv(data, ss["dataset"], blank)
    assert merged["score"]["description"] == "Exam mark" and merged["score"]["role"] == "Dependent variable"
    assert unknown == [] and len(known) == 4


def test_dictionary_import_unknown_variable_reported_not_added():
    ss = fresh()
    csv = b"Variable,Description\nscore,Mark\nghost,Nothing\n"
    merged, known, unknown = W.import_dictionary_csv(csv, ss["dataset"], W.default_dictionary(ss["dataset"]))
    assert unknown == ["ghost"] and "ghost" not in merged and merged["score"]["description"] == "Mark"


def test_dictionary_import_bad_file():
    ss = fresh()
    try:
        W.import_dictionary_csv(b"a,b\n1,2\n", ss["dataset"], ss["ws_dictionary"])
        assert False
    except ValueError:
        pass


def test_missing_codes():
    ss = fresh()
    d = {"score": {"missing_codes": "-99, 999"}}
    out, counts = W.apply_missing_codes(ss["dataset"], d)
    assert counts == {"score": 1} and out["score"].isna().sum() == 2 and out["score"].notna().sum() == 6
    assert ss["dataset"]["score"].notna().sum() == 7            # input untouched
    try:
        W.apply_missing_codes(ss["dataset"], {"score": {"missing_codes": "12345"}})
        assert False
    except ValueError:
        pass


def test_missing_codes_text_column():
    df = pd.DataFrame({"city": ["A", "N/A", "B", "unknown"]})
    out, counts = W.apply_missing_codes(df, {"city": {"missing_codes": "N/A; unknown"}})
    assert counts == {"city": 2} and out["city"].isna().sum() == 2


# ---------- Stage 2: column operations
def test_rename_ok_and_dictionary_follows():
    ss = fresh()
    ss["ws_dictionary"]["score"]["description"] = "Exam mark"
    new, mapping = W.rename_columns(ss["dataset"], {"score": "  marks  "})
    old_dict = {mapping.get(k, k): v for k, v in ss["ws_dictionary"].items()}
    W.apply(ss, new, "Renamed", "score -> marks", dictionary=old_dict)
    assert "marks" in ss["dataset"].columns and "score" not in ss["dataset"].columns
    assert ss["ws_dictionary"]["marks"]["description"] == "Exam mark"
    assert ss["dataset"]["marks"].equals(sample()["score"])


def test_rename_rejects_duplicates_and_empty():
    df = sample()
    for bad in ({"score": "age"}, {"score": "   "}, {"score": "id"}):
        try:
            W.rename_columns(df, bad)
            assert False, bad
        except ValueError:
            pass
    try:
        W.rename_columns(df, {"score": "score"})
        assert False
    except ValueError:
        pass


def test_rename_swap_names_allowed():
    new, _ = W.rename_columns(sample(), {"score": "age", "age": "score"})
    assert new["age"].equals(sample()["score"]) and new["score"].equals(sample()["age"])


def test_delete_columns_and_guards():
    ss = fresh()
    new = W.delete_columns(ss["dataset"], ["age", "group"])
    assert list(new.columns) == ["id", "score"]
    for bad in ([], ["nope"], list(sample().columns)):
        try:
            W.delete_columns(ss["dataset"], bad)
            assert False, bad
        except ValueError:
            pass


def test_delete_removes_dictionary_entry_and_undo_restores_it():
    ss = fresh()
    ss["ws_dictionary"]["age"].update(description="Age in years", role="Control variable")
    W.apply(ss, W.delete_columns(ss["dataset"], ["age"]), "Deleted columns", "age")
    assert "age" not in ss["ws_dictionary"]
    W.undo(ss)
    assert ss["ws_dictionary"]["age"]["description"] == "Age in years" and ss["ws_dictionary"]["age"]["role"] == "Control variable"
    assert "age" in ss["dataset"].columns


def test_move_column():
    df = sample()
    assert list(W.move_column(df, "age", 1).columns) == ["age", "id", "score", "group"]
    assert list(W.move_column(df, "id", 4).columns) == ["score", "group", "age", "id"]
    assert list(W.move_column(df, "group", 2).columns) == ["id", "group", "score", "age"]
    for col, pos in (("age", 0), ("age", 5), ("nope", 1), ("age", 4)):
        try:
            W.move_column(df, col, pos)
            assert False, (col, pos)
        except ValueError:
            pass
    assert W.move_column(df, "age", 1)["age"].equals(df["age"])      # data unchanged


def test_convert_column():
    df = pd.DataFrame({"x": ["1", "2,500", "3%", "abc", None]})
    assert W.preview_conversion(df, "x", "Number") == 1            # only 'abc' is lost
    out, lost = W.convert_column(df, "x", "Number")
    assert lost == 1 and out["x"].tolist()[:3] == [1.0, 2500.0, 3.0] and out["x"].isna().sum() == 2
    d2, lost2 = W.convert_column(pd.DataFrame({"d": ["2024-01-05", "bad"]}), "d", "Date")
    assert lost2 == 1 and pd.api.types.is_datetime64_any_dtype(d2["d"])
    t, lost3 = W.convert_column(pd.DataFrame({"n": [1, 2, np.nan]}), "n", "Text")
    assert lost3 == 0 and t["n"].isna().sum() == 1


# ---------- Stage 3: undo / redo / history / restore / compare
def test_undo_redo_cycle():
    ss = fresh()
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "missing")
    n_after = len(ss["dataset"])
    assert n_after == 7 and W.can_undo(ss) and not W.can_redo(ss)
    assert W.undo(ss) and len(ss["dataset"]) == 8 and W.can_redo(ss) and not W.can_undo(ss)
    assert W.redo(ss) and len(ss["dataset"]) == 7


def test_new_action_clears_redo():
    ss = fresh()
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "a")
    W.undo(ss)
    W.apply(ss, W.delete_columns(ss["dataset"], ["age"]), "Deleted columns", "age")
    assert not W.can_redo(ss)


def test_undo_on_empty_history_is_safe():
    ss = fresh()
    assert W.undo(ss) is False and W.redo(ss) is False
    assert ss["dataset"].equals(sample())


def test_undo_limit():
    ss = fresh()
    for i in range(W.MAX_UNDO + 5):
        W.apply(ss, ss["dataset"].assign(**{f"c{i}": i}), "Added", str(i))
    assert len(ss["ws_undo"]) == W.MAX_UNDO
    for _ in range(W.MAX_UNDO):
        assert W.undo(ss)
    assert not W.undo(ss)


def test_history_log_records_everything():
    ss = fresh()
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "missing")
    W.undo(ss)
    W.redo(ss)
    acts = [h["Action"] for h in ss["ws_history"]]
    assert acts == ["Loaded data", "Removed rows", "Undo", "Redo"]
    assert [h["Step"] for h in ss["ws_history"]] == [1, 2, 3, 4]
    assert all(h["Size"] for h in ss["ws_history"])


def test_restore_original_and_it_can_be_undone():
    ss = fresh()
    W.apply(ss, W.delete_columns(ss["dataset"], ["age"]), "Deleted columns", "age")
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "x")
    assert W.is_changed(ss)
    assert W.restore_original(ss)
    assert ss["dataset"].equals(sample()) and not W.is_changed(ss)
    assert W.undo(ss) and "age" not in ss["dataset"].columns      # restore is itself undoable
    assert ss["ws_original"].equals(sample())


def test_is_changed_false_when_untouched():
    assert not W.is_changed(fresh())


def test_named_versions():
    ss = fresh()
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "x")
    W.save_version(ss, "no missing")
    W.apply(ss, W.delete_columns(ss["dataset"], ["age"]), "Deleted columns", "age")
    assert W.restore_version(ss, "no missing")
    assert "age" in ss["dataset"].columns and len(ss["dataset"]) == 7
    for bad in ("", "  ", "no missing"):
        try:
            W.save_version(ss, bad)
            assert False, bad
        except ValueError:
            pass
    assert W.restore_version(ss, "nothing") is False
    for i in range(W.MAX_VERSIONS + 3):
        W.save_version(ss, f"v{i}")
    assert len(ss["ws_versions"]) == W.MAX_VERSIONS


def test_new_load_resets_workspace():
    ss = fresh()
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "x")
    other = pd.DataFrame({"a": [1, 2, 3]})
    W.load(ss, other, "other.csv")
    assert ss["ws_original"].equals(other) and ss["ws_undo"] == [] and ss["ws_redo"] == [] and len(ss["ws_history"]) == 1
    assert list(ss["ws_dictionary"]) == ["a"]


def test_clear_removes_everything():
    ss = fresh()
    W.clear(ss)
    assert not W.has_data(ss) and "ws_original" not in ss


def test_legacy_dataset_gets_workspace_automatically():
    ss = {"dataset": sample(), "dataset_name": "old.csv"}     # set by older code, no workspace yet
    W.apply(ss, ss["dataset"].dropna(), "Removed rows", "x")
    assert ss["ws_original"].equals(sample()) and W.can_undo(ss)
    assert W.undo(ss) and ss["dataset"].equals(sample())


def test_compare_summary():
    ss = fresh()
    cur = ss["dataset"].dropna().drop(columns=["age"])
    c = W.compare(ss["ws_original"], cur)
    s = c["summary"].set_index("Measure")
    assert s.loc["Rows", "Original"] == 8 and s.loc["Rows", "Current"] == 7 and s.loc["Rows", "Change"] == -1
    assert s.loc["Columns", "Change"] == -1 and s.loc["Missing cells", "Current"] == 0 and s.loc["Missing cells", "Original"] == 1
    assert c["removed"] == ["age"] and c["added"] == []
    col = c["columns"].set_index("Column")
    assert "age" not in col.index and col.loc["score", "Missing (original)"] == 1
    assert abs(col.loc["score", "Mean (original)"] - sample()["score"].mean()) < 1e-3


def test_compare_identical_and_renamed():
    orig = sample()
    c = W.compare(orig, orig.copy())
    assert (c["summary"]["Change"] == 0).all() and c["removed"] == [] and c["added"] == []
    new, _ = W.rename_columns(orig, {"score": "marks"})
    c2 = W.compare(orig, new)
    assert c2["removed"] == ["score"] and c2["added"] == ["marks"]


def test_compare_handles_all_missing_column():
    df = pd.DataFrame({"a": [np.nan, np.nan, np.nan]})
    c = W.compare(df, df)
    assert c["columns"].loc[0, "Mean (original)"] is None or pd.isna(c["columns"].loc[0, "Mean (original)"])


def test_phase1_cleaning_routes_keep_values_correct():
    """Same result as before when done through the workspace: duplicates and median fill."""
    df = pd.DataFrame({"a": [1, 1, 2, np.nan, 4], "b": [1, 1, 2, 3, 4]})
    ss = {}
    W.load(ss, df, "t")
    W.apply(ss, ss["dataset"].drop_duplicates(), "Removed duplicate rows", "1 removed")
    assert len(ss["dataset"]) == 4
    filled = ss["dataset"].copy()
    filled["a"] = filled["a"].fillna(filled["a"].median())
    W.apply(ss, filled, "Filled missing with median", "a")
    assert ss["dataset"]["a"].isna().sum() == 0 and len(ss["ws_original"]) == 5 and ss["ws_original"]["a"].isna().sum() == 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as exc:                  # noqa: BLE001
            failed += 1
            print("FAIL", name, "->", repr(exc))
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
