"""Optional online features: Supabase (login, notes, scores) and Groq (AI tutor).

Everything here talks to the services over plain HTTPS using the `requests` library,
which Streamlit already installs. Keys are read only from Streamlit Secrets, never from code.
If the keys are missing the app keeps working and these pages say "not connected".
"""
import requests
import streamlit as st

TIMEOUT = 20
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


# ---------- secrets ----------
def _secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


def supabase_ready():
    return bool(_secret("SUPABASE_URL") and _secret("SUPABASE_ANON_KEY"))


def groq_ready():
    return bool(_secret("GROQ_API_KEY"))


# ---------- Supabase ----------
class CloudError(Exception):
    """A problem with an online service, with a message that is safe to show a student."""


def _base():
    return str(_secret("SUPABASE_URL")).rstrip("/")


def _headers(token=None):
    key = str(_secret("SUPABASE_ANON_KEY"))
    return {"apikey": key, "Authorization": f"Bearer {token or key}", "Content-Type": "application/json"}


def _check(response, what):
    if response.status_code == 401 and what not in ("Sign in", "Sign up", "Password reset", "Code check"):
        st.session_state.pop("user", None)
        raise CloudError("Your login has expired. Please sign in again on the Account page.")
    if response.status_code >= 400:
        try:
            body = response.json()
            detail = body.get("msg") or body.get("error_description") or body.get("message") or body.get("error") or ""
        except ValueError:
            detail = ""
        raise CloudError(f"{what} failed. {detail}".strip())
    try:
        return response.json()
    except ValueError:
        return None


def sign_up(email, password, full_name, want_teacher=False):
    r = requests.post(f"{_base()}/auth/v1/signup", headers=_headers(), timeout=TIMEOUT, json={
        "email": email, "password": password,
        "data": {"full_name": full_name, "requested_role": "teacher" if want_teacher else "student"}})
    return _check(r, "Sign up")


def sign_in(email, password):
    r = requests.post(f"{_base()}/auth/v1/token?grant_type=password", headers=_headers(), timeout=TIMEOUT,
                      json={"email": email, "password": password})
    data = _check(r, "Sign in")
    return {"token": data["access_token"], "refresh": data.get("refresh_token"),
            "user_id": data["user"]["id"], "email": data["user"]["email"]}


def table_get(table, token, query=""):
    r = requests.get(f"{_base()}/rest/v1/{table}?{query}", headers=_headers(token), timeout=TIMEOUT)
    return _check(r, "Loading data") or []


def table_insert(table, token, row):
    h = _headers(token); h["Prefer"] = "return=representation"
    r = requests.post(f"{_base()}/rest/v1/{table}", headers=h, json=row, timeout=TIMEOUT)
    return _check(r, "Saving")


def table_upsert(table, token, row, conflict):
    h = _headers(token); h["Prefer"] = "resolution=merge-duplicates,return=representation"
    r = requests.post(f"{_base()}/rest/v1/{table}?on_conflict={conflict}", headers=h, json=row, timeout=TIMEOUT)
    return _check(r, "Saving")


def table_update(table, token, query, row):
    r = requests.patch(f"{_base()}/rest/v1/{table}?{query}", headers=_headers(token), json=row, timeout=TIMEOUT)
    return _check(r, "Saving")


def table_delete(table, token, query):
    r = requests.delete(f"{_base()}/rest/v1/{table}?{query}", headers=_headers(token), timeout=TIMEOUT)
    _check(r, "Deleting")


def rpc(name, token, params):
    r = requests.post(f"{_base()}/rest/v1/rpc/{name}", headers=_headers(token), json=params, timeout=TIMEOUT)
    return _check(r, "Request")


def recover_password(email):
    """Ask Supabase to email a reset code (the email template must contain {{ .Token }})."""
    r = requests.post(f"{_base()}/auth/v1/recover", headers=_headers(), json={"email": email}, timeout=TIMEOUT)
    return _check(r, "Password reset")


def verify_recovery(email, code):
    r = requests.post(f"{_base()}/auth/v1/verify", headers=_headers(), timeout=TIMEOUT,
                      json={"type": "recovery", "email": email, "token": code})
    data = _check(r, "Code check")
    return data["access_token"]


def update_password(token, new_password):
    r = requests.put(f"{_base()}/auth/v1/user", headers=_headers(token), json={"password": new_password}, timeout=TIMEOUT)
    return _check(r, "Password change")


def current_user():
    return st.session_state.get("user")


def load_profile():
    user = current_user()
    if not user:
        return None
    try:   # roll_no exists only after supabase_school.sql has been run
        rows = table_get("profiles", user["token"], f"id=eq.{user['user_id']}&select=full_name,role,requested_role,roll_no")
    except CloudError:
        if not current_user():
            raise
        rows = table_get("profiles", user["token"], f"id=eq.{user['user_id']}&select=full_name,role,requested_role")
    return rows[0] if rows else None


# ---------- Groq ----------
SYSTEM_PROMPT = (
    "You are the Statistics Tutor inside the free learning app 'Student M Statistics', made by Maryam Qadeer. "
    "Your students are Pakistani university and college students. Explain in simple English with short steps and a small example. "
    "If the student writes in Roman Urdu, you may reply in simple English with a few Roman Urdu words. "
    "Help with statistics: descriptive statistics, probability, distributions, hypothesis tests, confidence intervals, regression, "
    "time series and how to read results. Say which assumptions a test needs. "
    "Never invent numbers or data. If you are not sure, say so. Politely refuse unrelated requests and do not do whole assignments: "
    "guide the student to the method instead. Keep answers under about 250 words unless asked for more."
)


def ask_tutor(history, data_summary=""):
    """history: list of {"role": "user"|"assistant", "content": str}. Returns the reply text."""
    system = SYSTEM_PROMPT
    if data_summary:
        system += "\n\nThe student's active dataset (summary only):\n" + data_summary
    body = {"model": str(_secret("GROQ_MODEL", DEFAULT_GROQ_MODEL)),
            "messages": [{"role": "system", "content": system}] + history[-10:],
            "temperature": 0.3, "max_tokens": 700}
    try:
        r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {_secret('GROQ_API_KEY')}",
                                             "Content-Type": "application/json"}, json=body, timeout=40)
    except requests.RequestException:
        raise CloudError("Could not reach the AI service. Check your internet and try again.")
    if r.status_code == 429:
        raise CloudError("The free AI limit has been reached for now. Please wait a little and try again.")
    if r.status_code in (401, 403):
        raise CloudError("The AI key is not accepted. The app owner needs to check the Groq key.")
    if r.status_code == 404 or r.status_code == 400:
        raise CloudError("The AI model name is not accepted. The app owner needs to set GROQ_MODEL to a current Groq model.")
    if r.status_code >= 400:
        raise CloudError("The AI service had a problem. Please try again later.")
    try:
        return r.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError):
        raise CloudError("The AI service sent an unexpected reply. Please try again.")


def dataset_summary(df, max_cols=12):
    """A small, anonymous summary of the active data: names, types and basic statistics only. No rows are sent."""
    import pandas as pd
    lines = [f"{len(df)} rows, {df.shape[1]} columns."]
    for c in list(df.columns)[:max_cols]:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            lines.append(f"- {c} (number): mean {s.mean():.4g}, SD {s.std():.4g}, min {s.min():.4g}, max {s.max():.4g}, missing {int(s.isna().sum())}")
        else:
            lines.append(f"- {c} (category): {s.nunique()} distinct values, missing {int(s.isna().sum())}")
    return "\n".join(lines)
