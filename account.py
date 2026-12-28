"""Account page, saved notes and scores (Supabase), and the AI tutor (Groq)."""
import re

import streamlit as st

import cloud
import state

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _safe(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except cloud.CloudError as error:
        st.error(str(error))
    except Exception:
        st.error("Something went wrong with the online service. Please try again.")
    return None


# ---------- Account ----------
def account_page():
    st.subheader("My account")
    if not cloud.supabase_ready():
        st.info("Accounts are not connected yet. The app owner needs to add the Supabase keys in Streamlit Secrets. "
                "Everything else in the app works without an account.")
        return
    user = cloud.current_user()
    if user:
        profile = _safe(cloud.load_profile) or {}
        st.success(f"Signed in as **{user['email']}**")
        role = profile.get("role", "student")
        st.write(f"Name: **{profile.get('full_name') or '(not set)'}**   ·   Role: **{role}**")
        if profile.get("requested_role") == "teacher" and role != "teacher":
            st.info("Your teacher request is waiting for approval. You can use the student features meanwhile.")
        st.write("While you are signed in, you can save notes and quiz scores (Learn → Notes, formulas, quiz).")
        if st.button("Sign out"):
            st.session_state.pop("user", None)
            st.rerun()
        return

    st.caption("An account is optional. It only lets you save notes and quiz scores. We ask for your name, email and a password. "
               "Do not use a password you use anywhere else.")
    sign_in_tab, sign_up_tab = st.tabs(["Sign in", "Create account"])
    with sign_in_tab:
        email = st.text_input("Email", key="si_email")
        password = st.text_input("Password", type="password", key="si_pw")
        if st.button("Sign in", type="primary"):
            if not EMAIL.match(email.strip()) or not password:
                st.warning("Enter your email and password.")
            else:
                result = _safe(cloud.sign_in, email.strip(), password)
                if result:
                    st.session_state["user"] = result
                    st.rerun()
    with sign_up_tab:
        name = st.text_input("Full name", key="su_name", max_chars=100)
        email = st.text_input("Email", key="su_email")
        password = st.text_input("Password (at least 8 characters)", type="password", key="su_pw")
        teacher = st.checkbox("I am a teacher (my request must be approved before I get teacher features)")
        if st.button("Create account", type="primary"):
            if not name.strip() or not EMAIL.match(email.strip()):
                st.warning("Enter your name and a valid email.")
            elif len(password) < 8:
                st.warning("The password needs at least 8 characters.")
            elif _safe(cloud.sign_up, email.strip(), password, name.strip(), teacher) is not None:
                st.success("Account created. If the app asks you to confirm your email, open the email we sent and click the link, then sign in.")


# ---------- Notes and scores inside the Learn page ----------
def saved_notes_ui(text):
    """Shown under the notes box. `text` is the current notes text."""
    if not cloud.supabase_ready():
        return
    user = cloud.current_user()
    st.markdown("**Saved notes**")
    if not user:
        st.caption("Sign in on the Account page to save notes online.")
        return
    title = st.text_input("Note title", key="note_title", max_chars=80)
    if st.button("Save current notes to my account"):
        if not text.strip():
            st.warning("The notes box is empty.")
        elif len(text) > 20000:
            st.warning("Notes are too long (limit 20,000 characters).")
        else:
            if _safe(cloud.table_insert, "notes", user["token"], {"title": title.strip() or "Untitled", "body": text}) is not None:
                st.success("Saved.")
    rows = _safe(cloud.table_get, "notes", user["token"], "select=id,title,body,updated_at&order=updated_at.desc&limit=20") or []
    for row in rows:
        with st.expander(f"{row['title']}  ·  {row['updated_at'][:10]}"):
            st.text(row["body"])
            if st.button("Delete this note", key=f"del{row['id']}"):
                _safe(cloud.table_delete, "notes", user["token"], f"id=eq.{row['id']}")
                st.rerun()


def score_ui(score, total):
    if not cloud.supabase_ready():
        return
    user = cloud.current_user()
    if not user:
        st.caption("Sign in on the Account page to save your quiz scores.")
        return
    if st.button("Save this score"):
        if _safe(cloud.table_insert, "quiz_scores", user["token"], {"score": int(score), "total": int(total)}) is not None:
            st.success("Score saved.")
    rows = _safe(cloud.table_get, "quiz_scores", user["token"], "select=score,total,created_at&order=created_at.desc&limit=5") or []
    if rows:
        st.write("Your last scores: " + ", ".join(f"{r['score']}/{r['total']} ({r['created_at'][:10]})" for r in rows))


# ---------- AI tutor ----------
def tutor_page():
    st.subheader("🤖 Statistics Help Desk")
    if not cloud.groq_ready():
        st.info("The AI tutor is not connected yet. The app owner needs to add the Groq key in Streamlit Secrets. "
                "Meanwhile, use **Which test should I use?** in the Learn section.")
        return
    st.caption("Ask about statistics in simple language. The AI can make mistakes, so check important answers with your teacher or book. "
               "Do not type personal information.")
    use_data = st.checkbox("Let the tutor see a summary of my active dataset (column names and basic statistics only, never the rows)")
    df, _ = state.get_dataset()
    summary = cloud.dataset_summary(df) if (use_data and df is not None) else ""
    history = st.session_state.setdefault("tutor_chat", [])
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    question = st.chat_input("Ask a statistics question")
    if question:
        question = question.strip()[:1500]
        if st.session_state.get("tutor_count", 0) >= 30:
            st.warning("You have reached 30 questions in this visit. Please come back later so everyone can use the free AI.")
            return
        history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = _safe(cloud.ask_tutor, history, summary)
            if reply:
                st.markdown(reply)
                history.append({"role": "assistant", "content": reply})
                st.session_state["tutor_count"] = st.session_state.get("tutor_count", 0) + 1
            else:
                history.pop()
    if history and st.button("Clear conversation"):
        st.session_state["tutor_chat"] = []
        st.rerun()
