"""Account page, saved notes and scores (Supabase), and the AI tutor (Groq)."""
import re

import pandas as pd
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
        status = profile.get("approval_status", "approved")
        c1, c2, c3 = st.columns(3)
        c1.metric("Name", profile.get("full_name") or "(not set)")
        c2.metric("Role", role.title())
        c3.metric("Status", status.title())
        if status == "pending":
            st.warning("You asked to be a teacher. The Creator (admin) of this app must approve you first. "
                       "Until then you can use the app as a student. Sign out and in again after approval.")
        elif status == "rejected":
            st.error("Your teacher request was not approved. Contact the app owner.")
        with st.form("profile_form"):
            st.markdown("**Your details**")
            roll = st.text_input("Roll number (students only, optional)", value=profile.get("roll_no") or "", max_chars=30,
                                 help="Your teacher sees this next to your name in the attendance list.")
            if st.form_submit_button("Save my details", type="primary"):
                result = _safe(cloud.table_update, "profiles", user["token"], f"id=eq.{user['user_id']}",
                               {"roll_no": roll.strip() or None})
                if result is not None: st.success("Saved.")
        st.markdown("**Where to go next**")
        if role == "admin":
            st.success("You are the Creator/Admin. Open **Admin Approval Panel** in the menu to approve teachers and see every account.")
        elif role == "teacher":
            st.info("Open **Teacher Desk** to create a class, add timetable, mark attendance and enter marks.")
        else:
            st.info("Open **My Classes** and type the class code your teacher gave you.")
        if st.button("Sign out"):
            st.session_state.pop("user", None)
            st.rerun()
        return

    st.caption("Create an account with your own email. Students can start at once. Teacher accounts are approved by the Creator. Never share your password or verification code.")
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
        with st.expander("Forgot your password?"):
            st.caption("We email you a 6-digit code. Type it here with a new password.")
            fp_email = st.text_input("Your account email", key="fp_email")
            if st.button("Send code"):
                if not EMAIL.match(fp_email.strip()):
                    st.warning("Enter a valid email.")
                elif _safe(cloud.recover_password, fp_email.strip()) is not None:
                    st.success("If this email has an account, a code was sent. Check your inbox and spam folder.")
            code = st.text_input("Code from the email", key="fp_code", max_chars=12)
            new_pw = st.text_input("New password (at least 8 characters)", type="password", key="fp_pw")
            if st.button("Change password"):
                if not code.strip() or len(new_pw) < 8:
                    st.warning("Enter the code and a new password of at least 8 characters.")
                else:
                    token = _safe(cloud.verify_recovery, fp_email.strip(), code.strip())
                    if token and _safe(cloud.update_password, token, new_pw) is not None:
                        st.success("Password changed. Now sign in with the new password.")
    with sign_up_tab:
        name = st.text_input("Full name", key="su_name", max_chars=100)
        email = st.text_input("Email", key="su_email")
        password = st.text_input("Password (at least 8 characters)", type="password", key="su_pw")
        teacher = st.radio("I am registering as", ["Student", "Teacher"], horizontal=True) == "Teacher"
        if st.button("Create account", type="primary"):
            if not name.strip() or not EMAIL.match(email.strip()):
                st.warning("Enter your name and a valid email.")
            elif len(password) < 8:
                st.warning("The password needs at least 8 characters.")
            elif _safe(cloud.sign_up, email.strip(), password, name.strip(), teacher) is not None:
                st.success("Account created. Verify your email if asked, then sign in. Teacher accounts also need Creator approval.")


def sidebar_status():
    """Small sign-in status shown in the sidebar."""
    if not cloud.supabase_ready():
        return
    user = cloud.current_user()
    if user:
        st.sidebar.caption(f"👤 Signed in: {user['email']}")
    else:
        st.sidebar.caption("👤 Not signed in · use Sign In / Create Account above")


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

    # ---- optional upload: Word / PDF / text / picture ----
    material = st.session_state.get("tutor_material")
    with st.expander("📎 Upload a question paper, notes or a picture (optional)", expanded=bool(material)):
        st.caption("PDF, Word (.docx), text, PNG or JPG, up to 5 MB. The file is read only for this visit and is not saved. "
                   "It is sent to the free AI service, so do not upload ID cards or personal information.")
        up = st.file_uploader("Choose a file", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"], key="tutor_upload")
        if up is not None and (material is None or material.get("name") != up.name):
            raw = up.getvalue()
            if len(raw) > cloud.MAX_UPLOAD_MB * 1024 * 1024:
                st.error(f"This file is larger than {cloud.MAX_UPLOAD_MB} MB. Please use a smaller file.")
            elif up.name.lower().endswith((".png", ".jpg", ".jpeg")):
                url = _safe(cloud.prepare_image, raw)
                if url:
                    material = {"name": up.name, "text": "", "image": url, "note": ""}
                    st.session_state["tutor_material"] = material
            else:
                text, note = cloud.extract_text(up.name, raw)
                if text:
                    material = {"name": up.name, "text": text, "image": None, "note": note}
                    st.session_state["tutor_material"] = material
                else:
                    st.error(note or "Nothing could be read from this file.")
        if material:
            kind = "picture" if material.get("image") else f"{len(material['text']):,} characters of text"
            st.success(f"Ready: **{material['name']}** ({kind}). Now ask your question below, for example "
                       "\"Solve question 3 step by step\" or \"Explain this theory question\".")
            if material.get("note"):
                st.caption(material["note"])
            if st.button("Remove this file"):
                st.session_state.pop("tutor_material", None)
                st.rerun()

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
            with st.spinner("Reading and thinking..." if material else "Thinking..."):
                reply = _safe(cloud.ask_tutor, history, summary,
                              (material or {}).get("text", ""), (material or {}).get("image"))
            if reply:
                st.markdown(reply)
                st.caption("AI can make mistakes, especially in arithmetic. Check final numbers with a calculator or the tools in this app.")
                history.append({"role": "assistant", "content": reply})
                st.session_state["tutor_count"] = st.session_state.get("tutor_count", 0) + 1
            else:
                history.pop()
    if history and st.button("Clear conversation"):
        st.session_state["tutor_chat"] = []
        st.rerun()


# ---------- Creator / Admin approval panel ----------
def admin_page():
    st.subheader("🛡️ Creator / Admin panel")
    if not cloud.supabase_ready():
        st.warning("Supabase is not connected. Configure the project secrets and run the supplied admin migration first.")
        return
    user = cloud.current_user()
    if not user:
        st.info("Sign in with the Creator account to manage registrations.")
        return
    profile = _safe(cloud.load_profile) or {}
    if profile.get("role") != "admin":
        st.error("Access denied. This page is restricted to the designated Creator account.")
        return
    st.success("Creator access verified.")
    rows = _safe(cloud.table_get, "profiles", user["token"],
                 "select=id,email,full_name,role,requested_role,approval_status,roll_no,created_at&order=created_at.desc&limit=500") or []
    if not rows:
        st.info("No registered accounts were returned. Check that the admin SQL migration has been applied.")
        return
    frame = pd.DataFrame(rows)
    if "approval_status" not in frame.columns:
        st.error("Run supabase_admin_migration.sql in Supabase first.")
        return
    pending = frame[frame["approval_status"].fillna("pending") == "pending"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Registered accounts", len(frame))
    c2.metric("Pending approval", len(pending))
    c3.metric("Approved", int((frame["approval_status"] == "approved").sum()))
    st.markdown("#### Pending account requests")
    if pending.empty:
        st.info("There are no pending requests.")
    else:
        for row in pending.to_dict("records"):
            with st.container(border=True):
                st.markdown(f"**{row.get('full_name') or 'Name not provided'}** · {row.get('email') or 'Email unavailable'}")
                st.caption(f"Requested role: {row.get('requested_role') or 'student'} · Registered: {str(row.get('created_at') or '')[:19]}")
                desired = st.selectbox("Approve as", ["student", "teacher"],
                                       index=1 if row.get("requested_role") == "teacher" else 0,
                                       key=f"admin_role_{row['id']}")
                a, b = st.columns(2)
                if a.button("Approve account", key=f"approve_{row['id']}", type="primary", use_container_width=True):
                    result = _safe(cloud.table_update, "profiles", user["token"], f"id=eq.{row['id']}",
                                   {"role": desired, "approval_status": "approved"})
                    if result is not None:
                        st.success("Account approved."); st.rerun()
                if b.button("Reject request", key=f"reject_{row['id']}", use_container_width=True):
                    result = _safe(cloud.table_update, "profiles", user["token"], f"id=eq.{row['id']}",
                                   {"approval_status": "rejected", "role": "student"})
                    if result is not None:
                        st.warning("Request rejected."); st.rerun()
    st.markdown("#### All registered accounts")
    display = frame[[c for c in ["full_name", "email", "requested_role", "role", "approval_status", "roll_no", "created_at"] if c in frame.columns]].copy()
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.caption("This panel lists registered accounts. Email verification is managed separately by Supabase Authentication; it is not the same as Creator approval.")
