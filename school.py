"""Classes module: courses, timetable, attendance and marks for students and teachers (Supabase)."""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import cloud
import state

WEEKDAYS = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}
STATUSES = ["present", "absent", "late", "leave"]
LIMIT = 75  # many universities ask for at least 75% attendance


def _safe(call, *args, **kwargs):
    try:
        return call(*args, **kwargs)
    except cloud.CloudError as error:
        st.error(str(error))
    except Exception:
        st.error("Something went wrong with the online service. Please try again.")
    return None


def _context():
    """Return (user, profile) or (None, None) after showing a friendly message."""
    if not cloud.supabase_ready():
        st.info("Classes need accounts, which are not connected yet. The app owner needs to add the Supabase keys in Streamlit Secrets.")
        return None, None
    user = cloud.current_user()
    if not user:
        st.info("Please sign in first (menu: Account and AI → My account).")
        return None, None
    profile = _safe(cloud.load_profile)
    if profile is None:
        st.warning("Could not load your profile. Run the Supabase setup file (supabase_setup.sql) and sign in again.")
        return None, None
    return user, profile


def _get(table, user, query=""):
    return _safe(cloud.table_get, table, user["token"], query) or []


def _time(value):
    return str(value)[:5]


def attendance_summary(df):
    """df has a 'status' column. Present and late count as attended; leave is excluded."""
    counted = df[df["status"] != "leave"]
    if counted.empty:
        return None
    return 100 * counted["status"].isin(["present", "late"]).mean()


def marks_table(marks, assessments):
    """Join marks with assessments and add a percentage column."""
    if not marks or not assessments:
        return pd.DataFrame()
    m = pd.DataFrame(marks).merge(pd.DataFrame(assessments), left_on="assessment_id", right_on="id", suffixes=("", "_a"))
    m["obtained"] = pd.to_numeric(m["obtained"])
    m["total_marks"] = pd.to_numeric(m["total_marks"])
    m["weight"] = pd.to_numeric(m["weight"])
    m["percent"] = 100 * m["obtained"] / m["total_marks"]
    return m


def weighted_score(m):
    """Weighted marks earned and the weight covered, from a marks table of one student in one course."""
    w = m["weight"].sum()
    if w <= 0:
        return None, 0.0
    return float((m["percent"] / 100 * m["weight"]).sum()), float(w)


# ---------------------------------------------------------------- students
def student_page():
    st.subheader("🎓 My classes")
    user, profile = _context()
    if not user:
        return

    with st.expander("Join a class with a code from your teacher"):
        code = st.text_input("Class code", max_chars=20, key="join_code").strip()
        if st.button("Join class"):
            if not code:
                st.warning("Enter the code.")
            elif _safe(cloud.rpc, "join_course", user["token"], {"p_code": code}) is not None:
                st.success("You joined the class.")
                st.rerun()

    courses = _get("courses", user, "select=id,code,name,teacher_name,description&order=code")
    mine = [c for c in courses]
    if not mine:
        st.info("You are not in any class yet. Ask your teacher for the class code and join above.")
        return
    names = {c["id"]: f"{c['code']} - {c['name']}" for c in mine}
    tab1, tab2, tab3 = st.tabs(["Classes and timetable", "My attendance", "My marks"])

    with tab1:
        st.dataframe(pd.DataFrame([{"Class": names[c["id"]], "Teacher": c["teacher_name"] or "-",
                                    "About": c["description"] or ""} for c in mine]),
                     use_container_width=True, hide_index=True)
        rows = _get("schedule", user, "select=course_id,weekday,start_time,end_time,room&order=weekday,start_time")
        if rows:
            table = pd.DataFrame([{"Day": WEEKDAYS.get(r["weekday"], r["weekday"]), "From": _time(r["start_time"]),
                                   "To": _time(r["end_time"]), "Class": names.get(r["course_id"], ""), "Room": r["room"] or ""}
                                  for r in rows])
            st.markdown("**Weekly timetable**")
            st.dataframe(table, use_container_width=True, hide_index=True)
        else:
            st.caption("No lecture times have been added yet.")
        leave = st.selectbox("Leave a class", ["(none)"] + list(names.values()))
        if leave != "(none)" and st.button("Leave this class"):
            cid = [k for k, v in names.items() if v == leave][0]
            _safe(cloud.table_delete, "enrollments", user["token"], f"course_id=eq.{cid}&student_id=eq.{user['user_id']}")
            st.rerun()

    with tab2:
        rows = _get("attendance", user, "select=course_id,on_date,status&order=on_date.desc&limit=2000")
        if not rows:
            st.info("No attendance has been marked yet.")
        else:
            df = pd.DataFrame(rows)
            df["Class"] = df["course_id"].map(names)
            st.caption("Present and late count as attended. Leave is not counted.")
            summary = []
            for cname, part in df.groupby("Class"):
                pct = attendance_summary(part)
                summary.append({"Class": cname, "Lectures counted": int((part["status"] != "leave").sum()),
                                "Attendance %": None if pct is None else round(pct, 1)})
            s = pd.DataFrame(summary)
            st.dataframe(s, use_container_width=True, hide_index=True)
            low = s[s["Attendance %"].notna() & (s["Attendance %"] < LIMIT)]
            for _, r in low.iterrows():
                st.warning(f"{r['Class']}: {r['Attendance %']}% is below {LIMIT}%. Many universities require at least {LIMIT}%.")
            with st.expander("All records"):
                st.dataframe(df[["on_date", "Class", "status"]].rename(columns={"on_date": "Date", "status": "Status"}),
                             use_container_width=True, hide_index=True)

    with tab3:
        marks = _get("marks", user, "select=assessment_id,obtained")
        assessments = _get("assessments", user, "select=id,course_id,title,total_marks,weight,on_date")
        m = marks_table(marks, assessments)
        if m.empty:
            st.info("No marks have been entered yet.")
        else:
            m["Class"] = m["course_id"].map(names)
            show = m[["Class", "title", "obtained", "total_marks", "percent", "weight"]].rename(columns={
                "title": "Assessment", "obtained": "Obtained", "total_marks": "Out of", "percent": "Percent", "weight": "Weight"})
            show["Percent"] = show["Percent"].round(1)
            st.dataframe(show, use_container_width=True, hide_index=True)
            for cname, part in m.groupby("Class"):
                earned, covered = weighted_score(part)
                text = f"**{cname}**: average {part['percent'].mean():.1f}%"
                if earned is not None:
                    text += f"; weighted {earned:.1f} out of {covered:g} counted so far"
                st.write(text)


# ---------------------------------------------------------------- teachers
def teacher_page():
    st.subheader("👩‍🏫 Teacher desk")
    user, profile = _context()
    if not user:
        return
    if profile.get("approval_status", "approved") != "approved" or profile.get("role") not in ("teacher", "admin"):
        st.info("Teacher Desk is available only after the Creator approves your teacher registration.")
        return
    with st.expander("How this works (read once)", expanded=False):
        st.markdown(
            "1. **Create a class** below. You get a **class code**.\n"
            "2. **Students** sign in, open *My Classes* and type that code to join.\n"
            "3. **Only you (the teacher) mark attendance**: open the *Attendance* tab, pick the date, "
            "set Present / Absent / Late / Leave for each student, press **Save attendance**.\n"
            "4. Add the **timetable**, then **assessments and marks**. Students see only their own records.\n\n"
            "The Creator/admin approves *teacher accounts* once. Daily attendance needs no approval.")
    st.caption("Student records are personal. Use them only for teaching, and do not share them.")

    with st.expander("Create a new class"):
        c1, c2 = st.columns(2)
        code = c1.text_input("Class code (e.g. STAT-301)", max_chars=20)
        name = c2.text_input("Subject name (e.g. Statistical Inference)", max_chars=100)
        about = st.text_input("Short description (optional)", max_chars=500)
        if st.button("Create class", type="primary"):
            if len(code.strip()) < 2 or len(name.strip()) < 2:
                st.warning("Enter a class code and a subject name.")
            elif _safe(cloud.table_insert, "courses", user["token"],
                       {"code": code.strip(), "name": name.strip(), "description": about.strip() or None,
                        "teacher_name": (profile.get("full_name") or "")[:100]}) is not None:
                st.success("Class created.")
                st.rerun()

    courses = _get("courses", user, f"select=id,code,name,join_code&teacher_id=eq.{user['user_id']}&order=code")
    if not courses:
        st.info("You have no classes yet. Create one above.")
        return
    labels = {f"{c['code']} - {c['name']}": c for c in courses}
    course = labels[st.selectbox("Class", list(labels))]
    cid = course["id"]

    enr = _get("enrollments", user, f"select=student_id&course_id=eq.{cid}")
    ids = [e["student_id"] for e in enr]
    people = []
    if ids:
        people = _get("profiles", user, "select=id,full_name,roll_no&id=in.(" + ",".join(ids) + ")")
    roster = pd.DataFrame(people, columns=["id", "full_name", "roll_no"]) if people else pd.DataFrame(columns=["id", "full_name", "roll_no"])
    roster["full_name"] = roster["full_name"].fillna("").replace("", "(no name)")
    roster = roster.sort_values(["roll_no", "full_name"], na_position="last").reset_index(drop=True)
    name_of = {r.id: (f"{r.roll_no} - " if (pd.notna(r.roll_no) and r.roll_no) else "") + r.full_name for r in roster.itertuples()}

    m1, m2, m3 = st.columns(3)
    m1.metric("Class", course["code"])
    m2.metric("Students joined", len(roster))
    m3.metric("Join code (share with students)", course["join_code"])
    tabs = st.tabs(["👥 Students", "🗓️ Timetable", "✅ Attendance", "📝 Marks", "📊 Reports"])

    with tabs[0]:
        st.write(f"**{len(roster)}** student(s) in this class.")
        if len(roster):
            st.dataframe(roster.rename(columns={"full_name": "Name", "roll_no": "Roll no"})[["Roll no", "Name"]],
                         use_container_width=True, hide_index=True)
            who = st.selectbox("Remove a student from this class", ["(none)"] + list(name_of.values()))
            if who != "(none)" and st.button("Remove student"):
                sid = [k for k, v in name_of.items() if v == who][0]
                _safe(cloud.table_delete, "enrollments", user["token"], f"course_id=eq.{cid}&student_id=eq.{sid}")
                st.rerun()

    with tabs[1]:
        rows = _get("schedule", user, f"select=id,weekday,start_time,end_time,room&course_id=eq.{cid}&order=weekday,start_time")
        if rows:
            st.markdown("**Weekly timetable**")
            cols = st.columns(len(WEEKDAYS))
            for col, (num, dname) in zip(cols, WEEKDAYS.items()):
                with col:
                    st.markdown(f"**{dname}**")
                    day_rows = [r for r in rows if r["weekday"] == num]
                    if not day_rows:
                        st.caption("-")
                    for r in day_rows:
                        st.info(f"{_time(r['start_time'])}-{_time(r['end_time'])}" + (f"\n\n{r['room']}" if r["room"] else ""))
        else:
            st.info("No lecture times yet. Add the first one below.")
        c1, c2, c3, c4 = st.columns(4)
        day = c1.selectbox("Day", list(WEEKDAYS.values()))
        start = c2.time_input("From", dt.time(9, 0))
        end = c3.time_input("To", dt.time(10, 0))
        room = c4.text_input("Room", max_chars=50)
        if st.button("Add lecture time"):
            if end <= start:
                st.warning("The end time must be after the start time.")
            else:
                number = [k for k, v in WEEKDAYS.items() if v == day][0]
                if _safe(cloud.table_insert, "schedule", user["token"], {
                        "course_id": cid, "weekday": number, "start_time": start.strftime("%H:%M"),
                        "end_time": end.strftime("%H:%M"), "room": room.strip() or None}) is not None:
                    st.rerun()
        if rows:
            labels2 = {f"{WEEKDAYS[r['weekday']]} {_time(r['start_time'])}-{_time(r['end_time'])}": r["id"] for r in rows}
            pick = st.selectbox("Delete a lecture time", ["(none)"] + list(labels2))
            if pick != "(none)" and st.button("Delete lecture time"):
                _safe(cloud.table_delete, "schedule", user["token"], f"id=eq.{labels2[pick]}")
                st.rerun()

    with tabs[2]:
        st.caption("Choose the class date, mark each enrolled student, then select Save attendance. Saving records the teacher's submission; students can view the saved record in My Classes. The Creator approves teacher accounts, not each daily attendance sheet.")
        if roster.empty:
            st.info("No students have joined yet.")
        else:
            day = st.date_input("Date", dt.date.today())
            b1, b2, _ = st.columns([1, 1, 3])
            if b1.button("Mark all present"):
                st.session_state[f"bulk{cid}{day}"] = "present"
            if b2.button("Mark all absent"):
                st.session_state[f"bulk{cid}{day}"] = "absent"
            bulk = st.session_state.get(f"bulk{cid}{day}")
            old = _get("attendance", user, f"select=student_id,status&course_id=eq.{cid}&on_date=eq.{day.isoformat()}")
            have = {r["student_id"]: r["status"] for r in old}
            table = pd.DataFrame({"Student": [name_of[i] for i in roster["id"]],
                                  "Status": [bulk or have.get(i, "present") for i in roster["id"]]})
            if have:
                st.caption("Attendance for this date was already saved. Saving again will update it.")
            edited = st.data_editor(table, hide_index=True, use_container_width=True, disabled=["Student"], key=f"att{cid}{day}{bulk}",
                                    column_config={"Status": st.column_config.SelectboxColumn("Status", options=STATUSES, required=True)})
            counts = edited["Status"].value_counts()
            st.caption("Now: " + " · ".join(f"{k} {int(v)}" for k, v in counts.items()))
            if st.button("Save attendance", type="primary"):
                payload = [{"course_id": cid, "student_id": sid, "on_date": day.isoformat(), "status": status}
                           for sid, status in zip(roster["id"], edited["Status"]) if status in STATUSES]
                if _safe(cloud.table_upsert, "attendance", user["token"], payload, "course_id,student_id,on_date") is not None:
                    st.success(f"Saved attendance for {len(payload)} student(s).")

    with tabs[3]:
        with st.expander("Add an assessment (quiz, mid-term, assignment...)"):
            c1, c2, c3 = st.columns(3)
            title = c1.text_input("Title", max_chars=80)
            total = c2.number_input("Total marks", min_value=1.0, value=20.0)
            weight = c3.number_input("Weight (% of final grade)", min_value=0.0, max_value=100.0, value=0.0)
            if st.button("Add assessment"):
                if not title.strip():
                    st.warning("Enter a title.")
                elif _safe(cloud.table_insert, "assessments", user["token"],
                           {"course_id": cid, "title": title.strip(), "total_marks": total, "weight": weight}) is not None:
                    st.rerun()
        asm = _get("assessments", user, f"select=id,title,total_marks,weight&course_id=eq.{cid}&order=id")
        if not asm:
            st.info("Add an assessment first.")
        elif roster.empty:
            st.info("No students have joined yet.")
        else:
            options = {f"{a['title']} (out of {float(a['total_marks']):g})": a for a in asm}
            a = options[st.selectbox("Assessment", list(options))]
            old = _get("marks", user, f"select=student_id,obtained&assessment_id=eq.{a['id']}")
            have = {r["student_id"]: float(r["obtained"]) for r in old}
            table = pd.DataFrame({"Student": [name_of[i] for i in roster["id"]],
                                  "Obtained": [have.get(i, np.nan) for i in roster["id"]]})
            edited = st.data_editor(table, hide_index=True, use_container_width=True, disabled=["Student"], key=f"mk{a['id']}",
                                    column_config={"Obtained": st.column_config.NumberColumn(
                                        "Obtained", min_value=0.0, max_value=float(a["total_marks"]))})
            if st.button("Save marks", type="primary"):
                payload, bad = [], 0
                for sid, value in zip(roster["id"], edited["Obtained"]):
                    if pd.isna(value):
                        continue
                    if value < 0 or value > float(a["total_marks"]):
                        bad += 1
                        continue
                    payload.append({"assessment_id": a["id"], "student_id": sid, "obtained": float(value)})
                if bad:
                    st.warning(f"{bad} mark(s) were outside 0 to {float(a['total_marks']):g} and were not saved.")
                if payload and _safe(cloud.table_upsert, "marks", user["token"], payload, "assessment_id,student_id") is not None:
                    st.success(f"Saved marks for {len(payload)} student(s).")

    with tabs[4]:
        if roster.empty:
            st.info("No students yet.")
        else:
            att = _get("attendance", user, f"select=student_id,on_date,status&course_id=eq.{cid}&limit=5000")
            if att:
                a = pd.DataFrame(att)
                rows = []
                for sid, part in a.groupby("student_id"):
                    pct = attendance_summary(part)
                    rows.append({"Student": name_of.get(sid, sid), "Lectures": int((part["status"] != "leave").sum()),
                                 "Attendance %": None if pct is None else round(pct, 1)})
                summary = pd.DataFrame(rows).sort_values("Attendance %")
                st.markdown("**Attendance summary**")
                st.dataframe(summary, use_container_width=True, hide_index=True)
                low = summary[summary["Attendance %"].notna() & (summary["Attendance %"] < LIMIT)]
                if len(low):
                    st.warning(f"{len(low)} student(s) are below {LIMIT}%.")
                st.download_button("Download attendance (CSV)", a.assign(student=a["student_id"].map(name_of)).to_csv(index=False).encode("utf-8"),
                                   "attendance.csv", "text/csv")
            else:
                st.caption("No attendance saved yet.")

            asm = _get("assessments", user, f"select=id,title,total_marks,weight&course_id=eq.{cid}&order=id")
            marks = _get("marks", user, "select=assessment_id,student_id,obtained&assessment_id=in.(" + ",".join(str(x["id"]) for x in asm) + ")") if asm else []
            m = marks_table(marks, asm)
            if m.empty:
                st.caption("No marks saved yet.")
            else:
                wide = m.pivot_table(index="student_id", columns="title", values="obtained", aggfunc="first")
                wide.index = [name_of.get(i, i) for i in wide.index]
                st.markdown("**Marks sheet**")
                st.dataframe(wide, use_container_width=True)
                pick = st.selectbox("Class statistics for", sorted(m["title"].unique()))
                part = m[m["title"] == pick]
                x = part["percent"]
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Students", len(x)); c2.metric("Mean %", f"{x.mean():.1f}")
                c3.metric("Median %", f"{x.median():.1f}"); c4.metric("SD", "n/a" if len(x) < 2 else f"{x.std():.1f}")
                st.plotly_chart(px.histogram(part, x="percent", nbins=10, labels={"percent": "Percent"}), use_container_width=True)
                export = part.assign(student=part["student_id"].map(name_of))[["student", "title", "obtained", "total_marks", "percent"]]
                st.download_button("Download marks (CSV)", export.to_csv(index=False).encode("utf-8"), "marks.csv", "text/csv")
                if st.button("Analyse these marks in the statistics tools"):
                    state.set_dataset(part[["obtained", "percent"]].reset_index(drop=True), f"Class marks: {pick}")
                    st.success("Done. Open Descriptive statistics, Hypothesis tests or Visualization studio from the menu.")
