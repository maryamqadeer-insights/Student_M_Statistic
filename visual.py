"""Visualization studio: choose a chart and variables."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import state


HINTS = {
    "Histogram": "Best for: shape of one number (for example, age or marks).",
    "Boxplot": "Best for: spread, quartiles and outliers.",
    "Violin plot": "Best for: shape and density of a number across groups.",
    "Bar chart (counts)": "Best for: comparing how many fall in each category.",
    "Bar chart (group averages)": "Best for: comparing the average of a number across groups.",
    "Pie chart": "Best for: simple part-to-whole shares with few categories.",
    "Donut chart": "Best for: part-to-whole shares, like a pie with a hole.",
    "Scatter plot": "Best for: relationship between two numbers (for example, height and weight).",
    "Bubble chart": "Best for: relationship between two numbers, with a third number shown as size.",
    "Line chart": "Best for: trends over time.",
    "Area chart": "Best for: trends and size of values over time.",
    "Correlation heatmap": "Best for: patterns of correlation between many numbers.",
    "Pair plot (scatter matrix)": "Best for: all pairwise relationships between several numbers at once.",
}


def page():
    st.subheader("Visualization studio")
    st.caption("Choose a chart type, then the variables. Hover over a graph for values; the camera icon saves it as a picture.")
    df = state.need_data()
    if df is None:
        return
    numeric = state.numeric_columns(df)
    kind = st.selectbox("Chart type", list(HINTS))
    st.caption(HINTS[kind])
    others = list(df.columns)

    if kind not in ("Bar chart (counts)", "Pie chart", "Donut chart", "Bar chart (group averages)") and not numeric:
        st.info("This chart needs at least one numeric column.")
        return

    if kind == "Histogram":
        v = st.selectbox("Numeric variable", numeric)
        bins = st.slider("Number of bins", 3, 50, 12)
        colour = st.selectbox("Split by (optional)", ["None"] + [c for c in state.group_columns(df) if c != v])
        st.plotly_chart(px.histogram(df, x=v, nbins=bins, marginal="box", color=None if colour == "None" else colour,
                                     barmode="overlay", opacity=0.75), use_container_width=True)
    elif kind in ("Boxplot", "Violin plot"):
        v = st.selectbox("Numeric variable", numeric)
        g = st.selectbox("Group by (optional)", ["None"] + [c for c in state.group_columns(df) if c != v])
        func = px.box if kind == "Boxplot" else px.violin
        kwargs = {"points": "all"} if kind == "Boxplot" else {"box": True, "points": "all"}
        st.plotly_chart(func(df, y=v, x=None if g == "None" else g, **kwargs), use_container_width=True)
    elif kind in ("Bar chart (counts)", "Pie chart", "Donut chart"):
        v = st.selectbox("Category variable", state.group_columns(df, 40) or others)
        freq = df[v].astype(str).value_counts().rename_axis("Category").reset_index(name="Frequency")
        if kind.startswith("Bar"):
            st.plotly_chart(px.bar(freq, x="Category", y="Frequency", text="Frequency"), use_container_width=True)
        else:
            st.plotly_chart(px.pie(freq, names="Category", values="Frequency", hole=0.5 if kind.startswith("Donut") else 0),
                            use_container_width=True)
    elif kind == "Bar chart (group averages)":
        cats = state.group_columns(df, 40)
        if not cats or not numeric:
            st.info("Needs a category column and a numeric column.")
            return
        c1, c2 = st.columns(2)
        g = c1.selectbox("Group by", cats)
        choices = [c for c in numeric if c != g]
        if not choices:
            st.info("Needs a numeric column different from the grouping column.")
            return
        v = c2.selectbox("Average of", choices)
        avg = df.groupby(g)[v].mean().reset_index()
        st.plotly_chart(px.bar(avg, x=g, y=v, text_auto=".2f"), use_container_width=True)
    elif kind == "Bubble chart":
        if len(numeric) < 3:
            st.info("A bubble chart needs at least three numeric columns (X, Y and size).")
            return
        c1, c2, c3 = st.columns(3)
        xv = c1.selectbox("X variable", numeric)
        yv = c2.selectbox("Y variable", [c for c in numeric if c != xv])
        sv = c3.selectbox("Bubble size", [c for c in numeric if c not in (xv, yv)])
        data = df[[xv, yv, sv]].dropna()
        data = data[data[sv] > 0]
        if data.empty:
            st.warning("Bubble size needs positive values.")
            return
        st.plotly_chart(px.scatter(data, x=xv, y=yv, size=sv, opacity=0.7), use_container_width=True)
    elif kind == "Area chart":
        c1, c2 = st.columns(2)
        xv = c1.selectbox("X axis (time or order)", others)
        ys = c2.multiselect("Y variable(s)", numeric, default=numeric[:1])
        if ys:
            st.plotly_chart(px.area(df, x=xv, y=ys), use_container_width=True)
    elif kind == "Pair plot (scatter matrix)":
        if len(numeric) < 2:
            st.info("Needs at least two numeric columns.")
            return
        chosen = st.multiselect("Variables (2 to 5)", numeric, default=numeric[:min(4, len(numeric))])
        if len(chosen) < 2:
            st.info("Choose at least two variables.")
            return
        st.plotly_chart(px.scatter_matrix(df[chosen[:5]]), use_container_width=True)
    elif kind == "Scatter plot":
        if len(numeric) < 2:
            st.info("Needs at least two numeric columns.")
            return
        c1, c2 = st.columns(2)
        xv = c1.selectbox("X variable", numeric)
        yv = c2.selectbox("Y variable", [c for c in numeric if c != xv])
        colour = st.selectbox("Colour by (optional)", ["None"] + [c for c in others if c not in (xv, yv) and df[c].nunique() <= 12])
        fig = px.scatter(df, x=xv, y=yv, color=None if colour == "None" else colour)
        pair = df[[xv, yv]].dropna()
        if st.checkbox("Show best-fit line", value=True) and len(pair) > 2:
            slope, intercept = np.polyfit(pair[xv], pair[yv], 1)
            xs = np.array([pair[xv].min(), pair[xv].max()])
            fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", name="Best-fit line", line={"color": "#111827", "dash": "dash"}))
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Pearson correlation (r)", f"{pair[xv].corr(pair[yv]):.3f}")
    elif kind == "Line chart":
        c1, c2 = st.columns(2)
        xv = c1.selectbox("X axis (time or order)", others)
        ys = c2.multiselect("Y variable(s)", numeric, default=numeric[:1])
        if ys:
            st.plotly_chart(px.line(df, x=xv, y=ys, markers=True), use_container_width=True)
    else:
        if len(numeric) < 2:
            st.info("Needs at least two numeric columns.")
            return
        st.plotly_chart(px.imshow(df[numeric].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r"),
                        use_container_width=True)
