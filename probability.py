"""Basic probability: two events, conditional probability, Bayes and counting."""
from math import comb, perm

import plotly.graph_objects as go
import streamlit as st


def two_events(pa, pb, pab):
    union = pa + pb - pab
    return {
        "union": union,
        "a_given_b": pab / pb if pb > 0 else None,
        "b_given_a": pab / pa if pa > 0 else None,
        "independent": abs(pab - pa * pb) < 1e-9,
        "neither": 1 - union,
    }


def bayes(prior, sensitivity, false_positive):
    positive = prior * sensitivity + (1 - prior) * false_positive
    return prior * sensitivity / positive if positive > 0 else None, positive


def venn(pa, pb, pab):
    fig = go.Figure()
    fig.add_shape(type="circle", x0=0, y0=0, x1=2, y1=2, line_color="#4f46e5", fillcolor="rgba(79,70,229,.18)")
    fig.add_shape(type="circle", x0=1.1, y0=0, x1=3.1, y1=2, line_color="#db2777", fillcolor="rgba(219,39,119,.18)")
    for x, y, text in ((0.5, 1, f"A only<br>{pa - pab:.3f}"), (1.55, 1, f"A and B<br>{pab:.3f}"), (2.6, 1, f"B only<br>{pb - pab:.3f}")):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False)
    fig.add_annotation(x=1.55, y=2.25, text=f"Neither: {1 - (pa + pb - pab):.3f}", showarrow=False)
    fig.update_xaxes(visible=False, range=[-0.2, 3.3])
    fig.update_yaxes(visible=False, range=[-0.3, 2.6], scaleanchor="x")
    fig.update_layout(height=320, margin={"l": 0, "r": 0, "t": 10, "b": 0})
    return fig


def page():
    st.subheader("Probability")
    st.caption("Three tools: two events, Bayes' theorem, and counting.")
    tab1, tab2, tab3 = st.tabs(["Two events", "Bayes' theorem", "Counting"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        pa = c1.slider("P(A)", 0.0, 1.0, 0.5, 0.01)
        pb = c2.slider("P(B)", 0.0, 1.0, 0.4, 0.01)
        low, high = max(0.0, pa + pb - 1), min(pa, pb)
        pab = c3.slider("P(A and B)", 0.0, 1.0, min(max(0.2, low), high), 0.01)
        if pab < low - 1e-9 or pab > high + 1e-9:
            st.warning(f"With these values, P(A and B) must be between {low:.2f} and {high:.2f}.")
        else:
            r = two_events(pa, pb, pab)
            st.plotly_chart(venn(pa, pb, pab), use_container_width=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("P(A or B)", f"{r['union']:.3f}")
            m2.metric("P(A | B)", "n/a" if r["a_given_b"] is None else f"{r['a_given_b']:.3f}")
            m3.metric("P(B | A)", "n/a" if r["b_given_a"] is None else f"{r['b_given_a']:.3f}")
            st.write("A and B are **independent**." if r["independent"]
                     else f"A and B are **not independent**, because P(A)P(B) = {pa * pb:.3f} differs from P(A and B) = {pab:.3f}.")
            st.caption("Addition rule: P(A or B) = P(A) + P(B) − P(A and B). Conditional: P(A | B) = P(A and B) / P(B).")

    with tab2:
        st.write("Example: a test for a condition. How likely is the condition if the test is positive?")
        c1, c2, c3 = st.columns(3)
        prior = c1.slider("Prior: P(condition)", 0.001, 0.5, 0.02, 0.001)
        sens = c2.slider("Sensitivity: P(positive | condition)", 0.5, 0.999, 0.95, 0.001)
        fpr = c3.slider("False-positive rate", 0.001, 0.5, 0.05, 0.001)
        post, positive = bayes(prior, sens, fpr)
        st.metric("P(condition | positive test)", f"{post:.3f}")
        st.write(f"Out of 10,000 people: about **{prior * 10000:.0f}** have the condition and **{prior * sens * 10000:.0f}** of them test positive; "
                 f"**{(1 - prior) * fpr * 10000:.0f}** healthy people also test positive. "
                 f"So only {post:.1%} of positive tests are true.")
        st.caption("Bayes: P(C | +) = P(+ | C)P(C) / [P(+ | C)P(C) + P(+ | not C)P(not C)]. Rare events give many false alarms.")

    with tab3:
        c1, c2 = st.columns(2)
        n = c1.number_input("Items available (n)", min_value=0, max_value=170, value=10, step=1)
        r = c2.number_input("Items chosen (r)", min_value=0, max_value=170, value=3, step=1)
        if r > n:
            st.warning("r cannot be larger than n.")
        else:
            c1, c2 = st.columns(2)
            c1.metric("Permutations nPr (order matters)", f"{perm(int(n), int(r)):,}")
            c2.metric("Combinations nCr (order does not matter)", f"{comb(int(n), int(r)):,}")
