"""Sampling distributions, the Central Limit Theorem and confidence intervals."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import state


def _bimodal(rng, size):
    pick = rng.random(size) < 0.5
    return np.where(pick, rng.normal(30, 5, size), rng.normal(70, 5, size))


POPS = {
    "Normal (symmetric)": (lambda rng, size: rng.normal(50, 10, size), 50.0, 10.0),
    "Exponential (right-skewed)": (lambda rng, size: rng.exponential(10, size), 10.0, 10.0),
    "Uniform (flat)": (lambda rng, size: rng.uniform(0, 100, size), 50.0, 100 / np.sqrt(12)),
    "Bimodal (two peaks)": (_bimodal, 50.0, float(np.sqrt(425))),
}


def sample_means(name, n, reps, seed=1):
    rng = np.random.default_rng(seed)
    return POPS[name][0](rng, (reps, n)).mean(axis=1)


def ci_mean(mean, sd, n, conf):
    me = stats.t.ppf(1 - (1 - conf) / 2, n - 1) * sd / np.sqrt(n)
    return mean - me, mean + me


def ci_proportion(x, n, conf):
    """Wilson score interval."""
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = x / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def ci_variance(s2, n, conf):
    a = 1 - conf
    return (n - 1) * s2 / stats.chi2.ppf(1 - a / 2, n - 1), (n - 1) * s2 / stats.chi2.ppf(a / 2, n - 1)


def clt_page():
    st.subheader("Sampling and the Central Limit Theorem")
    st.caption("Take many samples from a population, compute each sample mean, and see what the means look like.")
    name = st.selectbox("Population shape", list(POPS))
    gen, mu, sigma = POPS[name]
    c1, c2 = st.columns(2)
    n = c1.slider("Sample size (n)", 1, 100, 5)
    reps = c2.slider("Number of samples", 200, 5000, 2000, 200)
    means = sample_means(name, n, reps)

    left, right = st.columns(2)
    pop = gen(np.random.default_rng(0), 20000)
    left.plotly_chart(go.Figure(go.Histogram(x=pop, nbinsx=50, marker_color="#94a3b8")).update_layout(
        title="Population", showlegend=False, xaxis_title="Value"), use_container_width=True)
    se = sigma / np.sqrt(n)
    xs = np.linspace(means.min(), means.max(), 300)
    fig = go.Figure(go.Histogram(x=means, nbinsx=40, histnorm="probability density", marker_color="#4f46e5", name="Sample means"))
    fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, mu, se), line={"color": "#f59e0b", "width": 3}, name="Normal curve"))
    fig.update_layout(title=f"Distribution of {reps} sample means", xaxis_title="Sample mean", showlegend=False)
    right.plotly_chart(fig, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Population mean μ", f"{mu:.2f}")
    m2.metric("Mean of sample means", f"{means.mean():.2f}")
    m3.metric("Theory: σ/√n", f"{se:.2f}")
    m4.metric("Observed SD of means", f"{means.std(ddof=1):.2f}")
    st.write("The orange curve is the normal curve predicted by the CLT. Try the **Exponential** population: with n = 1 the means are skewed, "
             "and as n grows the histogram becomes bell-shaped. The spread shrinks like σ/√n.")

    with st.expander("Animation: watch the sampling distribution change as n grows"):
        ns = [1, 2, 5, 10, 30, 100]
        allm = {k: sample_means(name, k, 2000) for k in ns}
        lo, hi = min(m.min() for m in allm.values()), max(m.max() for m in allm.values())
        frames = [go.Frame(data=[go.Histogram(x=allm[k], xbins={"start": lo, "end": hi, "size": (hi - lo) / 40}, marker_color="#4f46e5")],
                           name=str(k), layout={"title": {"text": f"Sample size n = {k}"}}) for k in ns]
        fig = go.Figure(data=frames[0].data, frames=frames)
        fig.update_layout(title="Sample size n = 1", xaxis_range=[lo, hi], showlegend=False,
                          updatemenus=[{"type": "buttons", "buttons": [{"label": "▶ Play", "method": "animate",
                                        "args": [None, {"frame": {"duration": 900, "redraw": True}, "fromcurrent": False}]}]}])
        st.plotly_chart(fig, use_container_width=True)


def ci_page():
    st.subheader("Confidence intervals")
    level = st.selectbox("Confidence level", [0.90, 0.95, 0.99], index=1)
    tab1, tab2, tab3, tab4 = st.tabs(["Mean", "Proportion", "Variance / SD", "Coverage simulation"])

    with tab1:
        how = st.radio("Data source", ["Type summary numbers", "Use a column from my data"], horizontal=True, key="cim")
        if how.startswith("Type"):
            c1, c2, c3 = st.columns(3)
            mean = c1.number_input("Sample mean", value=50.0)
            sd = c2.number_input("Sample SD", min_value=0.0001, value=10.0)
            n = int(c3.number_input("Sample size", min_value=2, value=25, step=1))
        else:
            df = state.need_data()
            if df is None:
                return
            numeric = state.numeric_columns(df)
            if not numeric:
                st.warning("This dataset has no numeric column.")
                return
            x = df[st.selectbox("Column", numeric, key="cimc")].dropna()
            if len(x) < 2:
                st.warning("Need at least 2 values.")
                return
            mean, sd, n = float(x.mean()), float(x.std(ddof=1)), len(x)
        lo, hi = ci_mean(mean, sd, n, level)
        st.metric(f"{int(level * 100)}% CI for the population mean", f"({lo:.4f}, {hi:.4f})")
        st.write(f"Using t with {n - 1} degrees of freedom. Margin of error = **{(hi - lo) / 2:.4f}**. "
                 f"We are {int(level * 100)}% confident that the interval captures the true mean; this describes the method, not a probability about one interval.")

    with tab2:
        c1, c2 = st.columns(2)
        n = int(c1.number_input("Sample size", min_value=1, value=100, step=1, key="cipn"))
        x = int(c2.number_input("Number of successes", min_value=0, max_value=n, value=min(40, n), step=1, key="cipx"))
        lo, hi = ci_proportion(x, n, level)
        st.metric(f"{int(level * 100)}% CI for the proportion (sample p = {x / n:.3f})", f"({lo:.4f}, {hi:.4f})")
        st.caption("Wilson score interval, which behaves well for small samples and extreme proportions.")

    with tab3:
        c1, c2 = st.columns(2)
        sd = c1.number_input("Sample SD", min_value=0.0001, value=10.0, key="civs")
        n = int(c2.number_input("Sample size", min_value=2, value=25, step=1, key="civn"))
        lo, hi = ci_variance(sd ** 2, n, level)
        c1, c2 = st.columns(2)
        c1.metric("CI for variance σ²", f"({lo:.3f}, {hi:.3f})")
        c2.metric("CI for SD σ", f"({np.sqrt(lo):.3f}, {np.sqrt(hi):.3f})")
        st.caption("Uses the chi-square distribution and assumes the population is normal.")

    with tab4:
        pct = int(round(level * 100))
        st.write(f"Draw 100 samples from a Normal(50, 10) population and build a {pct}% confidence interval from each. "
                 f"About {pct} of the 100 intervals should capture the true mean (50). The level is set on the Confidence level box above.")
        c1, c2 = st.columns(2)
        n = c1.slider("Sample size", 5, 100, 20, key="covn")
        seed = c2.number_input("Random seed (change it to re-draw)", value=1, step=1)
        rng = np.random.default_rng(int(seed))
        xs, ys, bad_x, bad_y, hits = [], [], [], [], 0
        for i in range(100):
            s = rng.normal(50, 10, n)
            lo, hi = ci_mean(s.mean(), s.std(ddof=1), n, level)
            ok = lo <= 50 <= hi
            hits += ok
            (xs if ok else bad_x).extend([lo, hi, None])
            (ys if ok else bad_y).extend([i, i, None])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": "#4f46e5"}, name="Captures μ"))
        fig.add_trace(go.Scatter(x=bad_x, y=bad_y, mode="lines", line={"color": "#ef4444", "width": 3}, name="Misses μ"))
        fig.add_vline(x=50, line_dash="dash")
        fig.update_layout(yaxis_visible=False, xaxis_title="Value")
        st.plotly_chart(fig, use_container_width=True)
        st.metric("Intervals that captured μ = 50", f"{hits} of 100")
