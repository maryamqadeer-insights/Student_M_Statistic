"""Step 2: Normal distribution and one-sample Z / t tests with live graphs."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

TAILS = {
    "Two-tailed (H1: mean is different)": "two",
    "Right-tailed (H1: mean is greater)": "right",
    "Left-tailed (H1: mean is smaller)": "left",
}


def one_sample_test(mean, mu0, sd, n, alpha, tail, use_t):
    """Return statistic, list of critical values, p-value and degrees of freedom."""
    df = n - 1 if use_t else None
    dist = stats.t(df) if use_t else stats.norm()
    statistic = (mean - mu0) / (sd / np.sqrt(n))
    if tail == "two":
        c = dist.ppf(1 - alpha / 2)
        return statistic, [-c, c], 2 * dist.sf(abs(statistic)), df
    if tail == "right":
        return statistic, [dist.ppf(1 - alpha)], dist.sf(statistic), df
    return statistic, [dist.ppf(alpha)], dist.cdf(statistic), df


def shade(fig, x, y, mask, name, colour):
    if mask.any():
        fig.add_trace(go.Scatter(x=x[mask], y=y[mask], fill="tozeroy", mode="lines",
                                 line={"color": colour}, name=name))


def normal_page():
    st.subheader("Normal distribution")
    st.caption("Move the sliders. The orange area is the probability between your two values.")
    c1, c2 = st.columns(2)
    mu = c1.slider("Mean (μ)", 0.0, 100.0, 50.0, 1.0)
    sd = c2.slider("Standard deviation (σ)", 1.0, 25.0, 10.0, 0.5)
    low, high = st.slider("Find the probability between", 0.0, 100.0, (40.0, 60.0), 1.0)

    x = np.linspace(mu - 4 * sd, mu + 4 * sd, 800)
    y = stats.norm.pdf(x, mu, sd)
    fig = go.Figure(go.Scatter(x=x, y=y, name="Normal curve", line={"color": "#4f46e5", "width": 3}))
    shade(fig, x, y, (x >= low) & (x <= high), "Selected area", "#f59e0b")
    fig.update_layout(xaxis_title="x", yaxis_title="Density")
    st.plotly_chart(fig, use_container_width=True)

    p = stats.norm.cdf(high, mu, sd) - stats.norm.cdf(low, mu, sd)
    st.metric(f"P({low:g} < X < {high:g})", f"{p:.4f}")
    st.write(f"Z-scores: **{(low - mu) / sd:.2f}** to **{(high - mu) / sd:.2f}**, using z = (x − μ) / σ")


def test_page():
    st.subheader("One-sample Z-test and t-test")
    st.caption("Fill in the boxes. The graph, p-value and decision update by themselves. Red area = critical region.")
    test = st.radio("Test", ["Z-test (population SD known)", "t-test (population SD unknown)"])
    use_t = test.startswith("t")
    c1, c2, c3 = st.columns(3)
    mu0 = c1.number_input("Hypothesised mean (μ₀)", value=50.0)
    mean = c2.number_input("Sample mean (x̄)", value=53.6)
    sd = c3.number_input("Sample SD (s)" if use_t else "Population SD (σ)", min_value=0.0001, value=10.0)
    n = c1.number_input("Sample size (n)", min_value=2, value=25, step=1)
    alpha = c2.selectbox("Significance level (α)", [0.01, 0.05, 0.10], index=1)
    tail = TAILS[c3.selectbox("Alternative hypothesis", list(TAILS), help="Choose this before seeing the result.")]

    statistic, critical, p, df = one_sample_test(mean, mu0, sd, int(n), alpha, tail, use_t)
    dist = stats.t(df) if use_t else stats.norm()
    letter = "t" if use_t else "z"

    edge = max(4.0, abs(statistic) + 1, max(abs(c) for c in critical) + 1)
    edge = min(edge, 12.0)
    x = np.linspace(-edge, edge, 1200)
    y = dist.pdf(x)
    fig = go.Figure(go.Scatter(x=x, y=y, name=f"{letter} curve", line={"color": "#4f46e5", "width": 3}))
    if tail in ("two", "left"):
        shade(fig, x, y, x <= critical[0], "Critical region", "#ef4444")
    if tail in ("two", "right"):
        shade(fig, x, y, x >= critical[-1], "Critical region", "#ef4444")
    if abs(statistic) <= edge:
        fig.add_vline(x=statistic, line_dash="dash", annotation_text=f"{letter} = {statistic:.3f}")
    else:
        st.caption("The test statistic lies beyond the edge of the graph.")
    st.plotly_chart(fig, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"{letter} statistic", f"{statistic:.3f}")
    m2.metric("Critical value", ("±" if tail == "two" else "") + f"{critical[-1]:.3f}")
    m3.metric("p-value", "< 0.0001" if p < 0.0001 else f"{p:.4f}")

    if p <= alpha:
        st.success(f"Reject H₀ at α = {alpha}: the data give evidence for H1.")
    else:
        st.info(f"Do not reject H₀ at α = {alpha}: there is not enough evidence. This does not prove H₀ is true.")

    with st.expander("Step-by-step working", expanded=True):
        st.write(f"Standard error = {sd:g} / √{int(n)} = **{sd / np.sqrt(n):.4f}**")
        st.write(f"{letter} = ({mean:g} − {mu0:g}) / {sd / np.sqrt(n):.4f} = **{statistic:.4f}**")
        if use_t:
            st.write(f"Degrees of freedom = n − 1 = **{df}**")
    st.caption("Assumes a random sample, and a normal population or a large enough sample.")


def t_animation_page():
    st.subheader("Watch t approach the Normal curve")
    st.write("Press **Play**. As degrees of freedom grow, the t curve gets closer to Normal.")
    x = np.linspace(-5, 5, 400)
    dfs = [1, 2, 3, 5, 8, 12, 20, 30, 60, 120]
    normal = go.Scatter(x=x, y=stats.norm.pdf(x), name="Normal", line={"dash": "dash", "color": "#f59e0b"})

    def curve(d):
        return go.Scatter(x=x, y=stats.t.pdf(x, d), name="t", line={"color": "#4f46e5", "width": 3})

    frames = [go.Frame(data=[normal, curve(d)], name=str(d),
                       layout={"title": {"text": f"Degrees of freedom = {d}"}}) for d in dfs]
    play = {"label": "▶ Play", "method": "animate",
            "args": [None, {"frame": {"duration": 700, "redraw": True}, "fromcurrent": False}]}
    fig = go.Figure(data=[normal, curve(1)], frames=frames)
    fig.update_layout(title="Degrees of freedom = 1", yaxis_range=[0, 0.43],
                      updatemenus=[{"type": "buttons", "buttons": [play]}])
    st.plotly_chart(fig, use_container_width=True)
