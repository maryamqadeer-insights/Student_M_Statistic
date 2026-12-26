"""Probability distributions with live parameters, areas and quantiles."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# name: (discrete?, [(key, label, min, max, default, step)])
SPECS = {
    "Normal": (False, [("mu", "Mean (μ)", -50.0, 100.0, 50.0, 1.0), ("sigma", "Standard deviation (σ)", 0.5, 30.0, 10.0, 0.5)]),
    "Student t": (False, [("df", "Degrees of freedom", 1, 200, 10, 1)]),
    "Chi-square": (False, [("df", "Degrees of freedom", 1, 100, 5, 1)]),
    "F": (False, [("d1", "Numerator df", 1, 100, 5, 1), ("d2", "Denominator df", 3, 200, 20, 1)]),
    "Exponential": (False, [("rate", "Rate (λ)", 0.1, 5.0, 1.0, 0.1)]),
    "Uniform": (False, [("a", "Minimum (a)", -20.0, 50.0, 0.0, 1.0), ("w", "Width (b − a)", 1.0, 100.0, 10.0, 1.0)]),
    "Binomial": (True, [("n", "Trials (n)", 1, 100, 10, 1), ("p", "Success probability (p)", 0.01, 0.99, 0.5, 0.01)]),
    "Poisson": (True, [("mu", "Mean rate (λ)", 0.1, 40.0, 4.0, 0.1)]),
}
KINDS = ["P(X ≤ a)", "P(X ≥ a)", "P(a ≤ X ≤ b)"]


def make(name, p):
    if name == "Normal": return stats.norm(p["mu"], p["sigma"])
    if name == "Student t": return stats.t(p["df"])
    if name == "Chi-square": return stats.chi2(p["df"])
    if name == "F": return stats.f(p["d1"], p["d2"])
    if name == "Exponential": return stats.expon(scale=1 / p["rate"])
    if name == "Uniform": return stats.uniform(p["a"], p["w"])
    if name == "Binomial": return stats.binom(int(p["n"]), p["p"])
    return stats.poisson(p["mu"])


def prob(dist, discrete, kind, a, b):
    if kind == KINDS[0]:
        return float(dist.cdf(a))
    if kind == KINDS[1]:
        return float(dist.sf(a - 1) if discrete else dist.sf(a))
    return float(dist.cdf(b) - (dist.cdf(a - 1) if discrete else dist.cdf(a)))


def plot_range(name, dist, discrete):
    if discrete:
        lo, hi = int(max(dist.ppf(0.0005), 0)), int(dist.ppf(0.9995)) + 1
        return lo, hi
    lo, hi = dist.ppf(0.005), dist.ppf(0.995)
    if name == "Student t":
        lo, hi = max(lo, -8), min(hi, 8)
    pad = 0.15 * (hi - lo)
    lo = lo - pad
    if name in ("Chi-square", "F", "Exponential"):
        lo = max(lo, 0)
    return lo, hi + pad


def shape_word(skew):
    if skew > 0.5: return "right-skewed (long tail on the right)"
    if skew < -0.5: return "left-skewed (long tail on the left)"
    return "roughly symmetric"


def page():
    st.subheader("Probability distributions")
    st.caption("Choose a distribution, move the sliders, then pick the probability you want. The shaded part of the graph is that probability.")
    name = st.selectbox("Distribution", list(SPECS))
    discrete, specs = SPECS[name]
    cols = st.columns(len(specs))
    params = {}
    for col, (key, label, lo, hi, default, step) in zip(cols, specs):
        params[key] = col.slider(label, lo, hi, default, step, key=f"{name}_{key}")
    dist = make(name, params)

    lo, hi = plot_range(name, dist, discrete)
    kind = st.radio("Probability to find", KINDS, horizontal=True)
    mean = float(dist.mean())
    default_a = int(round(mean)) if discrete else float(round(mean, 2))
    c1, c2 = st.columns(2)
    if discrete:
        a = c1.number_input("a", value=default_a, step=1)
        b = c2.number_input("b", value=default_a + 2, step=1)
    else:
        a = c1.number_input("a", value=default_a)
        b = c2.number_input("b", value=float(round(mean + float(dist.std()), 2)))
    if kind == KINDS[2] and b < a:
        st.warning("b must be at least a.")
        return
    p = prob(dist, discrete, kind, a, b)

    fig = go.Figure()
    if discrete:
        x = np.arange(lo, hi + 1)
        inside = {KINDS[0]: x <= a, KINDS[1]: x >= a, KINDS[2]: (x >= a) & (x <= b)}[kind]
        fig.add_bar(x=x, y=dist.pmf(x), marker_color=np.where(inside, "#f59e0b", "#4f46e5"))
        fig.update_layout(yaxis_title="P(X = x)")
    else:
        x = np.linspace(lo, hi, 800)
        y = dist.pdf(x)
        fig.add_trace(go.Scatter(x=x, y=y, line={"color": "#4f46e5", "width": 3}, name="Density"))
        mask = {KINDS[0]: x <= a, KINDS[1]: x >= a, KINDS[2]: (x >= a) & (x <= b)}[kind]
        if mask.any():
            fig.add_trace(go.Scatter(x=x[mask], y=y[mask], fill="tozeroy", mode="lines",
                                     line={"color": "#f59e0b"}, name="Selected area"))
        fig.update_layout(yaxis_title="Density")
    fig.update_layout(xaxis_title="x", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    label = {KINDS[0]: f"P(X ≤ {a:g})", KINDS[1]: f"P(X ≥ {a:g})", KINDS[2]: f"P({a:g} ≤ X ≤ {b:g})"}[kind]
    st.metric(label, f"{p:.4f}")

    m, v, s, k = (float(t) for t in dist.stats(moments="mvsk"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Mean", f"{m:.4g}" if np.isfinite(m) else "undefined")
    c2.metric("Standard deviation", f"{np.sqrt(v):.4g}" if np.isfinite(v) else "undefined")
    c3.metric("Skewness", f"{s:.3g}" if np.isfinite(s) else "undefined")
    if not (np.isfinite(m) and np.isfinite(v) and np.isfinite(s)):
        st.warning("With these degrees of freedom the tails are so heavy that the mean, SD or skewness does not exist "
                   "(for example, the t distribution has no mean at df = 1 and no finite SD at df ≤ 2). Increase the degrees of freedom to see them.")
    else:
        st.write(f"Shape: **{shape_word(s)}**.")

    with st.expander("Find a value from a probability (quantile)"):
        q = st.slider("Probability to the left, P(X ≤ x)", 0.01, 0.99, 0.95, 0.01)
        st.write(f"The value x with P(X ≤ x) = {q:.2f} is **{float(dist.ppf(q)):.4f}**.")

    if name == "Normal":
        with st.expander("Z-scores, tails and skew", expanded=True):
            for lab, value in (("a", a), ("b", b)):
                z = (value - params["mu"]) / params["sigma"]
                side = "above" if z > 0 else "below" if z < 0 else "exactly at"
                st.write(f"{lab} = {value:g} → **z = {z:.3f}**, which is {abs(z):.2f} SD {side} the mean. "
                         f"Left-tail area = {stats.norm.cdf(z):.4f}, right-tail area = {stats.norm.sf(z):.4f}, "
                         f"two-tailed p = {2 * stats.norm.sf(abs(z)):.4f}.")
            st.caption("The sign of z tells you whether a value is above or below the mean. "
                       "A normal curve is symmetric, so its skewness is 0.")
