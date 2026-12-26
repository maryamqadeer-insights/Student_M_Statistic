"""Correlation and linear regression (simple and multiple) with diagnostics."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

import state


def ols(X, y, names):
    """Ordinary least squares with an intercept. X is a 2-D array without the constant."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    if np.ptp(y) == 0:
        raise ValueError("The Y variable has the same value in every row, so there is nothing to explain.")
    A = np.column_stack([np.ones(n), X])
    p = A.shape[1]
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    fitted = A @ beta
    resid = y - fitted
    df = n - p
    if df <= 0:
        raise ValueError("Not enough rows for this many predictors.")
    rss, tss = float(resid @ resid), float(((y - y.mean()) ** 2).sum())
    sigma2 = rss / df
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(A.T @ A)))
    t = beta / se
    pv = 2 * stats.t.sf(np.abs(t), df)
    r2 = 1 - rss / tss
    k = p - 1
    f = ((tss - rss) / k) / sigma2
    return {
        "table": pd.DataFrame({"Term": ["Intercept"] + list(names), "Coefficient": beta, "Std. error": se, "t": t, "p-value": pv}),
        "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / df, "F": f, "pF": float(stats.f.sf(f, k, df)),
        "df": df, "rmse": float(np.sqrt(sigma2)), "fitted": fitted, "resid": resid, "n": n, "k": k, "A": A,
        "dw": float(np.sum(np.diff(resid) ** 2) / rss),
    }


def vif(X, names):
    X = np.asarray(X, float)
    out = {}
    for j, name in enumerate(names):
        others = np.delete(X, j, axis=1)
        r2 = ols(others, X[:, j], [str(i) for i in range(others.shape[1])])["r2"] if others.shape[1] else 0.0
        out[name] = 1 / (1 - r2) if r2 < 1 else np.inf
    return out


def corr_test(x, y):
    if np.ptp(np.asarray(x, float)) == 0 or np.ptp(np.asarray(y, float)) == 0:
        raise ValueError("One variable has the same value in every row, so correlation cannot be calculated.")
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    return {"pearson": float(pr), "p_pearson": float(pp), "spearman": float(sr), "p_spearman": float(sp)}


def strength(r):
    a = abs(r)
    word = "very weak" if a < 0.2 else "weak" if a < 0.4 else "moderate" if a < 0.6 else "strong" if a < 0.8 else "very strong"
    return f"{word} {'positive' if r > 0 else 'negative' if r < 0 else ''}".strip()


def page():
    st.subheader("Correlation and regression")
    df = state.need_data()
    if df is None:
        return
    numeric = state.numeric_columns(df)
    if len(numeric) < 2:
        st.warning("Needs at least two numeric columns.")
        return
    tab1, tab2 = st.tabs(["Correlation", "Regression"])

    with tab1:
        c1, c2 = st.columns(2)
        a = c1.selectbox("X variable", numeric, key="cx")
        b = c2.selectbox("Y variable", [c for c in numeric if c != a], key="cy")
        pair = df[[a, b]].dropna()
        if len(pair) < 3:
            st.warning("Need at least 3 complete pairs.")
        else:
            try:
                r = corr_test(pair[a], pair[b])
            except ValueError as error:
                st.warning(str(error))
                return
            slope, intercept = np.polyfit(pair[a], pair[b], 1)
            xs = np.array([pair[a].min(), pair[a].max()])
            fig = px.scatter(pair, x=a, y=b)
            fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", line={"color": "#f59e0b", "width": 3}, name="Best-fit line"))
            st.plotly_chart(fig, use_container_width=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Pearson r", f"{r['pearson']:.3f}", help=f"p-value {state.fmt_p(r['p_pearson'])}")
            m2.metric("Spearman ρ", f"{r['spearman']:.3f}", help=f"p-value {state.fmt_p(r['p_spearman'])}")
            m3.metric("r²", f"{r['pearson'] ** 2:.3f}")
            st.write(f"The linear relationship is **{strength(r['pearson'])}** (Pearson p-value {state.fmt_p(r['p_pearson'])}). "
                     "Correlation does not prove causation. Spearman is better when the relationship is curved but steadily rising or falling, or when outliers exist.")
        st.markdown("**Correlation matrix**")
        st.plotly_chart(px.imshow(df[numeric].corr(), text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r"),
                        use_container_width=True)

    with tab2:
        y = st.selectbox("Outcome (Y)", numeric, key="ry")
        options = [c for c in df.columns if c != y]
        default = [c for c in numeric if c != y][:1]
        xs_chosen = st.multiselect("Predictors (X): numeric or category columns", options, default=default)
        if not xs_chosen:
            st.info("Choose at least one predictor.")
            return
        data = df[[y] + xs_chosen].dropna()
        X = pd.get_dummies(data[xs_chosen], drop_first=True, dtype=float)
        if len(data) <= X.shape[1] + 2:
            st.warning(f"Not enough rows ({len(data)}) for {X.shape[1]} predictor terms. Use fewer predictors.")
            return
        if (X.std() == 0).any():
            st.warning("A predictor has no variation. Remove it.")
            return
        try:
            r = ols(X.values, data[y].values, list(X.columns))
        except ValueError as error:
            st.warning(str(error))
            return
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{r['r2']:.3f}"); c2.metric("Adjusted R²", f"{r['adj_r2']:.3f}")
        c3.metric("Model F p-value", state.fmt_p(r["pF"])); c4.metric("Residual SD", f"{r['rmse']:.3f}")
        st.dataframe(r["table"].round(4), use_container_width=True, hide_index=True)
        terms = " ".join(f"{'+' if c >= 0 else '−'} {abs(c):.3f}×{n}" for c, n in zip(r["table"]["Coefficient"][1:], X.columns))
        st.write(f"**Fitted equation:** {y} = {r['table']['Coefficient'][0]:.3f} {terms}")
        st.write(f"The model explains **{r['r2']:.1%}** of the variation in {y} in this sample. "
                 "Each coefficient is the expected change in Y for a one-unit rise in that predictor, holding the others fixed. "
                 "Category predictors are compared with their first (reference) category.")

        if X.shape[1] == 1:
            xs_ = X.iloc[:, 0]
            fig = px.scatter(x=xs_, y=data[y], labels={"x": X.columns[0], "y": y})
            order = np.argsort(xs_.values)
            fig.add_trace(go.Scatter(x=xs_.values[order], y=r["fitted"][order], mode="lines", line={"color": "#f59e0b", "width": 3}, name="Fitted line"))
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Diagnostics**")
        d1, d2 = st.columns(2)
        fig = px.scatter(x=r["fitted"], y=r["resid"], labels={"x": "Fitted values", "y": "Residuals"}, title="Residuals vs fitted")
        fig.add_hline(y=0, line_dash="dash")
        d1.plotly_chart(fig, use_container_width=True)
        osm, osr = stats.probplot(r["resid"], dist="norm", fit=False)
        fig = px.scatter(x=osm, y=osr, labels={"x": "Theoretical quantiles", "y": "Residuals"}, title="Normal Q-Q plot of residuals")
        lo, hi = float(np.min(osm)), float(np.max(osm))
        fig.add_shape(type="line", x0=lo, x1=hi, y0=lo * r["resid"].std(), y1=hi * r["resid"].std(), line_dash="dash")
        d2.plotly_chart(fig, use_container_width=True)
        notes = [f"Durbin-Watson = {r['dw']:.2f} (about 2 means little autocorrelation; most useful for time-ordered data)."]
        if X.shape[1] > 1:
            vifs = vif(X.values, list(X.columns))
            notes.append("VIF: " + ", ".join(f"{k} {v:.1f}" for k, v in vifs.items()) + " (above about 5 to 10 suggests overlapping predictors).")
        for line in notes:
            st.caption(line)
        st.caption("Look for: no curve or funnel shape in the residual plot, and points near the line in the Q-Q plot.")
