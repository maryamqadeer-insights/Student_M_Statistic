"""Time series basics: trend, moving average, smoothing, forecast, seasonality and ACF."""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import state


def moving_average(y, window):
    return pd.Series(y).rolling(window).mean().to_numpy()


def linear_trend(y, horizon=0):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        raise ValueError("At least two observations are required to estimate a trend.")
    t = np.arange(len(y))
    slope, intercept = np.polyfit(t, y, 1)
    future_t = np.arange(len(y), len(y) + horizon)
    return intercept + slope * t, intercept + slope * future_t, slope


def ses(y, alpha, horizon=0):
    """Simple exponential smoothing: returns fitted values and a flat forecast."""
    y = np.asarray(y, dtype=float)
    if len(y) < 1:
        raise ValueError("At least one observation is required.")
    level = y[0]
    fitted = [level]
    for v in y[1:]:
        level = alpha * v + (1 - alpha) * level
        fitted.append(level)
    return np.array(fitted), np.full(horizon, level)


def holt(y, alpha, beta, horizon=0):
    """Holt's linear method: level plus trend."""
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        raise ValueError("Holt forecasting requires at least two observations.")
    level, trend = y[0], y[1] - y[0]
    fitted = [y[0]]
    for v in y[1:]:
        fitted.append(level + trend)
        new_level = alpha * v + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    forecasts = np.array([level + (h + 1) * trend for h in range(horizon)])
    return np.array(fitted), forecasts


def decompose(y, period):
    """Additive decomposition: centred moving-average trend, seasonal pattern, remainder."""
    y = np.asarray(y, dtype=float)
    if period < 2 or len(y) < 2 * period:
        raise ValueError("Decomposition requires at least two complete seasons.")
    s = pd.Series(y)
    if period % 2 == 0:
        trend = s.rolling(period, center=True).mean().rolling(2, center=True).mean().shift(-1)
    else:
        trend = s.rolling(period, center=True).mean()
    detr = s - trend
    pattern = detr.groupby(np.arange(len(s)) % period).mean()
    pattern -= pattern.mean()
    seasonal = np.array([pattern[i % period] for i in range(len(s))])
    return trend.to_numpy(), seasonal, (s - trend - seasonal).to_numpy()


def acf(y, nlags):
    y = np.asarray(y, dtype=float)
    if len(y) < 2 or not np.isfinite(y).all():
        return None
    y = y - np.mean(y)
    denom = float(y @ y)
    if denom == 0:
        return None
    nlags = max(0, min(int(nlags), len(y) - 1))
    return np.array([
        float(y[: len(y) - k] @ y[k:]) / denom
        for k in range(nlags + 1)
    ])


def errors(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) == 0 or len(actual) != len(predicted):
        return np.nan, np.nan
    e = actual - predicted
    return float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2)))


def page():
    st.subheader("Time series")
    st.caption("A first toolkit for data recorded over time. These are learning tools, not professional forecasting models.")
    df = state.need_data(extra_sample=state.sample_time_series)
    if df is None:
        return

    numeric = state.numeric_columns(df)
    if not numeric:
        st.warning("Needs a numeric column.")
        return

    c1, c2 = st.columns(2)
    value = c1.selectbox("Measure", numeric)
    labels = ["(row number)"] + [c for c in df.columns if c != value]
    default = 1 if len(labels) > 1 else 0
    label_col = c2.selectbox("Time label column", labels, index=default)

    data = df[[value] + ([] if label_col == "(row number)" else [label_col])].copy()
    data[value] = pd.to_numeric(data[value], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=[value]).reset_index(drop=True)

    if label_col != "(row number)":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(data[label_col], errors="coerce")
        if dates.notna().mean() >= 0.8:
            if st.checkbox("Dates detected: sort from oldest to newest", value=True):
                data = data.assign(_d=dates).dropna(subset=["_d"]).sort_values("_d").drop(columns="_d").reset_index(drop=True)
                st.caption("Rows are now in date order.")
        else:
            st.caption("This column does not look like dates, so rows are used in their current order (assumed oldest first).")

    y = data[value].to_numpy(dtype=float)
    x = np.arange(len(y)) if label_col == "(row number)" else data[label_col].astype(str).to_numpy()

    if not np.isfinite(y).all():
        st.warning("The selected series contains non-finite values. Clean the data and try again.")
        return
    if len(y) < 6:
        st.warning(f"Need at least 6 valid numeric observations; found {len(y)}.")
        return

    t1, t2, t3, t4, t5 = st.tabs(["Trend", "Moving average", "Smoothing and forecast", "Seasonality", "Autocorrelation"])

    with t1:
        fit, _, slope = linear_trend(y)
        fig = go.Figure([
            go.Scatter(x=x, y=y, mode="lines+markers", name=value),
            go.Scatter(x=x, y=fit, mode="lines", name="Linear trend",
                       line={"dash": "dash", "color": "#f59e0b"})
        ])
        st.plotly_chart(fig, use_container_width=True)
        st.write(f"The straight-line trend changes by **{slope:.4g}** per period on average.")

    with t2:
        max_window = min(24, len(y) // 2)
        w = st.slider("Window (periods)", min_value=2, max_value=max_window,
                      value=min(3, max_window))
        fig = go.Figure([
            go.Scatter(x=x, y=y, mode="lines+markers", name=value),
            go.Scatter(x=x, y=moving_average(y, w), mode="lines",
                       name=f"{w}-period moving average", line={"width": 3})
        ])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("A larger window smooths more but reacts more slowly to changes.")

    with t3:
        method = st.radio(
            "Method",
            ["Simple exponential smoothing", "Holt (level + trend)", "Linear trend"],
            horizontal=True
        )
        horizon = st.slider("Forecast periods ahead", 1, 24, 6)
        max_hold = min(24, len(y) // 3)
        hold = st.slider("Hold back the last periods to test accuracy",
                         0, max_hold, min(6, len(y) // 4))
        alpha = st.slider("α (level smoothing)", 0.05, 1.0, 0.4, 0.05) if method != "Linear trend" else None
        beta = st.slider("β (trend smoothing)", 0.05, 1.0, 0.2, 0.05) if method.startswith("Holt") else None

        def run(series, h):
            if method.startswith("Simple"):
                return ses(series, alpha, h)
            if method.startswith("Holt"):
                return holt(series, alpha, beta, h)
            fit_values, forecast_values, _ = linear_trend(series, h)
            return fit_values, forecast_values

        if hold:
            training = y[:-hold]
            if len(training) < 2:
                st.info("Not enough training observations for this accuracy check.")
            else:
                _, test_fc = run(training, hold)
                mae, rmse = errors(y[-hold:], test_fc)
                m1, m2 = st.columns(2)
                m1.metric(f"MAE on the last {hold} periods", f"{mae:.3f}")
                m2.metric("RMSE", f"{rmse:.3f}")

        fit, fc = run(y, horizon)
        future = (
            [f"+{i}" for i in range(1, horizon + 1)]
            if label_col != "(row number)"
            else list(range(len(y), len(y) + horizon))
        )
        fig = go.Figure([
            go.Scatter(x=x, y=y, mode="lines+markers", name="Actual"),
            go.Scatter(x=x, y=fit, mode="lines", name="Fitted", line={"dash": "dot"}),
            go.Scatter(x=future, y=fc, mode="lines+markers", name="Forecast",
                       line={"color": "#ef4444", "width": 3})
        ])
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Forecasts are extrapolations and become unreliable further ahead. Simple smoothing gives a flat forecast and ignores trend and seasonality.")

    with t4:
        period = st.number_input(
            "Length of one season (12 for monthly data with a yearly pattern)",
            min_value=2, max_value=60, value=12, step=1
        )
        period = int(period)
        if len(y) < 2 * period:
            st.info(f"Need at least {2 * period} observations for this season length.")
        else:
            trend, seasonal, remainder = decompose(y, period)
            fig = go.Figure()
            for name, series in (("Trend", trend), ("Seasonal pattern", seasonal), ("Remainder", remainder)):
                fig.add_trace(go.Scatter(x=x, y=series, mode="lines", name=name))
            st.plotly_chart(fig, use_container_width=True)
            pattern = pd.Series(seasonal[:period], name="Seasonal effect").round(3)
            st.write("Average seasonal effect by position in the season:")
            st.dataframe(pattern.to_frame().T, use_container_width=True)
            st.caption("Additive decomposition: observed = trend + seasonal + remainder.")

    with t5:
        max_lags = min(40, len(y) // 2)
        lags = st.slider(
            "Lags",
            min_value=1,
            max_value=max_lags,
            value=min(20, max_lags)
        )
        values = acf(y, lags)
        if values is None:
            st.warning("The series is constant or does not contain enough valid observations, so autocorrelation cannot be calculated.")
        else:
            bound = 1.96 / np.sqrt(len(y))
            fig = go.Figure(go.Bar(x=list(range(len(values))), y=values))
            fig.add_hline(y=bound, line_dash="dash")
            fig.add_hline(y=-bound, line_dash="dash")
            fig.update_layout(xaxis_title="Lag", yaxis_title="Autocorrelation")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Bars outside the dashed lines (about ±1.96/√n) suggest real correlation with the past. A slow decline points to a trend; regular peaks point to seasonality.")
