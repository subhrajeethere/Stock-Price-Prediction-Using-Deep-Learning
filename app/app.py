"""
NSE Stock Forecasting Dashboard (Streamlit), version 2.

Run locally:   streamlit run app/app.py
Deploy:        Streamlit Community Cloud, main file path = app/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import config as C  # noqa: E402
from common.data import technical_indicators  # noqa: E402
import market  # noqa: E402
from inference import Forecaster  # noqa: E402

st.set_page_config(page_title="NSE Stock Forecasting", page_icon="📈", layout="wide")
UP, DOWN, BLUE, GREY = "#22c55e", "#ef4444", "#3b82f6", "#9ca3af"
AMBER, VIOLET, TEXT = "#fbbf24", "#a78bfa", "#e6e8ee"

# Dark Plotly template: transparent backgrounds so charts blend into the Streamlit dark theme.
_dark = pio.templates["plotly_dark"]
_dark.layout.update(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=TEXT))
_dark.layout.xaxis.update(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)")
_dark.layout.yaxis.update(gridcolor="rgba(255,255,255,0.08)", zerolinecolor="rgba(255,255,255,0.15)")
pio.templates.default = "plotly_dark"


def top_legend(y: float = 1.02, **kw):
    """Horizontal legend placed above the plotting area so it never overlaps titles/traces."""
    return dict(orientation="h", yanchor="bottom", y=y, xanchor="left", x=0,
                font=dict(size=11), **kw)


# ==========================================================================
# Cached loaders
# ==========================================================================
@st.cache_data(ttl=600, show_spinner=False)
def load_history(ticker: str) -> pd.DataFrame:
    return market.history(ticker, period="5y")


@st.cache_data(ttl=600, show_spinner=False)
def load_context(key: str) -> dict:
    return market.context(key, period="5y")


@st.cache_data(ttl=60, show_spinner=False)
def load_quote(ticker: str) -> dict:
    return market.live_quote(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def load_fundamentals(ticker: str) -> dict:
    return market.fundamentals(ticker)


@st.cache_resource(show_spinner=False)
def load_forecaster(model_key: str, stock: str, precision: str) -> Forecaster:
    return Forecaster(C.MODELS_DIR / model_key / stock, precision=precision)


def available_models(stock: str) -> dict:
    out = {}
    for key in C.MODEL_NAMES:
        d = C.MODELS_DIR / key / stock
        prec = [p for p in ("int8", "fp32") if (d / f"model_{p}.onnx").exists()]
        if prec and (d / "scaler.json").exists():
            out[key] = prec
    return out


def model_metrics(model_key: str, stock: str) -> dict | None:
    p = C.METRICS_DIR / f"{model_key}_{stock}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ==========================================================================
# Sidebar
# ==========================================================================
st.sidebar.title("📈 NSE Forecasting")
stock = st.sidebar.selectbox("Stock", list(C.STOCKS),
                             format_func=lambda k: f"{C.STOCK_NAMES[k]} ({C.STOCKS[k]})")
ticker = C.STOCKS[stock]
models_av = available_models(stock)
if models_av:
    keys = list(models_av)
    default = keys.index(C.PROPOSED_MODEL) if C.PROPOSED_MODEL in keys else 0
    model_key = st.sidebar.selectbox("Model", keys, index=default, format_func=C.SHORT_NAMES.get)
    precision = st.sidebar.radio("Precision", models_av[model_key],
                                 format_func={"int8": "INT8 (quantized)", "fp32": "FP32"}.get,
                                 horizontal=True)
else:
    model_key, precision = None, None
    st.sidebar.warning("No trained models found in `models/`. Run the notebooks first (see "
                       "README). Technical and fundamental analysis still work.")
live = st.sidebar.toggle("Auto-refresh live price (60 s)", value=True)
st.sidebar.caption("Prices from Yahoo Finance; NSE quotes are delayed by about 15 minutes.")


# ==========================================================================
# Header with live price
# ==========================================================================
st.title(C.STOCK_NAMES[stock])


def render_quote():
    try:
        q = load_quote(ticker)
    except Exception as e:
        st.warning(f"Live quote unavailable: {e}")
        return
    c1, c2, c3, c4, c5 = st.columns([1.4, 1, 1, 1, 2.6])
    c1.metric("Last price", f"₹{q['price']:,.2f}", f"{q['change']:+,.2f} ({q['change_pct']:+.2f}%)")
    c2.metric("Prev. close", f"₹{q['prev_close']:,.2f}")
    c3.metric("Day high", f"₹{q['day_high']:,.2f}")
    c4.metric("Day low", f"₹{q['day_low']:,.2f}")
    if q.get("intraday") is not None and len(q["intraday"]) > 1:
        s = q["intraday"]
        fig = go.Figure(go.Scatter(x=s.index, y=s.values, mode="lines",
                                   line=dict(color=UP if q["change"] >= 0 else DOWN, width=1.6)))
        fig.update_layout(height=90, margin=dict(l=0, r=0, t=4, b=4), showlegend=False,
                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        c5.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    if q.get("as_of"):
        st.caption(f"Quote as of {q['as_of']} (delayed)")


if live and hasattr(st, "fragment"):
    st.fragment(run_every=60)(render_quote)()
else:
    render_quote()

try:
    hist = load_history(ticker)
except Exception as e:
    st.error(f"Could not download price history for {ticker}: {e}")
    st.stop()

tab_fc, tab_ta, tab_fa, tab_cmp, tab_about = st.tabs(
    ["🔮 Forecast", "📊 Technical analysis", "🏦 Fundamentals", "🧪 Model comparison", "ℹ️ About"])

# ==========================================================================
# Forecast tab
# ==========================================================================
with tab_fc:
    pred = None
    if model_key is None:
        st.info("Train and export models to enable forecasts.")
    else:
        try:
            with st.spinner("Fetching market data and running the model ..."):
                ext = load_context(stock)
                fc = load_forecaster(model_key, stock, precision)
                pred = fc.forecast(hist, ext)
        except Exception as e:
            st.error(f"Forecast failed: {e}")
    if pred is not None:
        last_close, last_date = pred.attrs["last_close"], pred.attrs["last_date"]
        st.subheader(f"{C.SHORT_NAMES[model_key]} ({precision.upper()}) forecast")
        st.caption(f"From the close of {last_date:%d %b %Y} (₹{last_close:,.2f}). Price = the model's "
                   "central estimate; range = 80% interval; probability = chance the price will be "
                   "higher than this close. Dates are business days (NSE holidays not excluded).")
        cols = st.columns(len(pred))
        for c, (_, r) in zip(cols, pred.iterrows()):
            c.markdown(f"**{r['horizon']}** · {r['date']:%d %b %Y}")
            c.metric("Predicted price", f"₹{r['predicted_price']:,.2f}", f"{r['change_pct']:+.2f}%")
            c.metric("Probability higher", f"{r['prob_up'] * 100:.0f}%", r["direction"],
                     delta_color="normal" if r["prob_up"] > 0.5 else "inverse")
            c.caption(f"80% range ₹{r['low']:,.0f} – ₹{r['high']:,.0f}")

        recent = hist.tail(250)
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=recent.index, open=recent["Open"], high=recent["High"],
                                     low=recent["Low"], close=recent["Close"], name="Price",
                                     increasing_line_color=UP, decreasing_line_color=DOWN))
        xs = [last_date] + list(pred["date"])
        fig.add_trace(go.Scatter(x=xs + xs[::-1],
                                 y=[last_close] + list(pred["high"]) + list(pred["low"][::-1]) + [last_close],
                                 fill="toself", fillcolor="rgba(59,130,246,0.18)", line=dict(width=0),
                                 name="80% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=xs, y=[last_close] + list(pred["predicted_price"]),
                                 mode="lines+markers+text", line=dict(color=BLUE, width=2.4),
                                 text=[""] + [f"{p * 100:.0f}% ↑" for p in pred["prob_up"]],
                                 textposition="top center", name="Forecast"))
        fig.update_traces(cliponaxis=False, selector=dict(type="scatter", mode="lines+markers+text"))
        fig.update_layout(height=560, xaxis_rangeslider_visible=False, hovermode="x unified",
                          margin=dict(l=10, r=30, t=60, b=20), legend=top_legend(),
                          yaxis=dict(automargin=True), xaxis=dict(automargin=True))
        st.plotly_chart(fig, use_container_width=True)

        show = pred[["horizon", "date", "predicted_price", "change_pct", "low", "high", "prob_up",
                     "direction"]].copy()
        show["date"] = show["date"].dt.strftime("%a %d %b %Y")
        show["prob_up"] = (show["prob_up"] * 100).round(1)
        show.columns = ["Horizon", "Date", "Predicted price (₹)", "Change (%)", "80% low (₹)",
                        "80% high (₹)", "P(higher) (%)", "Direction"]
        st.dataframe(show.round(2), hide_index=True, use_container_width=True)

        mj = model_metrics(model_key, stock)
        if mj:
            st.markdown("#### How reliable has this model been? (paper test period)")
            ph = pd.DataFrame(mj["selected"]["per_horizon"]).set_index("h")
            rel = pd.DataFrame({
                "Horizon": [C.HORIZON_LABELS.get(h, h) for h in ph.index],
                "Directional accuracy (%)": ph["dir_acc"].round(1),
                "Always-up would score (%)": ph["majority_acc"].round(1),
                "Balanced accuracy (%)": ph["bal_acc"].round(1),
                "Accuracy on 20% most confident (%)": ph["acc_top20"].round(1),
                "MAPE (%)": ph["price_mape"].round(2),
                "80% range coverage (%)": ph.get("range_coverage", pd.Series(dtype=float)).round(1)})
            st.dataframe(rel, hide_index=True, use_container_width=True)
            tp = mj["config"].get("test_period", ["?", "?"])
            st.caption(f"Test period {tp[0]} → {tp[1]}. Compare directional accuracy with the "
                       "always-up column: the difference is the model's real edge.")

        st.markdown("#### Live back-test: last 60 trading days, 1 day ahead")
        try:
            bt = fc.backtest(hist, ext, n=60)
            acc = bt["correct"].mean() * 100
            mape_bt = (np.abs(bt["predicted"] - bt["actual"]) / bt["actual"]).mean() * 100
            rmse_bt = np.sqrt(((bt["predicted"] - bt["actual"]) ** 2).mean())
            naive_rmse = np.sqrt(((bt["previous_close"] - bt["actual"]) ** 2).mean())
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Directional accuracy", f"{acc:.1f}%")
            c2.metric("MAPE", f"{mape_bt:.2f}%")
            c3.metric("RMSE", f"₹{rmse_bt:,.2f}")
            c4.metric("Naive RMSE", f"₹{naive_rmse:,.2f}")
            f2 = go.Figure()
            f2.add_trace(go.Scatter(x=bt["date"], y=bt["actual"], name="Actual", line=dict(color=TEXT)))
            f2.add_trace(go.Scatter(x=bt["date"], y=bt["predicted"], name="Predicted",
                                    line=dict(color=BLUE, dash="dot")))
            f2.update_layout(height=340, margin=dict(l=10, r=20, t=50, b=20), hovermode="x unified",
                             legend=top_legend(), yaxis=dict(automargin=True),
                             xaxis=dict(automargin=True))
            st.plotly_chart(f2, use_container_width=True)
            st.caption("Days after the study period end are fully out-of-sample for the model.")
            with st.expander("Back-test table"):
                st.dataframe(bt.round(3), hide_index=True, use_container_width=True)
        except Exception as e:
            st.warning(f"Back-test unavailable: {e}")

# ==========================================================================
# Technical analysis tab
# ==========================================================================
with tab_ta:
    ti = technical_indicators(hist)
    period = st.radio("Window", ["3M", "6M", "1Y", "2Y", "5Y"], index=2, horizontal=True)
    n = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "5Y": 1260}[period]
    h, t = hist.tail(n), ti.tail(n)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.46, 0.14, 0.18, 0.22],
                        subplot_titles=("Price, moving averages & Bollinger Bands", "Volume",
                                        "RSI (14)", "MACD (12, 26, 9)"))
    fig.add_trace(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"],
                                 close=h["Close"], name="Price", increasing_line_color=UP,
                                 decreasing_line_color=DOWN), 1, 1)
    for col, color in (("SMA20", AMBER), ("SMA50", BLUE), ("SMA200", VIOLET)):
        fig.add_trace(go.Scatter(x=t.index, y=t[col], name=col, line=dict(width=1.2, color=color)), 1, 1)
    fig.add_trace(go.Scatter(x=t.index, y=t["BB_upper"], name="BB upper",
                             line=dict(width=0.8, color=GREY, dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=t.index, y=t["BB_lower"], name="BB lower", fill="tonexty",
                             fillcolor="rgba(156,163,175,0.12)",
                             line=dict(width=0.8, color=GREY, dash="dot")), 1, 1)
    fig.add_trace(go.Bar(x=h.index, y=h["Volume"], name="Volume", showlegend=False,
                         marker_color=np.where(h["Close"] >= h["Open"], UP, DOWN)), 2, 1)
    fig.add_trace(go.Scatter(x=t.index, y=t["RSI14"], name="RSI", line=dict(color=BLUE)), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color=GREY, dash="dash", width=0.8), row=3, col=1)
    fig.add_trace(go.Scatter(x=t.index, y=t["MACD"], name="MACD", line=dict(color=BLUE)), 4, 1)
    fig.add_trace(go.Scatter(x=t.index, y=t["MACD_signal"], name="Signal",
                             line=dict(color=AMBER)), 4, 1)
    fig.add_trace(go.Bar(x=t.index, y=t["MACD_hist"], name="Histogram", showlegend=False,
                         marker_color=np.where(t["MACD_hist"] >= 0, UP, DOWN)), 4, 1)
    # subplot titles are annotations: left-align, keep them small and clear of the plots/legend
    fig.update_annotations(font=dict(size=12, color=GREY), xanchor="left", x=0, yshift=4)
    fig.update_layout(height=1050, xaxis_rangeslider_visible=False, hovermode="x unified",
                      margin=dict(l=10, r=20, t=110, b=30), legend=top_legend(y=1.075))
    fig.update_xaxes(rangeslider_visible=False, automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    st.plotly_chart(fig, use_container_width=True)

    last, prev = ti.iloc[-1], ti.iloc[-2]
    price = hist["Close"].iloc[-1]
    signals = []

    def add(name, value, verdict, score, note):
        signals.append({"Indicator": name, "Value": value, "Signal": verdict, "score": score,
                        "Interpretation": note})

    rsi = last["RSI14"]
    if rsi > 70:
        add("RSI (14)", f"{rsi:.1f}", "Bearish", -1, "Overbought (>70): pullback risk.")
    elif rsi < 30:
        add("RSI (14)", f"{rsi:.1f}", "Bullish", 1, "Oversold (<30): rebound potential.")
    else:
        add("RSI (14)", f"{rsi:.1f}", "Neutral", 0, "Between 30 and 70: no extreme.")
    cross_up = prev["MACD"] <= prev["MACD_signal"] and last["MACD"] > last["MACD_signal"]
    cross_dn = prev["MACD"] >= prev["MACD_signal"] and last["MACD"] < last["MACD_signal"]
    if last["MACD"] > last["MACD_signal"]:
        add("MACD", f"{last['MACD']:.2f} vs {last['MACD_signal']:.2f}", "Bullish", 1,
            "Fresh bullish crossover today." if cross_up else "MACD above its signal line.")
    else:
        add("MACD", f"{last['MACD']:.2f} vs {last['MACD_signal']:.2f}", "Bearish", -1,
            "Fresh bearish crossover today." if cross_dn else "MACD below its signal line.")
    for col in ("SMA50", "SMA200"):
        if np.isfinite(last[col]):
            above = price > last[col]
            add(f"Price vs {col}", f"₹{price:,.0f} vs ₹{last[col]:,.0f}",
                "Bullish" if above else "Bearish", 1 if above else -1,
                f"Price {'above' if above else 'below'} the {col[3:]}-day average.")
    if np.isfinite(last["SMA200"]):
        golden = last["SMA50"] > last["SMA200"]
        add("SMA50 vs SMA200", "Golden cross" if golden else "Death cross",
            "Bullish" if golden else "Bearish", 1 if golden else -1,
            "Long-term trend " + ("up." if golden else "down."))
    pctb = (price - last["BB_lower"]) / (last["BB_upper"] - last["BB_lower"])
    if pctb > 1:
        add("Bollinger %B", f"{pctb:.2f}", "Bearish", -1, "Closed above the upper band (stretched).")
    elif pctb < 0:
        add("Bollinger %B", f"{pctb:.2f}", "Bullish", 1, "Closed below the lower band (stretched).")
    else:
        add("Bollinger %B", f"{pctb:.2f}", "Neutral", 0, "Inside the bands.")
    c = hist["Close"]
    for lab, d in (("1-month return", 21), ("3-month return", 63), ("1-year return", 252)):
        if len(c) > d:
            r = (c.iloc[-1] / c.iloc[-1 - d] - 1) * 100
            add(lab, f"{r:+.1f}%", "Bullish" if r > 0 else "Bearish", 1 if r > 0 else -1,
                "Momentum " + ("positive." if r > 0 else "negative."))
    add("ATR (14)", f"₹{last['ATR14']:,.2f} ({last['ATR14'] / price * 100:.2f}%)", "Info", 0,
        "Average daily range; higher means more volatile.")
    sig = pd.DataFrame(signals)
    score = sig["score"].sum()
    overall = "Bullish" if score >= 3 else "Bearish" if score <= -3 else "Neutral"
    st.markdown(f"#### Overall technical view: **{overall}** (score {score:+d})")
    st.dataframe(sig.drop(columns="score"), hide_index=True, use_container_width=True)
    st.caption("Rule-based indicator summary for education only; signals often conflict.")

# ==========================================================================
# Fundamentals tab
# ==========================================================================
with tab_fa:
    try:
        fa = load_fundamentals(ticker)
        st.subheader(fa["name"])
        if fa.get("sector"):
            st.caption(f"{fa['sector']} · {fa.get('industry') or ''}")
        tbl = fa["table"]
        cols = st.columns(4)
        for i, (_, r) in enumerate(tbl.head(8).iterrows()):
            cols[i % 4].metric(r["Metric"], r["Value"])
        with st.expander("All valuation & profitability metrics", expanded=True):
            st.dataframe(tbl, hide_index=True, use_container_width=True)
        for key, title in (("annual", "Annual"), ("quarterly", "Quarterly")):
            fin = fa.get(key)
            if fin is not None and not fin.empty:
                fig = go.Figure()
                for col, color in (("Total Revenue", BLUE), ("Operating Income", AMBER),
                                   ("Net Income", UP)):
                    if col in fin:
                        fig.add_trace(go.Bar(x=fin.index.strftime("%b %Y"), y=fin[col], name=col,
                                             marker_color=color))
                fig.update_layout(title=dict(text=f"{title} results (₹ crore)", x=0, y=0.97,
                                             font=dict(size=15)),
                                  barmode="group", height=380,
                                  margin=dict(l=10, r=20, t=90, b=20),
                                  legend=top_legend(y=1.0), yaxis=dict(automargin=True),
                                  xaxis=dict(automargin=True))
                st.plotly_chart(fig, use_container_width=True)
        if fa.get("summary"):
            with st.expander("Business summary"):
                st.write(fa["summary"])
        st.caption("Source: Yahoo Finance. Some fields can be missing or stale for NSE stocks.")
    except Exception as e:
        st.warning(f"Fundamental data unavailable right now: {e}")

# ==========================================================================
# Model comparison tab
# ==========================================================================
with tab_cmp:
    h_sel = st.radio("Horizon", C.HORIZONS, format_func=C.HORIZON_LABELS.get, horizontal=True)
    p = C.TABLES_DIR / f"main_results_{stock}_h{h_sel}.csv"
    if p.exists():
        st.markdown(f"#### Test results for {stock}, {C.HORIZON_LABELS[h_sel]} ahead "
                    "(mean ± std over seeds; ** marks the best deep model)")
        st.dataframe(pd.read_csv(p).set_index("Model"), use_container_width=True)
    else:
        rows = []
        for key, name in {**C.BASELINE_NAMES, **C.SHORT_NAMES}.items():
            m = model_metrics(key, stock)
            if m and f"price_rmse@{h_sel}" in m["aggregate"]:
                a = m["aggregate"]
                rows.append({"Model": name, "RMSE (₹)": a[f"price_rmse@{h_sel}"]["mean"],
                             "MAPE (%)": a[f"price_mape@{h_sel}"]["mean"],
                             "R²": a[f"price_r2@{h_sel}"]["mean"],
                             "Dir. acc (%)": a[f"dir_acc@{h_sel}"]["mean"],
                             "Bal. acc (%)": a[f"bal_acc@{h_sel}"]["mean"]})
        if rows:
            st.dataframe(pd.DataFrame(rows).set_index("Model").round(4), use_container_width=True)
        else:
            st.info("No results yet. Run the notebooks to populate this tab.")
    for name, f in (("FP32 vs INT8 (ONNX Runtime), averaged over stocks", "quantization_summary.csv"),):
        q = C.TABLES_DIR / f
        if q.exists():
            st.markdown(f"#### {name}")
            st.dataframe(pd.read_csv(q), hide_index=True, use_container_width=True)
    for img in (f"grid_actual_vs_pred_{stock}.png", "horizon_summary.png", "quant_tradeoff.png"):
        ip = C.PLOTS_DIR / img
        if ip.exists():
            st.image(str(ip), use_container_width=True)
    if model_key:
        with st.expander(f"Configuration of the selected model ({C.SHORT_NAMES[model_key]})"):
            st.json(load_forecaster(model_key, stock, precision).cfg)

# ==========================================================================
# About tab
# ==========================================================================
with tab_about:
    st.markdown(f"""
**What this dashboard does.** It loads models trained offline (notebooks 03–13), downloads recent
prices for the stock, the NIFTY 50, India VIX, the sector index, sector peers, US and Asian
indices, USD/INR and Brent crude, computes the same {len(json.loads((C.MODELS_DIR / model_key / stock / 'scaler.json').read_text())['feature_columns']) if model_key else 66} causal features used in training, and
predicts each horizon (1 day, 1 week, 1 month, 3 months): a central price, an 80% range and the
probability that the price will be higher than the last close.

**Models.** {", ".join(C.SHORT_NAMES.values())}. {C.SHORT_NAMES[C.PROPOSED_MODEL]} is the proposed
model. Each is served as ONNX FP32 and as a post-training dynamic INT8 model.

**Limitations.** Daily stock moves are mostly unpredictable; directional accuracy around 52–58%
is typical and the ranges are wide on purpose. For 1–3 months, part of any accuracy comes from the
market's general upward drift, so compare with the "always up" figure. Quotes are delayed;
foreign markets are used with a one-day lag; NSE holidays are not excluded from forecast dates.

**Disclaimer.** Built for academic research. Nothing here is investment advice.
""")
