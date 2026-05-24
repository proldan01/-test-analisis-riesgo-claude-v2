"""
Financial Asset Analysis Dashboard
Multi-ticker risk/return analysis with ML forecasting, Heikin Ashi charts,
fundamental analysis, buy/sell/hold signals, and portfolio analytics.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.stats import norm
import warnings
import io
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Financial Analysis Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# THEME — Wall Street Dark
# ─────────────────────────────────────────────────────────────
WS_BG        = "#f0f2f6"
WS_CARD      = "#ffffff"
WS_BORDER    = "#d1d5db"
WS_GREEN     = "#059669"
WS_RED       = "#dc2626"
WS_GOLD      = "#b45309"
WS_BLUE      = "#1d4ed8"
WS_PURPLE    = "#7c3aed"
WS_TEXT      = "#111827"
WS_MUTED     = "#4b5563"
WS_ACCENT    = "#0369a1"

TRADING_DAYS = 252

st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono&display=swap');
  html, body, .stApp {{
    background-color: {WS_BG} !important;
    color: {WS_TEXT} !important;
    font-family: 'Inter', sans-serif;
  }}
  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background-color: #1e293b !important;
    border-right: 1px solid #334155;
  }}
  section[data-testid="stSidebar"] * {{
    color: #e2e8f0 !important;
  }}
  section[data-testid="stSidebar"] input,
  section[data-testid="stSidebar"] textarea,
  section[data-testid="stSidebar"] select {{
    background-color: #0f172a !important;
    color: #f1f5f9 !important;
    border: 1px solid #475569 !important;
    border-radius: 6px !important;
  }}
  section[data-testid="stSidebar"] label {{
    color: #cbd5e1 !important;
    font-size: 12px !important;
  }}
  section[data-testid="stSidebar"] .stButton > button {{
    background: linear-gradient(135deg, #0369a1, #1d4ed8);
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
  }}
  /* Main tabs */
  .stTabs [data-baseweb="tab-list"] {{
    background-color: #e2e8f0;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid {WS_BORDER};
  }}
  .stTabs [data-baseweb="tab"] {{
    background-color: transparent;
    color: {WS_MUTED} !important;
    border-radius: 7px;
    font-weight: 500;
    font-size: 13px;
  }}
  .stTabs [aria-selected="true"] {{
    background-color: #ffffff !important;
    color: {WS_TEXT} !important;
    font-weight: 700 !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.12);
  }}
  /* Tab content area */
  .stTabs [data-baseweb="tab-panel"] {{
    background-color: {WS_BG};
    color: {WS_TEXT} !important;
    padding-top: 12px;
  }}
  /* All text in main area */
  .main p, .main span, .main div, .main label,
  .main h1, .main h2, .main h3, .main h4, .main h5 {{
    color: {WS_TEXT};
  }}
  /* Metric cards */
  .metric-card {{
    background: {WS_CARD};
    border: 1px solid {WS_BORDER};
    border-radius: 10px;
    padding: 16px;
    margin: 4px 0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
  }}
  .metric-label {{
    color: {WS_MUTED};
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }}
  .metric-value {{
    color: {WS_TEXT};
    font-size: 22px;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
  }}
  .metric-green {{ color: {WS_GREEN}; }}
  .metric-red   {{ color: {WS_RED}; }}
  .metric-gold  {{ color: {WS_GOLD}; }}
  .signal-buy {{
    background: #d1fae5;
    border: 1px solid {WS_GREEN};
    border-radius: 6px;
    padding: 6px 14px;
    color: {WS_GREEN};
    font-weight: 700;
    font-size: 13px;
    display: inline-block;
  }}
  .signal-sell {{
    background: #fee2e2;
    border: 1px solid {WS_RED};
    border-radius: 6px;
    padding: 6px 14px;
    color: {WS_RED};
    font-weight: 700;
    font-size: 13px;
    display: inline-block;
  }}
  .signal-hold {{
    background: #fef3c7;
    border: 1px solid {WS_GOLD};
    border-radius: 6px;
    padding: 6px 14px;
    color: {WS_GOLD};
    font-weight: 700;
    font-size: 13px;
    display: inline-block;
  }}
  .insight-box {{
    background: {WS_CARD};
    border-left: 3px solid {WS_ACCENT};
    border-radius: 6px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 13px;
    color: {WS_TEXT};
  }}
  /* Form inputs in main area */
  .stSelectbox > div > div,
  .stTextInput > div > div,
  .stNumberInput > div > div {{
    background-color: {WS_CARD} !important;
    border: 1px solid {WS_BORDER} !important;
    color: {WS_TEXT} !important;
  }}
  .stButton > button {{
    background: linear-gradient(135deg, {WS_ACCENT}, {WS_BLUE});
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 8px 20px;
  }}
  div[data-testid="stMetricValue"] {{ color: {WS_TEXT}; }}
  div[data-testid="stMetricLabel"] {{ color: {WS_MUTED}; }}
  hr {{ border-color: {WS_BORDER}; }}
  /* Expander */
  .streamlit-expanderHeader {{ color: {WS_TEXT} !important; font-weight: 600; }}
  /* DataFrame */
  .dataframe td, .dataframe th {{ color: {WS_TEXT} !important; }}
  /* Info/warning boxes */
  .stAlert {{ color: {WS_TEXT}; }}
  /* Ticker input fields */
  .ticker-field-row {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 6px;
  }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

BENCHMARK_MAP = {
    "S&P 500 (^GSPC)":        "^GSPC",
    "NASDAQ 100 (^NDX)":      "^NDX",
    "Dow Jones (^DJI)":       "^DJI",
    "Russell 2000 (^RUT)":    "^RUT",
    "FTSE 100 (^FTSE)":       "^FTSE",
    "DAX (^GDAXI)":           "^GDAXI",
    "Nikkei 225 (^N225)":     "^N225",
    "Hang Seng (^HSI)":       "^HSI",
    "IPC Mexico (^MXX)":      "^MXX",
    "Bovespa (^BVSP)":        "^BVSP",
    "Euro Stoxx 50 (^STOXX50E)": "^STOXX50E",
    "VIX (^VIX)":             "^VIX",
    "Bitcoin USD (BTC-USD)":  "BTC-USD",
    "Gold (GC=F)":            "GC=F",
}

PERIOD_MAP = {
    "1 Month":  "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year":   "1y",
    "2 Years":  "2y",
    "3 Years":  "3y",
    "5 Years":  "5y",
    "10 Years": "10y",
    "Max":      "max",
}

INTERVAL_MAP = {
    "Daily":   "1d",
    "Weekly":  "1wk",
    "Monthly": "1mo",
}

PRICE_TYPES = ["Close", "Adj Close", "Open", "High", "Low"]

@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False)
        if df.empty:
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=300, show_spinner=False)
def fetch_info(ticker: str) -> dict:
    try:
        return yf.Ticker(ticker).info or {}
    except Exception:
        return {}

@st.cache_data(ttl=300, show_spinner=False)
def fetch_financials(ticker: str):
    t = yf.Ticker(ticker)
    try:
        inc = t.income_stmt
    except Exception:
        inc = pd.DataFrame()
    try:
        bal = t.balance_sheet
    except Exception:
        bal = pd.DataFrame()
    try:
        cf  = t.cashflow
    except Exception:
        cf = pd.DataFrame()
    return inc, bal, cf

def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    ha = pd.DataFrame(index=df.index)
    ha["HA_Close"] = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4
    ha["HA_Open"] = df["Open"].copy()
    for i in range(1, len(ha)):
        ha.iloc[i, ha.columns.get_loc("HA_Open")] = (
            ha.iloc[i-1]["HA_Open"] + ha.iloc[i-1]["HA_Close"]
        ) / 2
    ha["HA_High"] = df[["High"]].join(ha[["HA_Open", "HA_Close"]]).max(axis=1)
    ha["HA_Low"]  = df[["Low"]].join(ha[["HA_Open", "HA_Close"]]).min(axis=1)
    ha["Volume"]  = df["Volume"]
    return ha

def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def compute_bollinger(series: pd.Series, window: int = 20, std_dev: float = 2.0):
    mid  = series.rolling(window).mean()
    std  = series.rolling(window).std()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    return upper, mid, lower

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def compute_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = compute_ema(series, fast)
    ema_slow   = compute_ema(series, slow)
    macd_line  = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram

def risk_metrics(returns: pd.Series, benchmark_returns: pd.Series, rf: float, capital: float, conf: float):
    td = TRADING_DAYS
    ann_ret  = (1 + returns.mean()) ** td - 1
    ann_vol  = returns.std() * np.sqrt(td)
    sharpe   = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan
    beta_val = (
        np.cov(returns.dropna(), benchmark_returns.reindex(returns.index).dropna())[0][1]
        / benchmark_returns.reindex(returns.index).dropna().var()
        if not benchmark_returns.empty else np.nan
    )
    corr_val = (
        returns.corr(benchmark_returns.reindex(returns.index))
        if not benchmark_returns.empty else np.nan
    )
    treynor  = (ann_ret - rf) / beta_val if (beta_val and beta_val != 0) else np.nan
    capm     = rf + beta_val * (
        (1 + benchmark_returns.mean()) ** td - 1 - rf
    ) if not np.isnan(beta_val) else np.nan
    alpha_level = 1 - conf
    z_val    = norm.ppf(alpha_level)
    daily_vol = returns.std()
    var_abs  = capital * daily_vol * abs(z_val)
    var_pct  = var_abs / capital
    return {
        "Daily Return":         returns.mean(),
        "Daily Volatility":     daily_vol,
        "Annualized Return":    ann_ret,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio":         sharpe,
        "Correlation (Pearson)": corr_val,
        "Beta":                 beta_val,
        "Treynor Ratio":        treynor,
        "CAPM":                 capm,
        "Risk-Free Rate":       rf,
        "Capital":              capital,
        "Confidence Interval":  conf,
        "Significance Level":   alpha_level,
        "z-value":              z_val,
        "Holding Period":       1,
        "VaR (absolute)":       var_abs,
        "VaR (%)":              var_pct,
    }

def ml_forecast(price_series: pd.Series, horizon_days: int = 63):
    """Ensemble forecast: Linear + Ridge + simple trend extrapolation."""
    from sklearn.linear_model import Ridge, LinearRegression
    from sklearn.preprocessing import PolynomialFeatures
    import numpy as np

    prices = price_series.dropna().values
    n = len(prices)
    X = np.arange(n).reshape(-1, 1)
    y = prices

    # Linear
    lr = LinearRegression().fit(X, y)
    # Ridge polynomial degree 3
    poly = PolynomialFeatures(3)
    Xp   = poly.fit_transform(X)
    rr   = Ridge(alpha=1.0).fit(Xp, y)

    future_X  = np.arange(n, n + horizon_days).reshape(-1, 1)
    fc_linear = lr.predict(future_X)
    fc_ridge  = rr.predict(poly.transform(future_X))

    # Simple momentum: last 20-day slope
    slope = (prices[-1] - prices[-20]) / 20 if n >= 20 else 0
    fc_momentum = prices[-1] + slope * np.arange(1, horizon_days + 1)

    ensemble = (fc_linear * 0.3 + fc_ridge * 0.4 + fc_momentum * 0.3)

    # Confidence band based on recent volatility
    vol = np.std(np.diff(prices[-60:])) if n >= 60 else np.std(np.diff(prices))
    std_band = vol * np.sqrt(np.arange(1, horizon_days + 1))

    return ensemble, ensemble - 1.96 * std_band, ensemble + 1.96 * std_band

def generate_signals(df: pd.DataFrame, ema_short=7, ema_long=30):
    """Generate buy/sell signals based on EMA crossover + RSI."""
    price = df["Close"]
    ema_s = compute_ema(price, ema_short)
    ema_l = compute_ema(price, ema_long)
    rsi   = compute_rsi(price)

    signals = pd.Series("HOLD", index=df.index)
    cross_up   = (ema_s > ema_l) & (ema_s.shift(1) <= ema_l.shift(1))
    cross_down = (ema_s < ema_l) & (ema_s.shift(1) >= ema_l.shift(1))
    signals[cross_up & (rsi < 70)]  = "BUY"
    signals[cross_down & (rsi > 30)] = "SELL"
    return signals

def signal_recommendation(metrics: dict, info: dict) -> dict:
    """Rule-based buy/sell/hold recommendation with reasoning."""
    score = 0
    reasons_bull = []
    reasons_bear = []

    sharpe = metrics.get("Sharpe Ratio", 0) or 0
    beta   = metrics.get("Beta", 1) or 1
    ann_r  = metrics.get("Annualized Return", 0) or 0
    ann_v  = metrics.get("Annualized Volatility", 1) or 1
    capm   = metrics.get("CAPM", 0) or 0
    rf     = metrics.get("Risk-Free Rate", 0.04) or 0.04

    # Sharpe
    if sharpe > 1.5:
        score += 2; reasons_bull.append(f"Strong risk-adjusted return (Sharpe {sharpe:.2f})")
    elif sharpe > 0.8:
        score += 1; reasons_bull.append(f"Decent Sharpe ratio ({sharpe:.2f})")
    elif sharpe < 0:
        score -= 2; reasons_bear.append(f"Negative Sharpe ({sharpe:.2f}) — returns below risk-free rate")
    else:
        reasons_bear.append(f"Weak Sharpe ({sharpe:.2f})")

    # Alpha vs CAPM
    alpha = ann_r - capm
    if alpha > 0.05:
        score += 2; reasons_bull.append(f"Positive alpha of {alpha:.1%} above CAPM expectation")
    elif alpha < -0.05:
        score -= 2; reasons_bear.append(f"Negative alpha of {alpha:.1%} — underperforming risk model")

    # Beta
    if 0.8 < beta < 1.3:
        reasons_bull.append(f"Market-aligned Beta ({beta:.2f})")
    elif beta > 1.8:
        score -= 1; reasons_bear.append(f"High Beta ({beta:.2f}) — amplifies market swings")
    elif beta < 0:
        reasons_bear.append(f"Negative Beta ({beta:.2f}) — moves inverse to market")

    # Volatility vs return
    if ann_r > rf and ann_v < 0.30:
        score += 1; reasons_bull.append(f"Return ({ann_r:.1%}) above risk-free with moderate vol ({ann_v:.1%})")
    elif ann_v > 0.50:
        score -= 1; reasons_bear.append(f"Very high annualized volatility ({ann_v:.1%})")

    # Fundamental signals from yfinance info
    pe = info.get("trailingPE", None)
    fw_pe = info.get("forwardPE", None)
    pb = info.get("priceToBook", None)
    roe = info.get("returnOnEquity", None)
    debt_eq = info.get("debtToEquity", None)
    rev_growth = info.get("revenueGrowth", None)
    profit_margin = info.get("profitMargins", None)

    if pe and pe < 15:
        score += 1; reasons_bull.append(f"Low P/E ({pe:.1f}x) suggests potential undervaluation")
    elif pe and pe > 40:
        score -= 1; reasons_bear.append(f"Elevated P/E ({pe:.1f}x) — premium valuation risk")

    if fw_pe and pe and fw_pe < pe:
        reasons_bull.append(f"Forward P/E ({fw_pe:.1f}x) < trailing P/E ({pe:.1f}x) — earnings growth expected")

    if pb and pb < 1.5:
        score += 1; reasons_bull.append(f"Price-to-Book ({pb:.2f}x) below sector average")

    if roe and roe > 0.15:
        score += 1; reasons_bull.append(f"Return on Equity ({roe:.1%}) indicates capital efficiency")
    elif roe and roe < 0:
        score -= 1; reasons_bear.append(f"Negative ROE ({roe:.1%})")

    if rev_growth and rev_growth > 0.10:
        score += 1; reasons_bull.append(f"Revenue growth of {rev_growth:.1%} YoY")
    elif rev_growth and rev_growth < 0:
        reasons_bear.append(f"Revenue contraction ({rev_growth:.1%} YoY)")

    if profit_margin and profit_margin > 0.20:
        score += 1; reasons_bull.append(f"Healthy profit margin ({profit_margin:.1%})")
    elif profit_margin and profit_margin < 0.05:
        reasons_bear.append(f"Thin profit margin ({profit_margin:.1%})")

    if debt_eq and debt_eq > 200:
        score -= 1; reasons_bear.append(f"High Debt/Equity ratio ({debt_eq:.0f}%)")

    # Final recommendation
    if score >= 3:
        rec = "BUY"; css = "signal-buy"
    elif score <= -2:
        rec = "SELL"; css = "signal-sell"
    else:
        rec = "HOLD"; css = "signal-hold"

    # Valuation
    if score >= 3 and pe and pe < 20:
        valuation = "Potentially Undervalued"
    elif score <= -2 and pe and pe > 35:
        valuation = "Potentially Overvalued"
    else:
        valuation = "Fairly Valued / Neutral"

    return {
        "recommendation": rec,
        "css_class": css,
        "score": score,
        "bull_reasons": reasons_bull,
        "bear_reasons": reasons_bear,
        "valuation": valuation,
    }

def fmt_pct(v): return f"{v:.2%}" if v is not None and not np.isnan(v) else "N/A"
def fmt_num(v, d=4): return f"{v:.{d}f}" if v is not None and not np.isnan(v) else "N/A"
def fmt_usd(v): return f"${v:,.2f}" if v is not None and not np.isnan(v) else "N/A"

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h2 style='color:#f5c518; margin-bottom:0'>⚙️ Parameters</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8; font-size:11px'>Configure analysis settings</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("<p style='color:#93c5fd; font-weight:600; font-size:13px'>📌 ASSET SELECTION</p>", unsafe_allow_html=True)
    st.caption("Type any Yahoo Finance ticker (AAPL, BTC-USD, GC=F, ^MXX …) or pick from suggestions.")

    # Popular tickers for quick reference / autocomplete hint
    POPULAR = [
        "", "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","BRK-B","JPM","V",
        "JNJ","WMT","XOM","UNH","PG","MA","HD","BAC","ABBV","CVX",
        "LLY","PFE","COST","MRK","AVGO","KO","PEP","TMO","DHR",
        "BTC-USD","ETH-USD","BNB-USD","SOL-USD",
        "GC=F","SI=F","CL=F","NG=F","ZC=F",
        "^GSPC","^NDX","^DJI","^MXX","^BVSP","^FTSE","^N225",
        "SPY","QQQ","IWM","GLD","TLT","VTI","EEM","IAU",
        "HSBCSGE.MX","AMXL.MX","WALMEX.MX","FEMSA.MX","GFINBURO.MX",
    ]

    # Dynamic list of ticker slots in session state
    if "ticker_count" not in st.session_state:
        st.session_state["ticker_count"] = 4
    if "ticker_values" not in st.session_state:
        st.session_state["ticker_values"] = ["AAPL", "MSFT", "GOOGL", "AMZN"]

    collected = []
    for i in range(st.session_state["ticker_count"]):
        default_val = (st.session_state["ticker_values"][i]
                       if i < len(st.session_state["ticker_values"]) else "")
        col_inp, col_sel = st.columns([3, 2])
        with col_inp:
            typed = st.text_input(
                f"Asset {i+1}",
                value=default_val,
                key=f"ticker_text_{i}",
                placeholder="e.g. AAPL",
                label_visibility="visible",
            ).strip().upper()
        with col_sel:
            picked = st.selectbox(
                "or pick",
                POPULAR,
                key=f"ticker_sel_{i}",
                label_visibility="visible",
            )
        # Text input takes priority; selectbox used only if text is empty
        val = typed if typed else (picked.strip().upper() if picked else "")
        if val:
            collected.append(val)

    col_add, col_rem = st.columns(2)
    with col_add:
        if st.button("➕ Add asset", key="add_ticker", use_container_width=True):
            st.session_state["ticker_count"] += 1
            st.session_state["ticker_values"].append("")
            st.rerun()
    with col_rem:
        if st.button("➖ Remove last", key="rem_ticker", use_container_width=True):
            if st.session_state["ticker_count"] > 1:
                st.session_state["ticker_count"] -= 1
                if st.session_state["ticker_values"]:
                    st.session_state["ticker_values"].pop()
                st.rerun()

    tickers = list(dict.fromkeys([t for t in collected if t]))  # deduplicate

    st.markdown("---")
    st.markdown(f"<p style='color:#93c5fd; font-weight:600; font-size:13px'>📅 PERIOD & FREQUENCY</p>", unsafe_allow_html=True)
    period_label = st.selectbox("Analysis Period", list(PERIOD_MAP.keys()), index=5)
    period       = PERIOD_MAP[period_label]
    freq_label   = st.selectbox("Data Frequency", list(INTERVAL_MAP.keys()), index=0)
    frequency    = INTERVAL_MAP[freq_label]
    price_type   = st.selectbox("Price Type", PRICE_TYPES, index=0)

    st.markdown("---")
    st.markdown(f"<p style='color:#93c5fd; font-weight:600; font-size:13px'>📊 BENCHMARK</p>", unsafe_allow_html=True)
    bench_label = st.selectbox("Reference Index", list(BENCHMARK_MAP.keys()), index=0)
    bench_ticker = BENCHMARK_MAP[bench_label]

    st.markdown("---")
    st.markdown(f"<p style='color:#93c5fd; font-weight:600; font-size:13px'>⚠️ RISK PARAMETERS</p>", unsafe_allow_html=True)
    rf_rate  = st.number_input("Risk-Free Rate (annual)", min_value=0.0, max_value=0.30, value=0.0457, step=0.001, format="%.4f")
    capital  = st.number_input("Capital ($)", min_value=100.0, value=10000.0, step=1000.0)
    conf     = st.slider("Confidence Interval", 0.90, 0.99, 0.95, step=0.01)

    st.markdown("---")
    st.markdown(f"<p style='color:#93c5fd; font-weight:600; font-size:13px'>📉 CHART STUDIES</p>", unsafe_allow_html=True)
    show_ema7   = st.checkbox("EMA 7",   value=True)
    show_ema30  = st.checkbox("EMA 30",  value=True)
    show_ema50  = st.checkbox("EMA 50",  value=True)
    show_ema200 = st.checkbox("EMA 200", value=True)
    show_bb     = st.checkbox("Bollinger Bands (20,2)", value=True)
    show_signals= st.checkbox("Buy / Sell Signals", value=True)

    ema_cust = st.text_input("Custom EMA periods (comma-sep)", value="", help="e.g. 100,150")

    st.markdown("---")
    run_btn = st.button("▶  Run Analysis", use_container_width=True)

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding:20px 0 10px 0'>
  <h1 style='color:{WS_TEXT}; font-size:28px; font-weight:700; margin:0'>
    📈 Financial Asset Analysis Dashboard
  </h1>
  <p style='color:{WS_MUTED}; font-size:13px; margin:4px 0 0 0'>
    Risk · Return · Forecast · Fundamentals · Portfolio Analytics
  </p>
</div>
""", unsafe_allow_html=True)

if not run_btn and "dashboard_data" not in st.session_state:
    st.info("👈  Configure parameters in the left panel and click **Run Analysis** to start.")
    st.stop()

if run_btn or "dashboard_data" in st.session_state:

    if run_btn:
        # ── FETCH DATA ──────────────────────────────────────────
        with st.spinner("Fetching market data …"):
            all_data    = {}
            all_info    = {}
            all_metrics = {}
            errors      = []

            bench_df  = fetch_data(bench_ticker, period, frequency)
            bench_ret = bench_df["Close"].pct_change().dropna() if not bench_df.empty else pd.Series()

            vix_df    = fetch_data("^VIX", period, frequency)

            for tk in tickers:
                df = fetch_data(tk, period, frequency)
                if df.empty:
                    errors.append(tk)
                    continue
                all_data[tk]  = df
                all_info[tk]  = fetch_info(tk)
                rets = df["Close"].pct_change().dropna()
                all_metrics[tk] = risk_metrics(rets, bench_ret, rf_rate, capital, conf)

            st.session_state["dashboard_data"]    = all_data
            st.session_state["dashboard_info"]    = all_info
            st.session_state["dashboard_metrics"] = all_metrics
            st.session_state["bench_df"]          = bench_df
            st.session_state["bench_ret"]         = bench_ret
            st.session_state["vix_df"]            = vix_df
            st.session_state["errors"]            = errors

    # Load from session
    all_data    = st.session_state["dashboard_data"]
    all_info    = st.session_state["dashboard_info"]
    all_metrics = st.session_state["dashboard_metrics"]
    bench_df    = st.session_state["bench_df"]
    bench_ret   = st.session_state["bench_ret"]
    vix_df      = st.session_state["vix_df"]
    errors      = st.session_state["errors"]

    if errors:
        st.warning(f"⚠️ Could not fetch data for: {', '.join(errors)}")

    if not all_data:
        st.error("No data loaded. Check your ticker symbols.")
        st.stop()

    valid_tickers = list(all_data.keys())

    # ─────────────────────────────────────────────────────────
    # TABS
    # ─────────────────────────────────────────────────────────
    tab_labels = [
        "📋 Overview",
        "📈 Price Charts",
        "🔮 Forecast",
        "📊 Benchmark",
        "🔗 Correlation",
        "📐 Covariance",
        "🏦 Fundamentals",
        "💼 Portfolio",
        "📥 Export",
    ]
    tabs = st.tabs(tab_labels)

    # ═══════════════════════════════════════════════════════
    # TAB 0 — OVERVIEW
    # ═══════════════════════════════════════════════════════
    with tabs[0]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Market Snapshot</h3>", unsafe_allow_html=True)

        # VIX card
        if not vix_df.empty:
            vix_val = vix_df["Close"].iloc[-1]
            vix_chg = (vix_df["Close"].iloc[-1] / vix_df["Close"].iloc[-2] - 1) if len(vix_df) > 1 else 0
            vix_color = WS_RED if vix_val > 25 else (WS_GOLD if vix_val > 18 else WS_GREEN)
            st.markdown(f"""
            <div class='metric-card' style='border-left:3px solid {vix_color}'>
              <div class='metric-label'>VIX — Fear & Greed Index</div>
              <div class='metric-value' style='color:{vix_color}'>{vix_val:.2f}
                <span style='font-size:14px; color:{WS_RED if vix_chg>0 else WS_GREEN}'>
                  {"▲" if vix_chg>0 else "▼"} {abs(vix_chg):.2%}
                </span>
              </div>
              <div style='color:{WS_MUTED}; font-size:11px; margin-top:4px'>
                {'⚠️ High volatility regime (VIX > 25)' if vix_val > 25 else
                 '⚡ Elevated caution (VIX 18-25)' if vix_val > 18 else
                 '✅ Low volatility environment (VIX < 18)'}
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Selected Assets Summary</h4>", unsafe_allow_html=True)

        summary_rows = []
        for tk in valid_tickers:
            df   = all_data[tk]
            info = all_info[tk]
            m    = all_metrics[tk]
            last  = df["Close"].iloc[-1]
            first = df["Close"].iloc[0]
            chg   = last / first - 1
            sig   = signal_recommendation(m, info)

            summary_rows.append({
                "Ticker":          tk,
                "Name":            info.get("shortName", tk),
                "Last Price":      last,
                "Period Return":   chg,
                "Ann. Return":     m["Annualized Return"],
                "Ann. Volatility": m["Annualized Volatility"],
                "Sharpe":          m["Sharpe Ratio"],
                "Beta":            m["Beta"],
                "VaR (%)":         m["VaR (%)"],
                "Signal":          sig["recommendation"],
                "Valuation":       sig["valuation"],
            })

        sum_df = pd.DataFrame(summary_rows)

        def color_signal(val):
            if val == "BUY":  return f"color:{WS_GREEN}; font-weight:700"
            if val == "SELL": return f"color:{WS_RED}; font-weight:700"
            return f"color:{WS_GOLD}; font-weight:700"

        st.dataframe(
            sum_df.style
            .format({
                "Last Price":      "${:.2f}",
                "Period Return":   "{:.2%}",
                "Ann. Return":     "{:.2%}",
                "Ann. Volatility": "{:.2%}",
                "Sharpe":          "{:.3f}",
                "Beta":            "{:.3f}",
                "VaR (%)":         "{:.2%}",
            })
            .map(color_signal, subset=["Signal"])
            .set_properties(**{"background-color": WS_CARD, "color": WS_TEXT}),
            use_container_width=True, height=350
        )

        # ── Per-ticker insight cards ─────────────────────────
        st.markdown("---")
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Buy · Sell · Hold Analysis by Asset</h4>", unsafe_allow_html=True)

        for tk in valid_tickers:
            m    = all_metrics[tk]
            info = all_info[tk]
            sig  = signal_recommendation(m, info)
            name = info.get("shortName", tk)

            col1, col2 = st.columns([1, 3])
            with col1:
                st.markdown(f"""
                <div class='metric-card' style='text-align:center'>
                  <div style='font-size:20px; font-weight:700; color:{WS_GOLD}'>{tk}</div>
                  <div style='color:{WS_MUTED}; font-size:11px'>{name}</div>
                  <br>
                  <span class='{sig["css_class"]}'>{sig["recommendation"]}</span>
                  <br><br>
                  <div style='font-size:11px; color:{WS_MUTED}'>{sig["valuation"]}</div>
                  <div style='font-size:11px; color:{WS_MUTED}; margin-top:4px'>Score: {sig["score"]:+d}</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                # Horizon recommendations
                sc = sig["score"]
                h1 = "BUY" if sc >= 3 else ("SELL" if sc <= -2 else "HOLD")
                h3 = "BUY" if sc >= 2 else ("SELL" if sc <= -3 else "HOLD")
                h6 = "BUY" if sc >= 1 else ("SELL" if sc <= -4 else "HOLD")
                def badge(r):
                    c = WS_GREEN if r=="BUY" else (WS_RED if r=="SELL" else WS_GOLD)
                    return f"<span style='background:rgba(0,0,0,0.3);border:1px solid {c};color:{c};padding:2px 10px;border-radius:4px;font-size:12px;font-weight:700'>{r}</span>"

                st.markdown(f"""
                <div class='metric-card'>
                  <div style='color:{WS_MUTED};font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.08em'>Horizon Outlook</div>
                  <div style='margin:8px 0'>
                    <span style='color:{WS_MUTED};font-size:12px;width:60px;display:inline-block'>1 Month</span> {badge(h1)}
                    &nbsp;&nbsp;
                    <span style='color:{WS_MUTED};font-size:12px;width:60px;display:inline-block'>3 Months</span> {badge(h3)}
                    &nbsp;&nbsp;
                    <span style='color:{WS_MUTED};font-size:12px;width:60px;display:inline-block'>6 Months</span> {badge(h6)}
                  </div>
                  <hr style='border-color:{WS_BORDER};margin:8px 0'>
                  <div style='display:grid;grid-template-columns:1fr 1fr;gap:8px'>
                    <div>
                      <div style='color:{WS_GREEN};font-size:12px;font-weight:600;margin-bottom:4px'>✅ Bull Case</div>
                      {''.join(f"<div style='color:{WS_TEXT};font-size:12px;margin:2px 0'>• {r}</div>" for r in sig["bull_reasons"]) or f"<div style='color:{WS_MUTED};font-size:12px'>No bullish signals</div>"}
                    </div>
                    <div>
                      <div style='color:{WS_RED};font-size:12px;font-weight:600;margin-bottom:4px'>⚠️ Bear Case</div>
                      {''.join(f"<div style='color:{WS_TEXT};font-size:12px;margin:2px 0'>• {r}</div>" for r in sig["bear_reasons"]) or f"<div style='color:{WS_MUTED};font-size:12px'>No bearish signals</div>"}
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)
            st.markdown("")

        # Methodology notes
        st.markdown("---")
        with st.expander("📚 Methodology & Valuation Notes"):
            st.markdown(f"""
<div style='color:{WS_TEXT}; font-size:13px; line-height:1.7'>

**Risk Metrics (Excel Model Reference — Columns L to R)**

| Metric | Formula |
|--------|---------|
| Daily Return | Mean of daily % changes |
| Daily Volatility | Std dev of daily % changes |
| Annualized Return | `(1 + daily_ret)^252 − 1` |
| Annualized Volatility | `daily_vol × √252` |
| Sharpe Ratio | `(Ann. Return − RF) / Ann. Volatility` |
| Pearson Correlation | Correl(asset returns, benchmark returns) |
| Beta | `Cov(asset, benchmark) / Var(benchmark)` |
| Treynor Ratio | `(Ann. Return − RF) / Beta` |
| CAPM | `RF + Beta × (Market Return − RF)` |
| VaR (absolute) | `Capital × daily_vol × |z| × √holding_period` |
| VaR (%) | `VaR / Capital` |

**Note:** All annualization uses **252 trading days** per year.

**Signal Logic:** EMA crossover (7/30) + RSI confirmation + Sharpe/Alpha scoring + fundamental ratios (P/E, P/B, ROE, Revenue Growth, Profit Margin, D/E).

**VIX Regime:** < 18 = low volatility · 18–25 = caution · > 25 = high risk.
</div>
""", unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # TAB 1 — PRICE CHARTS (Heikin Ashi)
    # ═══════════════════════════════════════════════════════
    with tabs[1]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Price History — Heikin Ashi</h3>", unsafe_allow_html=True)

        sel_tk = st.selectbox("Select Asset", valid_tickers, key="chart_tk")
        df_raw = all_data[sel_tk]

        # Timeframe filter
        tf_col1, tf_col2 = st.columns([3, 1])
        with tf_col1:
            tf_opt = st.radio("Timeframe", ["1D", "5D", "1W", "1M", "3M", "1Y", "All"], horizontal=True, key="tf_opt")
        
        now = df_raw.index[-1]
        tf_map = {
            "1D": now - timedelta(days=1),
            "5D": now - timedelta(days=5),
            "1W": now - timedelta(weeks=1),
            "1M": now - timedelta(days=30),
            "3M": now - timedelta(days=90),
            "1Y": now - timedelta(days=365),
            "All": df_raw.index[0],
        }
        df_filt = df_raw[df_raw.index >= tf_map[tf_opt]]

        if len(df_filt) < 5:
            df_filt = df_raw.tail(30)

        ha = heikin_ashi(df_filt)
        price_col = df_filt["Close"]

        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            row_heights=[0.6, 0.2, 0.2],
            vertical_spacing=0.04,
            subplot_titles=[f"{sel_tk} — Heikin Ashi", "Volume", "RSI (14)"]
        )

        # Heikin Ashi candles
        colors_ha = [WS_GREEN if ha["HA_Close"].iloc[i] >= ha["HA_Open"].iloc[i] else WS_RED
                     for i in range(len(ha))]
        fig.add_trace(go.Candlestick(
            x=ha.index, open=ha["HA_Open"], high=ha["HA_High"],
            low=ha["HA_Low"], close=ha["HA_Close"],
            increasing_line_color=WS_GREEN, decreasing_line_color=WS_RED,
            increasing_fillcolor=WS_GREEN, decreasing_fillcolor=WS_RED,
            name="Heikin Ashi"
        ), row=1, col=1)

        # EMAs
        ema_settings = []
        if show_ema7:   ema_settings.append((7,   WS_BLUE,   "EMA 7"))
        if show_ema30:  ema_settings.append((30,  WS_PURPLE, "EMA 30"))
        if show_ema50:  ema_settings.append((50,  WS_GOLD,   "EMA 50"))
        if show_ema200: ema_settings.append((200, WS_RED,    "EMA 200"))
        if ema_cust:
            for p in ema_cust.split(","):
                try:
                    p = int(p.strip())
                    ema_settings.append((p, WS_ACCENT, f"EMA {p}"))
                except Exception:
                    pass

        for span, color, label in ema_settings:
            if len(price_col) > span:
                ema_vals = compute_ema(price_col, span)
                fig.add_trace(go.Scatter(
                    x=price_col.index, y=ema_vals,
                    name=label, line=dict(color=color, width=1.2, dash="dot"),
                    opacity=0.9
                ), row=1, col=1)

        # Bollinger Bands
        if show_bb and len(price_col) >= 20:
            bb_up, bb_mid, bb_low = compute_bollinger(price_col)
            fig.add_trace(go.Scatter(x=price_col.index, y=bb_up,  name="BB Upper",
                line=dict(color=WS_MUTED, width=1), fill=None), row=1, col=1)
            fig.add_trace(go.Scatter(x=price_col.index, y=bb_low, name="BB Lower",
                line=dict(color=WS_MUTED, width=1),
                fill="tonexty", fillcolor="rgba(107,114,128,0.08)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=price_col.index, y=bb_mid, name="BB Mid",
                line=dict(color=WS_MUTED, width=0.8, dash="dash")), row=1, col=1)

        # Buy/Sell signals
        if show_signals and len(df_filt) >= 30:
            sigs = generate_signals(df_filt)
            buy_idx  = sigs[sigs == "BUY"].index
            sell_idx = sigs[sigs == "SELL"].index
            if len(buy_idx):
                fig.add_trace(go.Scatter(
                    x=buy_idx, y=df_filt.loc[buy_idx, "Low"] * 0.99,
                    mode="markers", marker=dict(symbol="triangle-up", size=10, color=WS_GREEN),
                    name="BUY Signal"
                ), row=1, col=1)
            if len(sell_idx):
                fig.add_trace(go.Scatter(
                    x=sell_idx, y=df_filt.loc[sell_idx, "High"] * 1.01,
                    mode="markers", marker=dict(symbol="triangle-down", size=10, color=WS_RED),
                    name="SELL Signal"
                ), row=1, col=1)

        # Volume
        fig.add_trace(go.Bar(
            x=df_filt.index, y=df_filt["Volume"],
            marker_color=[WS_GREEN if ha["HA_Close"].iloc[i] >= ha["HA_Open"].iloc[i] else WS_RED
                          for i in range(len(ha))],
            name="Volume", opacity=0.7
        ), row=2, col=1)

        # RSI
        rsi_vals = compute_rsi(price_col)
        fig.add_trace(go.Scatter(
            x=price_col.index, y=rsi_vals, name="RSI",
            line=dict(color=WS_PURPLE, width=1.5)
        ), row=3, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color=WS_RED,   opacity=0.5, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color=WS_GREEN, opacity=0.5, row=3, col=1)

        fig.update_layout(
            paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827', family="Inter"), height=700,
            legend=dict(bgcolor='#ffffff', bordercolor='#d1d5db'),
            xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=40, b=0)
        )
        fig.update_xaxes(showgrid=True, gridcolor='#e5e7eb', zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor='#e5e7eb', zeroline=False)
        st.plotly_chart(fig, use_container_width=True)

        # ── MACD subplot
        st.markdown(f"<h4 style='color:{WS_TEXT}'>MACD</h4>", unsafe_allow_html=True)
        if len(price_col) >= 35:
            macd_line, signal_line, hist = compute_macd(price_col)
            fig_macd = go.Figure()
            fig_macd.add_trace(go.Bar(x=price_col.index, y=hist,
                marker_color=[WS_GREEN if v >= 0 else WS_RED for v in hist], name="Histogram"))
            fig_macd.add_trace(go.Scatter(x=price_col.index, y=macd_line,  line=dict(color=WS_BLUE, width=1.5), name="MACD"))
            fig_macd.add_trace(go.Scatter(x=price_col.index, y=signal_line, line=dict(color=WS_GOLD, width=1.5), name="Signal"))
            fig_macd.update_layout(
                paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                font=dict(color='#111827'), height=200,
                margin=dict(l=0, r=0, t=10, b=0)
            )
            fig_macd.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
            fig_macd.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
            st.plotly_chart(fig_macd, use_container_width=True)

        # ── Risk metric cards ────────────────────────────────
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Risk & Return Metrics — {sel_tk}</h4>", unsafe_allow_html=True)
        m = all_metrics[sel_tk]
        cols = st.columns(5)
        metric_items = [
            ("Annualized Return",    fmt_pct(m["Annualized Return"]),   WS_GREEN if m["Annualized Return"] > 0 else WS_RED),
            ("Ann. Volatility",      fmt_pct(m["Annualized Volatility"]), WS_GOLD),
            ("Sharpe Ratio",         fmt_num(m["Sharpe Ratio"], 3),       WS_GREEN if (m["Sharpe Ratio"] or 0) > 1 else WS_GOLD),
            ("Beta",                 fmt_num(m["Beta"], 3),               WS_TEXT),
            ("VaR (%)",              fmt_pct(m["VaR (%)"]),               WS_RED),
            ("Treynor Ratio",        fmt_num(m["Treynor Ratio"], 3),      WS_TEXT),
            ("CAPM",                 fmt_pct(m["CAPM"]),                  WS_ACCENT),
            ("Correlation",          fmt_num(m["Correlation (Pearson)"],3), WS_TEXT),
            ("Daily Return",         fmt_pct(m["Daily Return"]),          WS_GREEN if m["Daily Return"] > 0 else WS_RED),
            ("Daily Volatility",     fmt_pct(m["Daily Volatility"]),      WS_GOLD),
        ]
        for i, (label, val, col_c) in enumerate(metric_items):
            with cols[i % 5]:
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value' style='color:{col_c}; font-size:18px'>{val}</div>
                </div>
                """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # TAB 2 — FORECAST
    # ═══════════════════════════════════════════════════════
    with tabs[2]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>ML Price Forecast — Next 3 Months</h3>", unsafe_allow_html=True)
        st.caption("Ensemble model: Linear Regression (30%) + Ridge Polynomial deg-3 (40%) + Momentum (30%) · 95% CI ribbon")

        for tk in valid_tickers:
            df   = all_data[tk]
            price = df["Close"]
            if len(price) < 30:
                continue
            horizon = 63  # ~3 months trading days
            fc, fc_lo, fc_hi = ml_forecast(price, horizon)
            last_date = price.index[-1]
            future_dates = pd.bdate_range(start=last_date + timedelta(days=1), periods=horizon)

            fig_fc = go.Figure()
            # Historical
            fig_fc.add_trace(go.Scatter(
                x=price.index[-120:], y=price.values[-120:],
                line=dict(color=WS_BLUE, width=2), name="Historical"
            ))
            # CI band
            fig_fc.add_trace(go.Scatter(
                x=list(future_dates) + list(reversed(future_dates)),
                y=list(fc_hi) + list(reversed(fc_lo)),
                fill="toself", fillcolor=f"rgba(59,130,246,0.12)",
                line=dict(color="rgba(0,0,0,0)"), name="95% CI"
            ))
            # Forecast line
            fig_fc.add_trace(go.Scatter(
                x=future_dates, y=fc,
                line=dict(color=WS_GOLD, width=2.5, dash="dash"), name="Forecast"
            ))
            # Upper/lower
            fig_fc.add_trace(go.Scatter(x=future_dates, y=fc_hi,
                line=dict(color=WS_MUTED, width=0.8), name="Upper CI"))
            fig_fc.add_trace(go.Scatter(x=future_dates, y=fc_lo,
                line=dict(color=WS_MUTED, width=0.8), name="Lower CI"))

            # Add vertical line at today
            fig_fc.add_vline(x=str(last_date), line_dash="dash", line_color=WS_ACCENT, opacity=0.5)

            pct_chg = fc[-1] / price.values[-1] - 1
            arrow_color = WS_GREEN if pct_chg >= 0 else WS_RED

            fig_fc.update_layout(
                title=dict(text=f"{tk}  ·  +63d forecast  <span style='color:{arrow_color}'>({'+' if pct_chg >= 0 else ''}{pct_chg:.1%})</span>",
                           font=dict(color='#111827', size=15)),
                paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                font=dict(color='#111827'), height=350,
                legend=dict(bgcolor='#ffffff', bordercolor='#d1d5db'),
                margin=dict(l=0, r=0, t=50, b=0)
            )
            fig_fc.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
            fig_fc.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
            st.plotly_chart(fig_fc, use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # TAB 3 — BENCHMARK
    # ═══════════════════════════════════════════════════════
    with tabs[3]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Benchmark Comparison — {bench_label}</h3>", unsafe_allow_html=True)

        fig_bench = go.Figure()
        if not bench_df.empty:
            bench_norm = bench_df["Close"] / bench_df["Close"].iloc[0] * 100
            fig_bench.add_trace(go.Scatter(
                x=bench_norm.index, y=bench_norm.values,
                line=dict(color=WS_GOLD, width=2.5), name=bench_label
            ))

        colors_list = [WS_BLUE, WS_GREEN, WS_PURPLE, WS_ACCENT, WS_RED, "#f97316", "#ec4899"]
        for i, tk in enumerate(valid_tickers):
            df = all_data[tk]
            norm = df["Close"] / df["Close"].iloc[0] * 100
            fig_bench.add_trace(go.Scatter(
                x=norm.index, y=norm.values,
                line=dict(color=colors_list[i % len(colors_list)], width=2),
                name=tk
            ))

        fig_bench.update_layout(
            paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=500,
            legend=dict(bgcolor='#ffffff', bordercolor='#d1d5db'),
            yaxis_title="Indexed (base=100)", margin=dict(l=0, r=0, t=20, b=0)
        )
        fig_bench.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
        fig_bench.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
        fig_bench.add_hline(y=100, line_dash="dot", line_color=WS_MUTED, opacity=0.5)
        st.plotly_chart(fig_bench, use_container_width=True)

        # Return vs Volatility scatter
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Risk/Return Scatter</h4>", unsafe_allow_html=True)
        scatter_data = []
        for tk in valid_tickers:
            m = all_metrics[tk]
            scatter_data.append({"Ticker": tk, "Ann. Return": m["Annualized Return"], "Ann. Volatility": m["Annualized Volatility"], "Sharpe": m["Sharpe Ratio"] or 0})

        if not bench_df.empty and not bench_ret.empty:
            bm = risk_metrics(bench_ret, bench_ret, rf_rate, capital, conf)
            scatter_data.append({"Ticker": bench_label.split("(")[0].strip(), "Ann. Return": bm["Annualized Return"], "Ann. Volatility": bm["Annualized Volatility"], "Sharpe": bm["Sharpe Ratio"] or 0})

        sc_df = pd.DataFrame(scatter_data)
        fig_sc = px.scatter(sc_df, x="Ann. Volatility", y="Ann. Return", text="Ticker",
            color="Sharpe", color_continuous_scale="RdYlGn",
            size=[abs(s)+0.1 for s in sc_df["Sharpe"]],
            labels={"Ann. Volatility": "Annualized Volatility", "Ann. Return": "Annualized Return"})
        fig_sc.update_traces(textposition="top center", marker=dict(sizemin=8))
        fig_sc.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=400, margin=dict(l=0, r=0, t=20, b=0))
        fig_sc.update_xaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".1%")
        fig_sc.update_yaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".1%")
        st.plotly_chart(fig_sc, use_container_width=True)

        # Metrics table vs benchmark
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Risk Metrics vs Benchmark</h4>", unsafe_allow_html=True)
        rows = []
        for tk in valid_tickers:
            m = all_metrics[tk]
            rows.append({
                "Ticker": tk,
                "Beta": fmt_num(m["Beta"], 3),
                "Correlation": fmt_num(m["Correlation (Pearson)"], 3),
                "CAPM": fmt_pct(m["CAPM"]),
                "Alpha": fmt_pct((m["Annualized Return"] or 0) - (m["CAPM"] or 0)),
                "Treynor": fmt_num(m["Treynor Ratio"], 3),
                "VaR (abs)": fmt_usd(m["VaR (absolute)"]),
                "VaR (%)": fmt_pct(m["VaR (%)"]),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Ticker"), use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # TAB 4 — CORRELATION
    # ═══════════════════════════════════════════════════════
    with tabs[4]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Return Correlation Analysis</h3>", unsafe_allow_html=True)

        returns_df = pd.DataFrame({
            tk: all_data[tk]["Close"].pct_change().dropna()
            for tk in valid_tickers
        }).dropna()

        if not bench_df.empty:
            returns_df[bench_label.split("(")[0].strip()] = bench_df["Close"].pct_change().reindex(returns_df.index)

        corr = returns_df.corr()

        fig_heat = px.imshow(corr, text_auto=".2f",
            color_continuous_scale=[(0, WS_RED), (0.5, "#1f2937"), (1, WS_GREEN)],
            aspect="auto", zmin=-1, zmax=1, title="Pearson Correlation — Daily Returns")
        fig_heat.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=500, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_heat, use_container_width=True)

        # Rolling correlation
        if len(valid_tickers) >= 2:
            st.markdown(f"<h4 style='color:{WS_TEXT}'>Rolling 30-Day Correlation vs Benchmark</h4>", unsafe_allow_html=True)
            fig_roll = go.Figure()
            bench_col = bench_label.split("(")[0].strip()
            if bench_col in returns_df.columns:
                for i, tk in enumerate(valid_tickers):
                    roll_c = returns_df[tk].rolling(30).corr(returns_df[bench_col])
                    fig_roll.add_trace(go.Scatter(
                        x=roll_c.index, y=roll_c,
                        name=tk, line=dict(color=colors_list[i % len(colors_list)], width=1.5)
                    ))
                fig_roll.add_hline(y=0, line_dash="dot", line_color=WS_MUTED, opacity=0.5)
                fig_roll.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                    font=dict(color='#111827'), height=300, margin=dict(l=0, r=0, t=20, b=0))
                fig_roll.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
                fig_roll.update_yaxes(showgrid=True, gridcolor='#e5e7eb', range=[-1, 1])
                st.plotly_chart(fig_roll, use_container_width=True)

        # Pair returns scatter
        if len(valid_tickers) >= 2:
            st.markdown(f"<h4 style='color:{WS_TEXT}'>Pair Returns Scatter</h4>", unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                tk_a = st.selectbox("Asset X", valid_tickers, index=0, key="corr_a")
            with col_b:
                tk_b = st.selectbox("Asset Y", valid_tickers, index=min(1, len(valid_tickers)-1), key="corr_b")
            if tk_a != tk_b:
                common = returns_df[[tk_a, tk_b]].dropna()
                fig_pair = px.scatter(common, x=tk_a, y=tk_b, trendline="ols",
                    opacity=0.5)
                fig_pair.update_traces(marker=dict(color=WS_BLUE), selector=dict(mode="markers"))
                fig_pair.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                    font=dict(color='#111827'), height=350, margin=dict(l=0, r=0, t=20, b=0))
                fig_pair.update_xaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".2%")
                fig_pair.update_yaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".2%")
                st.plotly_chart(fig_pair, use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # TAB 5 — COVARIANCE
    # ═══════════════════════════════════════════════════════
    with tabs[5]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Annualized Covariance Matrix</h3>", unsafe_allow_html=True)

        ret_df2 = pd.DataFrame({
            tk: all_data[tk]["Close"].pct_change().dropna()
            for tk in valid_tickers
        }).dropna()

        cov_ann = ret_df2.cov() * TRADING_DAYS

        fig_cov = px.imshow(cov_ann, text_auto=".4f",
            color_continuous_scale=[(0, WS_BG), (0.5, WS_BLUE), (1, WS_PURPLE)],
            aspect="auto", title="Annualized Covariance (252 trading days)")
        fig_cov.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=450, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_cov, use_container_width=True)

        # Covariance table
        st.dataframe(
            cov_ann.style.format("{:.6f}")
            .set_properties(**{"background-color": "#ffffff", "color": "#111827",
                               "border": "1px solid #e5e7eb", "text-align": "right"}),
            use_container_width=True
        )

        # Efficient frontier (Monte Carlo)
        if len(valid_tickers) >= 2:
            st.markdown(f"<h4 style='color:{WS_TEXT}'>Monte Carlo Efficient Frontier (10,000 portfolios)</h4>", unsafe_allow_html=True)
            n_assets = len(valid_tickers)
            mean_rets = ret_df2.mean() * TRADING_DAYS
            cov_mat   = ret_df2.cov() * TRADING_DAYS
            n_sim = 10_000
            sim_rets = []
            sim_vols = []
            sim_sharpes = []
            rng = np.random.default_rng(42)
            for _ in range(n_sim):
                w = rng.random(n_assets)
                w /= w.sum()
                pr = float(w @ mean_rets)
                pv = float(np.sqrt(w @ cov_mat.values @ w))
                sim_rets.append(pr)
                sim_vols.append(pv)
                sim_sharpes.append((pr - rf_rate) / pv if pv > 0 else 0)
            fig_ef = go.Figure(go.Scatter(
                x=sim_vols, y=sim_rets, mode="markers",
                marker=dict(color=sim_sharpes, colorscale="RdYlGn", size=3, opacity=0.6,
                            colorbar=dict(title="Sharpe")),
                name="Portfolios"
            ))
            fig_ef.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                font=dict(color='#111827'), height=420,
                xaxis_title="Annualized Volatility", yaxis_title="Annualized Return",
                margin=dict(l=0, r=0, t=20, b=0))
            fig_ef.update_xaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".1%")
            fig_ef.update_yaxes(showgrid=True, gridcolor='#e5e7eb', tickformat=".1%")
            st.plotly_chart(fig_ef, use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # TAB 6 — FUNDAMENTALS
    # ═══════════════════════════════════════════════════════
    with tabs[6]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Fundamental Analysis — KPIs · DCF · FCF · Balance Sheet</h3>", unsafe_allow_html=True)

        fund_tk = st.selectbox("Select Asset", valid_tickers, key="fund_tk")
        info    = all_info[fund_tk]

        # ── Key ratios
        kpi_items = [
            ("Market Cap",       info.get("marketCap"),         lambda v: f"${v/1e9:.2f}B"),
            ("P/E (Trailing)",   info.get("trailingPE"),        lambda v: f"{v:.2f}x"),
            ("P/E (Forward)",    info.get("forwardPE"),         lambda v: f"{v:.2f}x"),
            ("Price/Book",       info.get("priceToBook"),       lambda v: f"{v:.2f}x"),
            ("Price/Sales",      info.get("priceToSalesTrailing12Months"), lambda v: f"{v:.2f}x"),
            ("EV/EBITDA",        info.get("enterpriseToEbitda"), lambda v: f"{v:.2f}x"),
            ("EPS (Trailing)",   info.get("trailingEps"),       lambda v: f"${v:.2f}"),
            ("EPS (Forward)",    info.get("forwardEps"),        lambda v: f"${v:.2f}"),
            ("Dividend Yield",   info.get("dividendYield"),     lambda v: f"{v:.2%}"),
            ("ROE",              info.get("returnOnEquity"),    lambda v: f"{v:.2%}"),
            ("ROA",              info.get("returnOnAssets"),    lambda v: f"{v:.2%}"),
            ("Profit Margin",    info.get("profitMargins"),     lambda v: f"{v:.2%}"),
            ("Op. Margin",       info.get("operatingMargins"),  lambda v: f"{v:.2%}"),
            ("Revenue Growth",   info.get("revenueGrowth"),    lambda v: f"{v:.2%}"),
            ("Earnings Growth",  info.get("earningsGrowth"),   lambda v: f"{v:.2%}"),
            ("Debt/Equity",      info.get("debtToEquity"),     lambda v: f"{v:.1f}%"),
            ("Current Ratio",    info.get("currentRatio"),     lambda v: f"{v:.2f}x"),
            ("Quick Ratio",      info.get("quickRatio"),       lambda v: f"{v:.2f}x"),
            ("Beta",             info.get("beta"),             lambda v: f"{v:.3f}"),
            ("52W High",         info.get("fiftyTwoWeekHigh"), lambda v: f"${v:.2f}"),
            ("52W Low",          info.get("fiftyTwoWeekLow"),  lambda v: f"${v:.2f}"),
            ("Target Price",     info.get("targetMeanPrice"),  lambda v: f"${v:.2f}"),
        ]

        cols_kpi = st.columns(4)
        for i, (label, val, fmt_fn) in enumerate(kpi_items):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                display = "N/A"
            else:
                try:
                    display = fmt_fn(val)
                except Exception:
                    display = str(val)
            with cols_kpi[i % 4]:
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value' style='font-size:16px; color:{WS_ACCENT}'>{display}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Financial statements
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Financial Statements</h4>", unsafe_allow_html=True)
        inc, bal, cf = fetch_financials(fund_tk)

        if not inc.empty:
            with st.expander("📊 Income Statement (P&L)", expanded=True):
                display_inc = inc.copy()
                display_inc.columns = [str(c)[:10] for c in display_inc.columns]
                st.dataframe(display_inc.map(lambda v: f"${v/1e6:.1f}M" if isinstance(v, (int, float)) and not np.isnan(v) else "N/A"),
                             use_container_width=True)

        if not bal.empty:
            with st.expander("🏦 Balance Sheet"):
                display_bal = bal.copy()
                display_bal.columns = [str(c)[:10] for c in display_bal.columns]
                st.dataframe(display_bal.map(lambda v: f"${v/1e6:.1f}M" if isinstance(v, (int, float)) and not np.isnan(v) else "N/A"),
                             use_container_width=True)

        if not cf.empty:
            with st.expander("💵 Cash Flow Statement (FCF)"):
                display_cf = cf.copy()
                display_cf.columns = [str(c)[:10] for c in display_cf.columns]
                st.dataframe(display_cf.map(lambda v: f"${v/1e6:.1f}M" if isinstance(v, (int, float)) and not np.isnan(v) else "N/A"),
                             use_container_width=True)

        # ── DCF Simulator
        st.markdown("---")
        st.markdown(f"<h4 style='color:{WS_TEXT}'>DCF Intrinsic Value Simulator</h4>", unsafe_allow_html=True)

        fcf_base = info.get("freeCashflow", None)
        shares   = info.get("sharesOutstanding", None)
        net_debt = (info.get("totalDebt", 0) or 0) - (info.get("totalCash", 0) or 0)

        dcf_col1, dcf_col2, dcf_col3 = st.columns(3)
        with dcf_col1:
            fcf_input = st.number_input("Base FCF ($M)", value=float((fcf_base or 1e9) / 1e6), step=100.0)
            fcf_input *= 1e6
        with dcf_col2:
            g_rate  = st.slider("Growth Rate (5Y)", 0.0, 0.40, 0.10, step=0.01)
        with dcf_col3:
            wacc    = st.slider("WACC / Discount Rate", 0.05, 0.25, 0.10, step=0.005)

        terminal_g = st.slider("Terminal Growth Rate", 0.0, 0.05, 0.025, step=0.005)

        # Simple DCF
        if fcf_input and shares:
            cash_flows = []
            cf_val = fcf_input
            for yr in range(1, 6):
                cf_val *= (1 + g_rate)
                pv = cf_val / (1 + wacc) ** yr
                cash_flows.append({"Year": f"Y+{yr}", "FCF ($M)": cf_val/1e6, "PV ($M)": pv/1e6})
            terminal_val = cf_val * (1 + terminal_g) / (wacc - terminal_g)
            terminal_pv  = terminal_val / (1 + wacc) ** 5
            total_pv  = sum(r["PV ($M)"] for r in cash_flows) * 1e6 + terminal_pv
            equity_val   = total_pv - net_debt
            intrinsic    = equity_val / shares
            current_px   = all_data[fund_tk]["Close"].iloc[-1]
            upside       = intrinsic / current_px - 1

            dcf_df = pd.DataFrame(cash_flows)
            fig_dcf = px.bar(dcf_df, x="Year", y=["FCF ($M)", "PV ($M)"], barmode="group",
                color_discrete_sequence=[WS_BLUE, WS_GREEN])
            fig_dcf.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
                font=dict(color='#111827'), height=300, margin=dict(l=0, r=0, t=20, b=0))
            fig_dcf.update_xaxes(showgrid=False)
            fig_dcf.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
            st.plotly_chart(fig_dcf, use_container_width=True)

            upside_color = WS_GREEN if upside >= 0 else WS_RED
            st.markdown(f"""
            <div class='metric-card' style='display:flex; gap:30px; flex-wrap:wrap'>
              <div><div class='metric-label'>Intrinsic Value (DCF)</div>
                   <div class='metric-value' style='color:{WS_GOLD}'>${intrinsic:.2f}</div></div>
              <div><div class='metric-label'>Current Price</div>
                   <div class='metric-value'>${current_px:.2f}</div></div>
              <div><div class='metric-label'>Upside / Downside</div>
                   <div class='metric-value' style='color:{upside_color}'>{upside:+.1%}</div></div>
              <div><div class='metric-label'>Terminal Value (PV)</div>
                   <div class='metric-value' style='color:{WS_ACCENT}'>${terminal_pv/1e9:.2f}B</div></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("DCF data unavailable for this ticker — FCF or shares outstanding not found in Yahoo Finance.")

    # ═══════════════════════════════════════════════════════
    # TAB 7 — PORTFOLIO
    # ═══════════════════════════════════════════════════════
    with tabs[7]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Portfolio Analytics</h3>", unsafe_allow_html=True)

        # Equal-weight portfolio
        ret_port = pd.DataFrame({
            tk: all_data[tk]["Close"].pct_change().dropna()
            for tk in valid_tickers
        }).dropna()

        weights = np.array([1 / len(valid_tickers)] * len(valid_tickers))
        port_ret_series = ret_port @ weights
        port_cum = (1 + port_ret_series).cumprod()

        # Portfolio metrics
        port_ann_ret = (1 + port_ret_series.mean()) ** TRADING_DAYS - 1
        port_ann_vol = port_ret_series.std() * np.sqrt(TRADING_DAYS)
        port_sharpe  = (port_ann_ret - rf_rate) / port_ann_vol if port_ann_vol > 0 else np.nan

        col_p1, col_p2, col_p3 = st.columns(3)
        for col, label, val, color in [
            (col_p1, "Portfolio Ann. Return",     fmt_pct(port_ann_ret), WS_GREEN if port_ann_ret>0 else WS_RED),
            (col_p2, "Portfolio Ann. Volatility",  fmt_pct(port_ann_vol), WS_GOLD),
            (col_p3, "Portfolio Sharpe",           fmt_num(port_sharpe, 3), WS_GREEN if (port_sharpe or 0)>1 else WS_GOLD),
        ]:
            with col:
                st.markdown(f"""
                <div class='metric-card'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value' style='color:{color}'>{val}</div>
                </div>
                """, unsafe_allow_html=True)

        # Cumulative return chart
        fig_cum = go.Figure()
        for i, tk in enumerate(valid_tickers):
            cum = (1 + ret_port[tk]).cumprod()
            fig_cum.add_trace(go.Scatter(x=cum.index, y=cum, name=tk,
                line=dict(color=colors_list[i % len(colors_list)], width=1.5)))
        fig_cum.add_trace(go.Scatter(x=port_cum.index, y=port_cum,
            name="Equal-Weight Portfolio",
            line=dict(color=WS_GOLD, width=2.5, dash="dash")))
        if not bench_df.empty:
            bench_cum = (1 + bench_df["Close"].pct_change().reindex(ret_port.index)).cumprod()
            fig_cum.add_trace(go.Scatter(x=bench_cum.index, y=bench_cum,
                name=bench_label.split("(")[0].strip(),
                line=dict(color=WS_MUTED, width=1.5, dash="dot")))
        fig_cum.add_hline(y=1, line_dash="dot", line_color=WS_MUTED, opacity=0.5)
        fig_cum.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=400,
            legend=dict(bgcolor='#ffffff', bordercolor='#d1d5db'),
            yaxis_title="Cumulative Return", margin=dict(l=0, r=0, t=20, b=0))
        fig_cum.update_xaxes(showgrid=True, gridcolor='#e5e7eb')
        fig_cum.update_yaxes(showgrid=True, gridcolor='#e5e7eb')
        st.plotly_chart(fig_cum, use_container_width=True)

        # Weights donut
        fig_donut = go.Figure(go.Pie(
            labels=valid_tickers, values=weights, hole=0.55,
            marker_colors=colors_list[:len(valid_tickers)],
            textfont=dict(color='#111827')
        ))
        fig_donut.update_layout(title="Portfolio Weights (Equal-Weight)",
            paper_bgcolor='#f8fafc', font=dict(color='#111827'), height=300,
            legend=dict(bgcolor='#ffffff'), margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_donut, use_container_width=True)

        # Drawdown
        st.markdown(f"<h4 style='color:{WS_TEXT}'>Max Drawdown per Asset</h4>", unsafe_allow_html=True)
        dd_rows = []
        for tk in valid_tickers:
            cum_r = (1 + ret_port[tk]).cumprod()
            roll_max = cum_r.cummax()
            drawdown = (cum_r / roll_max - 1)
            dd_rows.append({"Ticker": tk, "Max Drawdown": drawdown.min(), "Current Drawdown": drawdown.iloc[-1]})
        dd_df = pd.DataFrame(dd_rows)
        fig_dd = px.bar(dd_df, x="Ticker", y="Max Drawdown",
            color="Max Drawdown", color_continuous_scale=[[0, WS_RED], [1, WS_GREEN]],
            text="Max Drawdown")
        fig_dd.update_traces(texttemplate="%{text:.1%}", textposition="outside")
        fig_dd.update_layout(paper_bgcolor='#f8fafc', plot_bgcolor='#ffffff',
            font=dict(color='#111827'), height=300, margin=dict(l=0, r=0, t=20, b=0), showlegend=False)
        fig_dd.update_yaxes(tickformat=".1%", showgrid=True, gridcolor='#e5e7eb')
        st.plotly_chart(fig_dd, use_container_width=True)

    # ═══════════════════════════════════════════════════════
    # TAB 8 — EXPORT
    # ═══════════════════════════════════════════════════════
    with tabs[8]:
        st.markdown(f"<h3 style='color:{WS_GOLD}'>Export Results to Excel</h3>", unsafe_allow_html=True)
        st.markdown("Download the complete risk/return analysis, price data, and correlation matrices.")

        if st.button("📦  Generate Excel Report"):
            with st.spinner("Building Excel workbook …"):
                buf = io.BytesIO()
                with pd.ExcelWriter(buf, engine="openpyxl") as writer:

                    # Sheet 1: Summary
                    summary_rows = []
                    for tk in valid_tickers:
                        m    = all_metrics[tk]
                        info = all_info[tk]
                        sig  = signal_recommendation(m, info)
                        summary_rows.append({
                            "Ticker":                  tk,
                            "Name":                    info.get("shortName", tk),
                            "Daily Return":            m["Daily Return"],
                            "Daily Volatility":        m["Daily Volatility"],
                            "Annualized Return":       m["Annualized Return"],
                            "Annualized Volatility":   m["Annualized Volatility"],
                            "Sharpe Ratio":            m["Sharpe Ratio"],
                            "Correlation (Pearson)":   m["Correlation (Pearson)"],
                            "Beta":                    m["Beta"],
                            "Treynor Ratio":           m["Treynor Ratio"],
                            "CAPM":                    m["CAPM"],
                            "Risk-Free Rate":          m["Risk-Free Rate"],
                            "Capital":                 m["Capital"],
                            "Confidence Interval":     m["Confidence Interval"],
                            "Significance Level":      m["Significance Level"],
                            "z-value":                 m["z-value"],
                            "VaR (absolute)":          m["VaR (absolute)"],
                            "VaR (%)":                 m["VaR (%)"],
                            "Signal":                  sig["recommendation"],
                            "Valuation":               sig["valuation"],
                        })
                    pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Risk_Return_Summary", index=False)

                    # Sheet 2: Price history per ticker
                    for tk in valid_tickers:
                        df_out = all_data[tk][["Open", "High", "Low", "Close", "Volume"]].copy()
                        df_out.index = df_out.index.tz_localize(None) if df_out.index.tz else df_out.index
                        df_out.to_excel(writer, sheet_name=f"Prices_{tk[:20]}")

                    # Sheet 3: Returns
                    ret_out = pd.DataFrame({
                        tk: all_data[tk]["Close"].pct_change().dropna()
                        for tk in valid_tickers
                    })
                    ret_out.index = ret_out.index.tz_localize(None) if ret_out.index.tz else ret_out.index
                    ret_out.to_excel(writer, sheet_name="Daily_Returns")

                    # Sheet 4: Correlation
                    ret_out.corr().to_excel(writer, sheet_name="Correlation_Matrix")

                    # Sheet 5: Covariance
                    (ret_out.cov() * TRADING_DAYS).to_excel(writer, sheet_name="Covariance_Annualized")

                    # Sheet 6: Benchmark
                    if not bench_df.empty:
                        bd = bench_df[["Open", "High", "Low", "Close", "Volume"]].copy()
                        bd.index = bd.index.tz_localize(None) if bd.index.tz else bd.index
                        bd.to_excel(writer, sheet_name="Benchmark")

                buf.seek(0)
                st.download_button(
                    "📥  Download Excel Report",
                    data=buf,
                    file_name=f"financial_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
                st.success("✅ Report ready — click above to download.")
