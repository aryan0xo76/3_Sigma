import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import scipy.stats as si
import plotly.express as px
from datetime import datetime
from typing import Tuple, Optional

# config + styling
st.set_page_config(page_title="3 Sigma", layout="wide", page_icon="📈")

# "bloomberg styled css"
st.markdown("""
<style>
    /* 1. Global Font Size Increase */
    html, body, [class*="css"] {
        font-family: 'Roboto Mono', monospace;
        font-size: 18px; /* Increased from default */
    }
    
    /* 2. Dark Theme Backgrounds */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    
    /* 3. Metric Card Styling (Bigger & Bolder) */
    .metric-card {
        background-color: #1e2130;
        border: 1px solid #30334e;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-value {
        font-size: 32px; /* Much bigger numbers */
        font-weight: bold;
        color: #00ff7f; /* Neon Green */
    }
    .metric-label {
        font-size: 18px;
        color: #e0e0e0; /* Brighter grey */
        font-weight: 600;
    }
    
    /* 4. Tab Visibility Fix (Make unselected tabs visible) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1e2130;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #ffffff; /* White text for unselected tabs */
        font-size: 20px; /* Bigger tab text */
    }
    .stTabs [aria-selected="true"] {
        background-color: #00ff7f !important; /* Neon Green background for selected */
        color: #000000 !important; /* Black text for selected */
        font-weight: bold;
    }

    /* 5. Header Styling */
    h1 { font-size: 42px !important; color: #00ff7f !important; }
    h2 { font-size: 30px !important; }
    h3 { font-size: 24px !important; }

</style>
""", unsafe_allow_html=True)

# Constants
TRADING_DAYS = 252
DEFAULT_RISK_FREE = 0.045
DEFAULT_TICKERS = "AAPL,NVDA,AMD,MSFT,AMZN,META,SPY,QQQ,IWM,COIN"

# engine

def black_scholes_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> Tuple[float, float]:
    try:
        if T <= 1e-5: return 0.0, 0.0
        
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        
        if option_type == 'call':
            price = S * si.norm.cdf(d1) - K * np.exp(-r * T) * si.norm.cdf(d2)
            delta = si.norm.cdf(d1)
        else:
            price = K * np.exp(-r * T) * si.norm.cdf(-d2) - S * si.norm.cdf(-d1)
            delta = si.norm.cdf(d1) - 1
            
        return price, delta
    except Exception:
        return 0.0, 0.0

@st.cache_data(ttl=300) 
def fetch_market_metrics(ticker: str) -> Tuple[Optional[float], Optional[float]]:
    try:
        stock = yf.Ticker(ticker)
        try:
            spot = stock.fast_info['last_price']
        except:
            hist = stock.history(period="1d")
            spot = hist['Close'].iloc[-1] if not hist.empty else None

        hist_vol = stock.history(period="3mo")
        if len(hist_vol) < 20: return None, None
        
        hist_vol['log_ret'] = np.log(hist_vol['Close'] / hist_vol['Close'].shift(1))
        sigma = hist_vol['log_ret'].std() * np.sqrt(TRADING_DAYS)
        
        return spot, sigma
    except Exception:
        return None, None

def scan_chain(ticker: str, spot: float, sigma: float, r: float) -> pd.DataFrame:
    stock = yf.Ticker(ticker)
    try:
        exps = stock.options
        if not exps: return pd.DataFrame()
        
        target_exp = next((d for d in exps if 20 < (datetime.strptime(d, "%Y-%m-%d") - datetime.now()).days < 50), exps[0])
        chain = stock.option_chain(target_exp).calls
        
        mask = (chain['volume'] > 0) & (chain['strike'] > spot * 0.8) & (chain['strike'] < spot * 1.2)
        df = chain.loc[mask].copy()
        
        if df.empty: return pd.DataFrame()

        T = (datetime.strptime(target_exp, "%Y-%m-%d") - datetime.now()).days / 365.0
        greeks = df.apply(lambda x: black_scholes_greeks(spot, x['strike'], T, r, sigma), axis=1)
        
        df['BS_Price'] = [g[0] for g in greeks]
        df['Delta'] = [g[1] for g in greeks]
        
        df['Mispricing'] = df['lastPrice'] - df['BS_Price']
        df['Discount_Pct'] = (df['Mispricing'] / df['BS_Price']) * 100
        df['Vol_Spread'] = df['impliedVolatility'] - sigma
        df['Ticker'] = ticker
        
        return df[['Ticker', 'strike', 'lastPrice', 'BS_Price', 'Discount_Pct', 'Delta', 'volume', 'impliedVolatility']]
    except Exception:
        return pd.DataFrame()

# ui/ux layout

st.title("VOLATILITY ARBITRAGE ENGINE")

with st.sidebar:
    st.header("CONFIGURATION")
    tickers = st.text_area("Watchlist", DEFAULT_TICKERS, height=150)
    risk_free = st.number_input("Risk-Free Rate (r)", 0.01, 0.10, DEFAULT_RISK_FREE, 0.001)
    min_disc = st.slider("Min Discount Threshold (%)", 5, 50, 15)
    
    st.markdown("---")
    st.markdown("### METHODOLOGY")
    st.caption("""
    **Model:** Black-Scholes-Merton Pricing Engine.
    
    **Volatility:** Baseline derived from 3-month annualized log-returns (Realized Volatility).
    
    **Data Source:** Yahoo Finance API (Public Snapshot).
    
    **Update Frequency:** Data is 15-minute delayed market snapshots, refreshed on every 'Scan' action.
    """)

if st.sidebar.button("INITIATE SCAN"):
    ticker_list = [t.strip().upper() for t in tickers.split(',')]
    results = []
    
    bar = st.progress(0)
    status = st.empty()
    
    for i, t in enumerate(ticker_list):
        status.markdown(f"Processing data stream: **{t}**")
        spot, sigma = fetch_market_metrics(t)
        
        if spot and sigma:
            data = scan_chain(t, spot, sigma, risk_free)
            if not data.empty:
                results.append(data[data['Discount_Pct'] <= -min_disc])
        
        bar.progress((i + 1) / len(ticker_list))
    
    bar.empty()
    status.empty()
    
    if results:
        final_df = pd.concat(results, ignore_index=True)
        final_df = final_df.sort_values('Discount_Pct')
        
        st.subheader("HIGH CONVICTION TARGETS")
        
        whale = final_df.loc[final_df['volume'].idxmax()]
        gem = final_df.iloc[0] 
        lotto = final_df.loc[final_df['lastPrice'].idxmin()]

        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">HIGHEST LIQUIDITY (THE WHALE)</div>
                <div class="metric-value">{whale['Ticker']} ${whale['strike']} C</div>
                <div style="color: #ddd;">Vol: {int(whale['volume'])} | Disc: {whale['Discount_Pct']:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
        with c2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">DEEPEST DISCOUNT (THE GEM)</div>
                <div class="metric-value">{gem['Ticker']} ${gem['strike']} C</div>
                <div style="color: #ddd;">Price: ${gem['lastPrice']:.2f} | Fair: ${gem['BS_Price']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">LOWEST PREMIUM (THE LOTTO)</div>
                <div class="metric-value">{lotto['Ticker']} ${lotto['strike']} C</div>
                <div style="color: #ddd;">Entry: ${lotto['lastPrice']:.2f} | Delta: {lotto['Delta']:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("---")
        
        t1, t2 = st.tabs(["DATA FEED", "VOLATILITY SURFACE"])
        
        with t1:
            st.dataframe(
                final_df.style.format({
                    'lastPrice': '${:.2f}',
                    'BS_Price': '${:.2f}',
                    'Discount_Pct': '{:.1f}%',
                    'Delta': '{:.2f}',
                    'impliedVolatility': '{:.1%}'
                }).background_gradient(subset=['Discount_Pct'], cmap='RdYlGn_r'),
                use_container_width=True,
                height=500
            )
            
        with t2:
            fig = px.scatter(
                final_df, 
                x='strike', 
                y='impliedVolatility', 
                color='Ticker', 
                size='volume',
                title='Volatility Smile Analysis (IV vs Strike)',
                labels={'impliedVolatility': 'Implied Volatility', 'strike': 'Strike Price'},
                template='plotly_dark'
            )
            fig.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey'), opacity=0.9, size=12))
            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("No arbitrage opportunities detected for this risk.")