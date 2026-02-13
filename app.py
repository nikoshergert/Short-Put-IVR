import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import numpy as np
import requests
import io
from datetime import date

# --- SETUP & TITEL ---
st.set_page_config(page_title="Aktien-Scanner Deluxe", layout="wide")
st.title("📈 S&P 500 & Nasdaq 100 Scanner")

# --- SIDEBAR EINSTELLUNGEN ---
st.sidebar.header("Filter-Parameter")

# Deine gewünschten Schieberegler
vix_threshold = st.sidebar.slider("VIX Limit (Angst-Index)", 10.0, 40.0, 28.0)
min_price = st.sidebar.number_input("Mindestpreis ($)", 0, 5000, 10)
min_ivr = st.sidebar.slider("Mindest IVR", 0, 100, 0)
max_rsi = st.sidebar.slider("Maximaler RSI (7W)", 30, 90, 60)
min_earn_days = st.sidebar.slider("Earnings mind. in X Tagen", 0, 30, 0)
min_vola = st.sidebar.slider("Mindest Vola (%)", 0, 100, 15)

# --- FUNKTIONEN ---
@st.cache_data(ttl=3600) # Cache für 1 Stunde
def get_tickers():
    headers = {'User-Agent': 'Mozilla/5.0'}
    # S&P 500
    url_sp = 'https://en.wikipedia.org/wiki/List_of_S%26P_500_companies'
    tickers_sp = pd.read_html(io.StringIO(requests.get(url_sp, headers=headers).text))[0]['Symbol'].tolist()
    # Nasdaq 100
    url_nas = 'https://en.wikipedia.org/wiki/Nasdaq-100'
    tickers_nas = pd.read_html(io.StringIO(requests.get(url_nas, headers=headers).text))[4]['Ticker'].tolist()
    combined = list(set(tickers_sp + tickers_nas))
    return [t.replace('.', '-') for t in combined]

def run_scanner():
    tickers = get_tickers()
    today = date.today()
    
    # VIX Check
    vix_data = yf.download("^VIX", period="5d", progress=False)
    if isinstance(vix_data.columns, pd.MultiIndex): vix_data.columns = vix_data.columns.get_level_values(0)
    vix_latest = float(vix_data['Close'].iloc[-1])
    
    if vix_latest > vix_threshold:
        st.warning(f"VIX ({vix_latest:.2f}) ist über dem Limit von {vix_threshold}. Der Markt ist zu volatil.")
        return pd.DataFrame()

    results = []
    progress_bar = st.progress(0)
    
    for i, ticker in enumerate(tickers):
        try:
            # Fortschrittsanzeige
            progress_bar.progress((i + 1) / len(tickers))
            
            df_d = yf.download(ticker, period="2y", interval="1d", progress=False, auto_adjust=True)
            if df_d.empty or len(df_d) < 252: continue
            if isinstance(df_d.columns, pd.MultiIndex): df_d.columns = df_d.columns.get_level_values(0)

            # --- VOLA & IVR ---
            log_ret = np.log(df_d['Close'] / df_d['Close'].shift(1))
            vola_series = log_ret.rolling(window=30).std() * np.sqrt(252) * 100
            current_vola = float(vola_series.iloc[-1])
            vola_min, vola_max = vola_series.tail(252).min(), vola_series.tail(252).max()
            ivr = ((current_vola - vola_min) / (vola_max - vola_min)) * 100

            # --- EARNINGS ---
            stock = yf.Ticker(ticker)
            days_to_earn = 999
            cal = stock.calendar
            if cal is not None and 'Earnings Date' in cal:
                next_earn = cal['Earnings Date'][0]
                if hasattr(next_earn, 'date'): next_earn = next_earn.date()
                days_to_earn = (next_earn - today).days

            # --- PREIS & TREND (WEEKLY) ---
            price = float(df_d['Close'].iloc[-1])
            df_w = df_d.resample('W').last()
            df_w['sma30'] = ta.sma(df_w['Close'], length=30)
            df_w['ma26'] = ta.sma(df_w['Close'], length=26)
            df_w['rsl'] = df_w['Close'] / df_w['ma26']
            df_w['rsi'] = ta.rsi(df_w['Close'], length=7)
            
            # --- FILTER ANWENDEN ---
            if price < min_price: continue
            if ivr < min_ivr: continue
            if days_to_earn < min_earn_days: continue
            if current_vola < min_vola: continue
            
            # Deine Trend-Logik (MACD, Stochastik etc.)
            macd = ta.macd(df_w['Close'])
            hist = macd.iloc[-1, 2]
            
            # Beispielhafte Kaufbedingung (wie dein Script)
            if (price > df_w['sma30'].iloc[-1]) and (df_w['rsi'].iloc[-1] < max_rsi) and (hist > 0):
                move_val = price * (current_vola/100) * np.sqrt(7/365)
                results.append({
                    "Ticker": ticker,
                    "Preis": round(price, 2),
                    "RSI(7W)": round(df_w['rsi'].iloc[-1], 1),
                    "Vola%": round(current_vola, 1),
                    "IVR": round(ivr, 1),
                    "EM_7DTE": f"{round(price-move_val, 1)}-{round(price+move_val, 1)}",
                    "Earn_Days": days_to_earn
                })
        except:
            continue
    return pd.DataFrame(results)

# --- START KNOPF ---
if st.button("Scan starten"):
    df_results = run_scanner()
    if not df_results.empty:
        st.success(f"{len(df_results)} Aktien gefunden!")
        st.dataframe(df_results.sort_values(by="IVR", ascending=False), use_container_width=True)
    else:
        st.info("Keine Aktien gefunden, die alle Kriterien erfüllen.")
