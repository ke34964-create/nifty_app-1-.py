import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

INDICES = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK"}
LEVELS = [0.4, 1.0, 1.5, 2.0, 2.5]


@st.cache_data(ttl=60, show_spinner=False)
def load(symbol, interval, period):
    df = yf.Ticker(symbol).history(period=period, interval=interval)
    if df.empty:
        return df
    if interval.endswith("m"):  # adhoori candle hatao
        step = pd.Timedelta(minutes=int(interval[:-1]))
        df = df[df.index + step <= pd.Timestamp.now(tz=df.index.tz)]
    return df[["Open", "High", "Low", "Close"]].dropna()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fii_dii():
    """NSE se FII/DII (cash market, Rs crore). Fail hone par error uthata hai."""
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json",
                      "Referer": "https://www.nseindia.com/"})
    s.get("https://www.nseindia.com", timeout=10)
    r = s.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=10)
    r.raise_for_status()
    out = {}
    for row in r.json():
        key = "FII" if row["category"].upper().startswith("FII") else "DII"
        out[key] = float(str(row["netValue"]).replace(",", ""))
        out["date"] = row["date"]
    if "FII" not in out or "DII" not in out:
        raise ValueError("FII/DII data adhoora hai")
    return out


def rsi(close):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def atr(df):
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / 14, adjust=False).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def analyse(intra, daily, fii=None, dii=None):
    """Har factor +1 (tezi), -1 (mandi) ya 0. fii/dii None ho to gine nahi jaate."""
    c, d = intra["Close"], daily["Close"]
    sign = lambda x: 1 if x > 0 else -1 if x < 0 else 0
    r = rsi(c).iloc[-1]
    factors = {
        "Intraday trend (EMA 9 vs 21)": sign(ema(c, 9).iloc[-1] - ema(c, 21).iloc[-1]),
        "Bhaav vs EMA 50": sign(c.iloc[-1] - ema(c, 50).iloc[-1]),
        f"RSI ({r:.0f})": 1 if r > 55 else -1 if r < 45 else 0,
        "Daily trend (20 EMA)": sign(d.iloc[-1] - ema(d, 20).iloc[-1]),
    }
    if fii is not None:
        factors[f"FII net ({fii:,.0f} Cr)"] = 1 if fii > 500 else -1 if fii < -500 else 0
    if dii is not None:
        factors[f"DII net ({dii:,.0f} Cr)"] = 1 if dii > 500 else -1 if dii < -500 else 0
    score = sum(factors.values())
    need = max(3, round(len(factors) * 0.6))
    side = 1 if score >= need else -1 if score <= -need else 0
    return factors, score, side


def day_signals(df, atr_mult):
    """Aakhri din ke EMA 9/21 cross signals aur har ek ka nateeja."""
    c = df["Close"]
    above = ema(c, 9) > ema(c, 21)
    was = above.shift(fill_value=False).astype(bool)
    r, a = rsi(c), atr(df)
    day = df.index[-1].date()
    out = []
    for i in range(30, len(df)):
        t = df.index[i]
        if t.date() != day:
            continue
        if above.iloc[i] and not was.iloc[i] and r.iloc[i] > 50:
            side = 1
        elif was.iloc[i] and not above.iloc[i] and r.iloc[i] < 50:
            side = -1
        else:
            continue
        entry, risk = c.iloc[i], a.iloc[i] * atr_mult
        sl = entry - side * risk
        levels = [entry + side * risk * m for m in LEVELS]
        result = "Chalu / koi hit nahi"
        for bar in df.iloc[i + 1:].itertuples():
            # ek candle mein dono hon to SL pehle maana
            if (bar.Low <= sl) if side == 1 else (bar.High >= sl):
                result = "SL hit"
                break
            if (bar.High >= levels[1]) if side == 1 else (bar.Low <= levels[1]):
                result = "Lvl 2 hit"
                break
        out.append({"time": t, "side": side, "entry": entry, "sl": sl,
                    "levels": levels, "result": result})
    return out


def box_text(s):
    lines = [f"{'Buy' if s['side'] == 1 else 'Sell'} Observation @ {s['entry']:,.1f}",
             f"Ref SL @ {s['sl']:,.1f}"]
    lines += [f"Ref Lvl {n} @ {v:,.1f}" for n, v in enumerate(s["levels"], 1)]
    lines.append(f"Time - {s['time']:%I:%M %p}")
    return lines


def chart(df, signals):
    view = df[df.index.date == df.index[-1].date()]
    x = view.index.strftime("%H:%M")
    fig = go.Figure(go.Candlestick(x=x, open=view["Open"], high=view["High"],
                                   low=view["Low"], close=view["Close"]))
    for n, s in enumerate(signals):
        color = "#089981" if s["side"] == 1 else "#f23645"
        fig.add_scatter(
            x=[s["time"].strftime("%H:%M")], y=[s["entry"]], mode="markers",
            marker=dict(size=12, color=color,
                        symbol="triangle-up" if s["side"] == 1 else "triangle-down"),
            hovertext="<br>".join(box_text(s)), hoverinfo="text")
        if n >= len(signals) - 2:  # mobile par sirf aakhri 2 box
            fig.add_annotation(
                x=s["time"].strftime("%H:%M"), y=s["entry"],
                text="<br>".join(box_text(s)), align="left", bgcolor=color,
                font=dict(color="white", size=10), arrowcolor=color,
                ax=0, ay=90 if s["side"] == 1 else -90)
    fig.update_layout(height=550, showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis=dict(type="category", nticks=6, rangeslider_visible=False))
    return fig


def main():
    st.set_page_config(page_title="Nifty & Bank Nifty Signal")
    st.title("📈 Nifty, Bank Nifty & Stocks")

    interval = st.sidebar.selectbox("Timeframe", ["2m", "5m", "15m"], index=1)
    atr_mult = st.sidebar.slider("SL (ATR guna)", 0.5, 3.0, 1.5, 0.1)
    if st.sidebar.button("🔄 Refresh"):
        st.cache_data.clear()

    custom = st.sidebar.text_input("Aur stock (NSE naam)", "TRENT").strip().upper()
    symbols = dict(INDICES)
    if custom:
        symbols[custom] = custom + ".NS"

    fii = dii = None
    try:
        f = fetch_fii_dii()
        fii, dii = f["FII"], f["DII"]
        st.caption(f"FII/DII: NSE, tareekh {f['date']}")
    except Exception:
        st.warning("NSE se FII/DII data nahi mila. Neeche khud bhariye.")
        if st.checkbox("FII/DII khud bharna hai"):
            fii = st.number_input("FII net (Rs Cr)", value=0.0, step=100.0)
            dii = st.number_input("DII net (Rs Cr)", value=0.0, step=100.0)

    for tab, (name, symbol) in zip(st.tabs(list(symbols)), symbols.items()):
        with tab:
            try:
                intra = load(symbol, interval, "30d")
                daily = load(symbol, "1d", "1y")
            except Exception as e:
                st.error(f"Data nahi mila: {e}")
                continue
            if len(intra) < 60 or len(daily) < 30:
                st.error("Kaafi data nahi mila.")
                continue
            factors, score, side = analyse(intra, daily, fii, dii)
            price = intra["Close"].iloc[-1]
            st.metric(name, f"{price:,.2f}")
            st.caption(f"Candle: {intra.index[-1]:%d %b %Y, %H:%M}. Data late ho sakta hai.")
            signals = day_signals(intra, atr_mult)
            st.plotly_chart(chart(intra, signals), key=f"chart_{symbol}")
            if signals:
                last = signals[-1]
                (st.success if last["side"] == 1 else st.error)("  \n".join(box_text(last)))
                st.caption(f"Is signal ka haal: {last['result']}")
                st.dataframe(pd.DataFrame(
                    [{"Time": g["time"].strftime("%H:%M"),
                      "Signal": "Buy" if g["side"] == 1 else "Sell",
                      "Entry": round(g["entry"], 1), "SL": round(g["sl"], 1),
                      "Nateeja": g["result"]} for g in signals]), hide_index=True)
            else:
                st.info("Is din abhi koi signal nahi.")
            trend = {1: "Tezi", -1: "Mandi", 0: "Saaf nahi"}[side]
            st.subheader(f"Market ka rukh: {trend} (score {score})")
            icon = {1: "🟢 Tezi", -1: "🔴 Mandi", 0: "⚪ Neutral"}
            st.dataframe(pd.DataFrame({"Factor": list(factors),
                                       "Raay": [icon[v] for v in factors.values()]}),
                         hide_index=True)

    st.caption("Score probability nahi hai. Yeh logic backtest nahi hua. Investment salah nahi.")


if __name__ == "__main__":
    main()
