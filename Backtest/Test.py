import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import yfinance as yf

def sharpe_func(equity, periods_per_year = 252*6.5, risk_free = 0.0):
    equity = np.array(equity, dtype=float)
    returns = equity[1:] / equity[:-1] - 1.0
    excess = returns - risk_free
    stdev = excess.std(ddof=1)
    sharpe = (excess.mean() / stdev) * np.sqrt(periods_per_year)
    return float(sharpe)

def max_drawdown(equity):
    equity = np.array(equity, dtype=float)
    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    return float(round(drawdowns.min(), 2) * 100)

df_data = pd.read_csv("Final_CSV/final_data.csv")
df_sent = pd.read_csv("Final_CSV/final_news.csv")
df_data["DT"] = pd.to_datetime(df_data["Datetime"], unit="s", errors="coerce")
df_sent["DT"] = pd.to_datetime(df_sent["datetime"], unit="s", errors="coerce")
df_sp = yf.download("^GSPC", start = "2025-06-2", end = "2025-12-25", interval = "1h") 

features = [
    "MA_6", "MA_24", "MA_72",
    "MA_6_minus_24", "MA_24_minus_72",
    "Price_vs_MA_6", "Price_vs_MA_24",
    "Momentum", "Mom6xVol6",
    "Return_1h", "Return_6h",
    "Return_24h", "Return_6h_lag1",
    "Volatility_6h", "Volatility_24h",
    "Volatility_6h_lag1", "Volatility_6h_ZScore"
]

CASH = 10_000
THRESHOLD = 0.6
results_ml = {}
for ticker in df_data["Ticker"].unique():
    ml_model = joblib.load(f"ML_Models/Model_{ticker}.pkl")
    df = df_data[df_data["Ticker"] == ticker].sort_values("DT").reset_index(drop=True)
    cash = float(CASH)
    shares = 0.0
    equity = []
    for i in range(len(df) - 1):
        next_price = df.loc[i + 1, "Close_Raw"]
        X = df.loc[[i], features]
        ml_prob = ml_model.predict_proba(X)[0,1]
        if ml_prob > THRESHOLD:
            signal = 1
        else:
            signal = 0
        if signal == 1 and shares == 0:
            shares = cash / next_price
            cash = 0
        elif signal == 0 and shares > 0:
            cash = shares * next_price
            shares = 0
        equity.append(cash + shares * next_price)
        results_ml[ticker] = {"final": float(equity[-1]),
                              "equity": equity}

results_sent = {}
sent_model = joblib.load("Sentiment_Models/sentiment_model.pkl")
vect_model = joblib.load("Sentiment_Models/tfidf_vectorizer.pkl")
WINDOW = pd.Timedelta(days=2)
for ticker in df_data["Ticker"].unique():
    df = df_data[df_data["Ticker"] == ticker].sort_values("DT").reset_index(drop=True)
    df_sent_temp = df_sent[df_sent["Ticker"] == ticker].sort_values("DT").reset_index(drop=True)
    cash = float(CASH)
    shares = 0.0
    equity = []
    for i in range(len(df) - 1):
        next_price = df.loc[i + 1, "Close_Raw"]
        bar_time = df.loc[i, "DT"]
        window_start = bar_time - WINDOW
        recent_news = df_sent_temp[
            (df_sent_temp["DT"] > window_start) &
            (df_sent_temp["DT"] <= bar_time)
        ]
        if recent_news.empty:
            sent_prob = 0.5
        else:
            texts = (
                recent_news["headline"].fillna("") + ". " +
                recent_news["summary"].fillna("")
            ).tolist()
            X_text = vect_model.transform(texts)
            probs = sent_model.predict_proba(X_text)[:,1]
            sent_prob = float(probs.mean())
        if sent_prob > THRESHOLD:
            signal = 1
        else:
            signal = 0
        if signal == 1 and shares == 0:
            shares = cash / next_price
            cash = 0
        elif signal == 0 and shares > 0:
            cash = shares * next_price
            shares = 0
        equity.append(cash + shares * next_price)
        results_sent[ticker] = {"final": float(equity[-1]),
                              "equity": equity}

results_combined = {}
ML_WEIGHT = 0.5
for ticker in df_data["Ticker"].unique():
    ml_model = joblib.load(f"ML_Models/Model_{ticker}.pkl")
    df = df_data[df_data["Ticker"] == ticker].sort_values("DT").reset_index(drop=True)
    df_sent_temp = df_sent[df_sent["Ticker"] == ticker].sort_values("DT").reset_index(drop=True)
    cash = float(CASH)
    shares = 0.0
    equity = []
    for i in range(len(df) - 1):
        next_price = float(df.loc[i + 1, "Close_Raw"])
        X = df.loc[[i], features]
        ml_prob = ml_model.predict_proba(X)[0,1]
        bar_time = df.loc[i, "DT"]
        window_start = bar_time - WINDOW
        recent_news = df_sent_temp[
            (df_sent_temp["DT"] > window_start) &
            (df_sent_temp["DT"] <= bar_time)
        ]
        if recent_news.empty:
            sent_prob = 0.5
        else:
            texts = (
                recent_news["headline"].fillna("") + ". " +
                recent_news["summary"].fillna("")
            ).tolist()
            X_text = vect_model.transform(texts)
            probs = sent_model.predict_proba(X_text)[:,1]
            sent_prob = float(probs.mean())
        combined_prob = ML_WEIGHT * float(ml_prob) + (1-ML_WEIGHT) * sent_prob
        if combined_prob > THRESHOLD:
            signal = 1
        else:
            signal = 0
        if signal == 1 and shares == 0.0:
            shares = cash / next_price
            cash = 0
        elif signal == 0 and shares > 0.0:
            cash = shares * next_price
            shares = 0
        equity.append(cash + shares * next_price)
        results_combined[ticker] = {"final": float(equity[-1]),
                              "equity": equity}

total_ml = sum(values["final"] for values in results_ml.values())
total_sent = sum(values["final"] for values in results_sent.values())
total_combined = sum(values["final"] for values in results_combined.values())

print("ML")
print("$" + str(round(total_ml - 50000, 2)) + " increase")
print(str(round((total_ml/(CASH*5)-1)*100, 2)) + "%" + " increase")
ml_portfolio_equity = []
for i in range(len(results_ml["AAPL"]["equity"])):
    total = 0.0
    for ticker in results_ml:
        total += results_ml[ticker]["equity"][i]
    ml_portfolio_equity.append(total)
sharpe = sharpe_func(ml_portfolio_equity)
print("ML Portfolio Sharpe: " + str(round(sharpe, 3)))
mdd = max_drawdown(ml_portfolio_equity)
print("ML Max Drawdown: " + str(mdd) + "%")

print("Sentiment")
print("$" + str(round(total_sent - 50000, 2)) + " increase")
print(str(round((total_sent/(CASH*5)-1)*100, 2)) + "%" + " increase")
sent_portfolio_equity = []
for i in range(len(results_sent["AAPL"]["equity"])):
    total = 0.0
    for ticker in results_sent:
        total += results_sent[ticker]["equity"][i]
    sent_portfolio_equity.append(total)
sharpe = sharpe_func(sent_portfolio_equity)
print("Sentiment Portfolio Sharpe: " + str(round(sharpe, 3)))
mdd = max_drawdown(sent_portfolio_equity)
print("Sentiment Max Drawdown: " + str(mdd) + "%")

print("Combined")
print("$" + str(round(total_combined - 50000, 2)) + " increase")
print(str(round((total_combined/(CASH*5)-1)*100, 2)) + "%" + " increase")
combined_portfolio_equity = []
for i in range(len(results_combined["AAPL"]["equity"])):
    total = 0.0
    for ticker in results_combined:
        total += results_combined[ticker]["equity"][i]
    combined_portfolio_equity.append(total)
sharpe = sharpe_func(combined_portfolio_equity)
print("Combined Portfolio Sharpe: " + str(round(sharpe, 3)))
mdd = max_drawdown(combined_portfolio_equity)
print("Combined Max Drawdown: " + str(mdd) + "%")

n = len(ml_portfolio_equity)
print("S&P 500")
print("$" + str(float(round(((df_sp["Close"].iloc[n-1].item() / df_sp["Close"].iloc[0].item()) * 50000) - 50000, 2))) + " increase")
print("%" + str(float(round(((df_sp["Close"].iloc[n-1].item() / df_sp["Close"].iloc[0].item()) - 1) * 100, 2))) + " increase")
sp_equity = []
for closes in range(n):
    sp_equity.append(df_sp["Close"].iloc[closes] * 50000 / df_sp["Close"].iloc[0])
sharpe = sharpe_func(sp_equity)
print("S&P 500 Sharpe: " + str(round(sharpe, 3)))
mdd = max_drawdown(sp_equity)
print("S&P 500 Max Drawdown: " + str(mdd) + "%")

metrics = [
    {"Strategy": "ML Only", "Final Equity ($)": round(ml_portfolio_equity[-1], 2), "Sharpe": round(sharpe_func(ml_portfolio_equity), 2), "Max Drawdown (%)": max_drawdown(ml_portfolio_equity)},
    {"Strategy": "Sentiment Only", "Final Equity ($)": round(sent_portfolio_equity[-1], 2), "Sharpe": round(sharpe_func(sent_portfolio_equity), 2), "Max Drawdown (%)": max_drawdown(sent_portfolio_equity)},
    {"Strategy": "Combined", "Final Equity ($)": round(combined_portfolio_equity[-1], 2), "Sharpe": round(sharpe_func(combined_portfolio_equity), 2), "Max Drawdown (%)": max_drawdown(combined_portfolio_equity)},
    {"Strategy": "S&P 500", "Final Equity ($)": round(float(sp_equity[-1].item()), 2), "Sharpe": round(sharpe_func(sp_equity), 2), "Max Drawdown (%)": max_drawdown(sp_equity)},
]
pd.DataFrame(metrics).to_csv("Results/performance_summary.csv", index=False)

x = range(n)
plt.figure(figsize=(12, 6))
plt.plot(x, ml_portfolio_equity, label="ML Only")
plt.plot(x, sent_portfolio_equity, label="Sentiment Only")
plt.plot(x, combined_portfolio_equity, label="ML and Sentiment")
plt.plot(x, sp_equity[:len(x)], label="S&P 500")
plt.title("Portfolio Equity Curves")
plt.xlabel("Time (Hours)")
plt.ylabel("Portfolio Value ($)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Results/portfolio_equity_curves.png", dpi=300, bbox_inches="tight")