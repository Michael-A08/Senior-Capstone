import yfinance as yf
import pandas as pd

def df_create(stocks):
    dfs = []
    features_to_normalize = [
            "MA_6", "MA_24", "MA_72",
            "MA_6_minus_24", "MA_24_minus_72",
            "Price_vs_MA_6", "Price_vs_MA_24",
            "Return_1h", "Return_6h", "Return_24h",
            "Volatility_6h", "Volatility_24h", "Volatility_6h_ZScore",
            "Momentum", "Mom6xVol6",
            "Return_6h_lag1", "Volatility_6h_lag1", "Close", 
            "Open", "High", "Low", "Volume"
        ]
    stock_num = 0
    for stock in stocks:
        df = yf.download(stock, start = "2023-12-28", end = "2024-12-24", interval = "1h") 
        df = df.xs(stock, axis=1, level="Ticker") 
        df = df.reset_index()
        df["Ticker"] = stock
        df["Ticker_ID"] = stock_num
        stock_num += 1
        df = Calculating(df)
        df.fillna(0, inplace = True)
        for feature in features_to_normalize:
            mean = df[feature].mean()
            std = df[feature].std()
            df[feature] = (df[feature] - mean) / std
        df["Datetime"] = pd.to_datetime(df["Datetime"]) 
        df["Datetime"] = df["Datetime"].astype("int64") // 10**9
        dfs.append(df)
    return pd.concat(dfs).reset_index(drop=True)

def Calculating(df): 
    df["MA_6"] = df["Close"].rolling(window = 6).mean() 
    df["MA_24"] = df["Close"].rolling(window = 24).mean()
    df["MA_72"] = df["Close"].rolling(window = 72).mean()

    df["MA_6_minus_24"] = df["MA_6"]-df["MA_24"] 
    df["MA_24_minus_72"] = df["MA_24"]-df["MA_72"]

    df["Price_vs_MA_6"] = df["Close"]-df["MA_6"]  
    df["Price_vs_MA_24"] = df["Close"]-df["MA_24"]

    df["Return_1h"] = df["Close"].pct_change() 
    df["Return_6h"] = df["Close"].pct_change(6)
    df["Return_24h"] = df["Close"].pct_change(24)

    df["Volatility_6h"] = df["Return_1h"].rolling(window = 6).std() 
    df["Volatility_24h"] = df["Return_1h"].rolling(window = 24).std()

    vol_mean = df["Volatility_6h"].rolling(window=24).mean()
    vol_std = df["Volatility_6h"].rolling(window=24).std()
    df["Volatility_6h_ZScore"] = (df["Volatility_6h"] - vol_mean) / vol_std


    df["Momentum"] = df["Close"]-df["Close"].shift(6) 

    df["Mom6xVol6"] = df["Return_6h"]*df["Volatility_6h"] 

    df["Return_6h_lag1"] = df["Return_6h"].shift(1)

    df["Volatility_6h_lag1"] = df["Volatility_6h"].shift(1)

    df["Future_Price"] = df["Close"].shift(-6) 

    df["Target"] = ((df["Future_Price"] - df["Close"]) > 0.002).astype(int) 

    df.dropna(inplace = True) 
    return df

def df_create_final(stocks):
    dfs = []
    features_to_normalize = [
            "MA_6", "MA_24", "MA_72",
            "MA_6_minus_24", "MA_24_minus_72",
            "Price_vs_MA_6", "Price_vs_MA_24",
            "Return_1h", "Return_6h", "Return_24h",
            "Volatility_6h", "Volatility_24h", "Volatility_6h_ZScore",
            "Momentum", "Mom6xVol6",
            "Return_6h_lag1", "Volatility_6h_lag1", "Close", 
            "Open", "High", "Low", "Volume"
        ]
    stock_num = 0
    for stock in stocks:
        df = yf.download(stock, start = "2025-06-2", end = "2025-12-25", interval = "1h") 
        df = df.xs(stock, axis=1, level="Ticker") 
        df = df.reset_index()
        df["Ticker"] = stock
        df["Ticker_ID"] = stock_num
        stock_num += 1
        df = Calculating(df)
        df.fillna(0, inplace = True)
        df["Close_Raw"] = df["Close"]
        for feature in features_to_normalize:
            mean = df[feature].expanding().mean()
            std = df[feature].expanding().std()
            df[feature] = (df[feature] - mean) / std
        df.fillna(0,inplace=True)
        df["Datetime"] = pd.to_datetime(df["Datetime"]) 
        df["Datetime"] = df["Datetime"].astype("int64") // 10**9
        dfs.append(df)
    return pd.concat(dfs).reset_index(drop=True)
