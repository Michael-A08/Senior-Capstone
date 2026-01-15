from utils.Calc import df_create
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

stocks = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"
]

df = df_create(stocks)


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

unique_ids = df["Ticker_ID"].unique()

for ticker_id in unique_ids:
    stock_df = df[df["Ticker_ID"] == ticker_id]
    X = stock_df[features]
    Y = stock_df["Target"]
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, shuffle=False)
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=30,
        random_state=62,
        class_weight="balanced"
    )
    
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    confidence = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(Y_test, Y_pred)
    print(f"Ticker_ID {ticker_id} → Accuracy: {acc:.3f}")
    model_filename = f"ML_Models/Model_{stock_df['Ticker'].iloc[0]}.pkl"
    joblib.dump(model, model_filename)