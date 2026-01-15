from utils.Calc import df_create_final

stocks = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"
]

df = df_create_final(stocks)

df.to_csv("final_data.csv", index=False)