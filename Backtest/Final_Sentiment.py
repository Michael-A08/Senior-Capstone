import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import utils.keys

API_KEY = utils.keys.API_KEY
SYMBOL = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"
]
base_url = "https://finnhub.io/api/v1/company-news"

all_news = [] 

for symbol in SYMBOL:
    start_date = datetime(2025, 6, 2)
    end_date = datetime(2025, 12, 25)
    while start_date < end_date: 
        time.sleep(1)
        from_str = start_date.strftime("%Y-%m-%d") 
        to_str = (start_date + timedelta(days=7)).strftime("%Y-%m-%d") 

        url = f"{base_url}?symbol={symbol}&from={from_str}&to={to_str}&token={API_KEY}"
        response = requests.get(url) 
        if response.status_code == 200:
            for item in response.json():
                item["Ticker"] = symbol
                all_news.append(item)

        start_date += timedelta(days=7) 


df = pd.DataFrame(all_news) 
df = df[["Ticker", "datetime", "headline", "summary"]] 
df.to_csv("final_news.csv", index=False) 