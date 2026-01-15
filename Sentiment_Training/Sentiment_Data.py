import requests
import pandas as pd
from datetime import datetime, timedelta
import utils.keys

API_KEY = utils.keys.API_KEY
SYMBOL = "MSFT"
base_url = "https://finnhub.io/api/v1/company-news"

start_date = datetime(2025, 1, 1)
end_date = datetime(2025, 6, 1)

all_news = [] 

while start_date < end_date: 
    from_str = start_date.strftime("%Y-%m-%d") 
    to_str = (start_date + timedelta(days=7)).strftime("%Y-%m-%d") 

    url = f"{base_url}?symbol={SYMBOL}&from={from_str}&to={to_str}&token={API_KEY}"
    response = requests.get(url) 
    if response.status_code == 200:
        all_news += response.json() 

    start_date += timedelta(days=7) 


df = pd.DataFrame(all_news) 
df = df[["datetime", "headline", "summary"]] 
df.to_csv("CSV/msft_news.csv", index=False) 
print("Saved", len(df), "headlines.")
