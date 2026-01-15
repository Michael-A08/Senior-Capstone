# Machine Learning and Sentiment Analysis in Financial Markets

A senior capstone project exploring how integrating price-based features with news sentiment data can improve quantitative market modeling. 

## Project Overview

This project investigates whether incorporating multiple data sources is beneficial for modeling equity markets and reducing portfolio risk. The system combines technical indicators, machine-learning models trained per equity, and a sentiment analysis model trained on labeled financial news. Performance is evaluated through historical backtesting and risk-adjusted metrics. 

## Methodology

### Training
- Historical price data for AAPL, MSFT, GOOGL, AMZN, and NVDA was collected using yfinance over a one-year training period.
- Technical indicators were computed from price data, including moving averages, returns, momentum, and volatility.
- Financial news articles published during the training period were collected using finnhub to construct a sentiment analysis dataset.
- Each news article was manually labeled as either positive or negative.
- A separate machine-learning model was trained for each equity using the technical indicators.
- A sentiment analysis model was trained on the labeled financial news data.
### Testing
- Out-of-sample price data was collected for AAPL, MSFT, GOOGL, AMZN, and NVDA using yfinance for a testing period.
- Technical indicators were computed from price data, including moving averages, returns, momentum, and volatility.
- Financial news articles published during the testing period were collected using finnhub.
- Portfolio performance was evaluated under four comparative scenarios:
  - A model driven solely by price-based machine-learning predictions.
  - A model driven solely by sentiment-based predictions.
  - A combined model integrating both technical and sentiment-based signals.
  - A benchmark buy-and-hold strategy tracking the S&P 500.
- All strategies were evaluated using a simulated initial portfolio value of $50,000 and assessed using historical backtesting and risk-adjusted performance.

## Project Structure

Backtest/ 
- Code used to create the CSVs for backtesting and evaluate model performance.

CSV/ 
- CSVs used for the training of the sentiment analysis model.

Final_CSV/
- Processed CSVs used for backtesting.

ML_Training/
- Code for training price-based machine-learning models.

ML_Models/
- Saved trained machine-learning models.

Sentiment_Training/
- Code for gathering financial news articles and training the sentiment analysis model.

Sentiment_Models/
- Saved sentiment analysis model and vectorizer.

utils/
- Utility functions for calculating technical indicators and constructing training and testing dataframes.

Results/
- Saved performance summaries and equity curves.

## Results

Model performance was evaluated through historical backtesting and comparison against benchmark indices. Results are summarized using portfolio equity curves and risk-adjusted metrics. The goal of the evaluation was comparative analysis rather than optimization for live deployment. 

| Strategy        | Final Equity ($) | Sharpe Ratio | Max Drawdown (%) |
|-----------------|------------------|--------------|------------------|
| ML Only         | 56,100.92        | 3.24         | -2.0             |
| Sentiment Only  | 61,416.09        | 2.93         | -5.0             |
| Combined        | 57,111.53        | 3.46         | -2.0             |
| S&P 500         | 58,170.63        | 2.49         | -5.0             |

![Portfolio Equity Curves](Results/portfolio_equity_curves.png)

The results indicate that different data sources may be beneficial when performing quantitative market modeling. The combined approach achieved the strongest risk-adjusted performance. The sentiment-only approach led to the largest returns while incurring the most risk. This highlights the trade-off in quantitative modeling between returns and risk. 