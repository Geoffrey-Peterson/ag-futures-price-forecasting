Agricultural Futures Price Forecasting

This project analyzes and forecasts agricultural futures returns and volatility using historical futures price data and macroeconomic indicators.

The primary focus is on corn and soybean futures markets, with extensions to other agricultural commodities as the project develops.

Research Question

Can lagged futures prices, interest rates, inflation, and volatility measures improve short-term forecasts of corn and soybean futures returns?

Objectives
Collect and clean agricultural futures price data.
Construct return and volatility measures.
Incorporate macroeconomic variables such as interest rates and inflation.
Compare traditional time-series models with machine learning approaches.
Evaluate forecasting performance using out-of-sample tests.
Data Sources
Futures Prices
Corn futures
Soybean futures
Wheat futures (optional extension)

Data will be obtained from publicly available financial data sources.

Macroeconomic Variables
Federal Funds Rate
Consumer Price Index (CPI)
Treasury yields
Market volatility indicators

Data will be obtained from FRED (Federal Reserve Economic Data) and other public sources.

Methods
Feature Engineering
Log returns
Rolling volatility
Lagged returns
Moving averages
Volatility indicators
Forecasting Models
ARIMA models
Random Forest Regression
GARCH volatility models
Evaluation Metrics
Mean Squared Error (MSE)
Root Mean Squared Error (RMSE)
Mean Absolute Error (MAE)
Out-of-sample forecasting accuracy
Repository Structure
ag-futures-price-forecasting/
│
├── data/
│   └── raw/
│
├── notebooks/
│
├── outputs/
│   ├── figures/
│   └── tables/
│
├── src/
│   ├── data_pull.py
│   ├── features.py
│   └── models.py
│
├── README.md
└── requirements.txt
Relevance

This project is designed to demonstrate quantitative finance, econometrics, forecasting, and data science skills relevant to:

Economic research
Commodity market analysis
Risk management
Futures and derivatives trading
Quantitative analyst roles
Current Status

Project setup complete. Data collection and feature engineering are in progress.
