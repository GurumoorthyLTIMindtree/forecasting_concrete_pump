"""
Time series forecasting (example with ARIMA).
"""

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def forecast_series(series: pd.Series, steps: int = 10):
    model = ARIMA(series, order=(5,1,0))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return forecast
