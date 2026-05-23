import yfinance as yf
import pandas as pd

def get_clean_data(ticker, period="2y", interval="1d"):
    """Fetches data and calculates indicators manually to avoid library errors."""
    print(f"Downloading data for {ticker}...")
    df = yf.download(ticker, period=period, interval=interval)
    
    # Ensure data is 1D by squeezing if necessary
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # 1. Manual RSI Calculation
    window = 14
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 2. Manual Moving Average (SMA)
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    
    # 3. Clean up NaNs from calculations
    df = df.dropna()
    return df