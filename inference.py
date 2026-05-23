import os
import json
import time
import pandas as pd
import numpy as np
import yfinance as yf
from openai import OpenAI
from env import TradingAIEnv  # Ensure your environment file is named env.py

# Configuration from Environment Variables
HF_TOKEN = os.getenv("HF_TOKEN")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "meta-llama/Meta-Llama-3-8B-Instruct")

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

def prepare_data(ticker="AAPL"):
    """Fetches stock data and cleans it for the environment."""
    print(f"Fetching data for {ticker}...")
    # Using a 1-month period to ensure enough data for the simulation
    df = yf.download(ticker, period="1mo", interval="1d")
    
    if isinstance(df.columns, pd.MultiIndex):
        data = df['Close'][ticker].values.astype(np.float32)
    else:
        data = df['Close'].values.astype(np.float32)
    
    return data[~np.isnan(data)]

def run_inference():
    prices = prepare_data()
    if len(prices) < 5:
        print("Error: Not enough data points fetched.")
        return

    env = TradingAIEnv(data=prices)
    obs, info = env.reset()
    
    print("[START]")
    
    terminated = False
    while not terminated:
        # 1. Create the prompt for the LLM
        prompt = f"Price History: {obs.tolist()}. Choose Action (0:Hold, 1:Buy, 2:Sell). Reply with only the number."
        
        try:
            # 2. Get decision from the AI
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1
            )
            action_text = response.choices[0].message.content.strip()
            action = int(action_text) if action_text in ["0", "1", "2"] else 0
        except Exception:
            action = 0 # Fallback to Hold on error
            
        # 3. Apply action to the environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        # 4. Convert NumPy values to standard floats for JSON
        log = {
            "action": int(action), 
            "reward": round(float(reward), 4), 
            "balance": round(float(info["balance"]), 2),
            "shares": int(info["shares"])
        }
        
        # 5. Output the result
        print(f"[STEP]{json.dumps(log)}")
        
        # 6. Added delay to prevent API rate limiting (Hugging Face safety)
        time.sleep(1)
        
        if terminated: 
            break

    print("[END]")

if __name__ == "__main__":
    if not HF_TOKEN:
        print("ERROR: Please set your HF_TOKEN environment variable.")
    else:
        run_inference()