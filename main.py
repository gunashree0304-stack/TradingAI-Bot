from environment import OpenEnvTrading
from data_utils import get_clean_data
import matplotlib.pyplot as plt

def run_simulation(ticker="AAPL"):
    # 1. Setup
    data = get_clean_data(ticker)
    env = OpenEnvTrading(data)
    obs = env.reset()
    
    portfolio_history = []
    done = False
    
    print("Running simulation...")
    
    # 2. Loop
    while not done:
        # Simple Logic: Buy if RSI is low, Sell if RSI is high
        rsi_val = obs[1] * 100
        if rsi_val < 30:
            action = 1 # Buy
        elif rsi_val > 70:
            action = 2 # Sell
        else:
            action = 0 # Hold
            
        obs, reward, done, info = env.step(action)
        
        # Track portfolio value
        curr_price = float(data.iloc[env.current_step]['Close'])
        total_value = env.balance + (env.shares_held * curr_price)
        portfolio_history.append(total_value)

    # 3. Plotting
    print(f"Final Value: ${portfolio_history[-1]:.2f}")
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio_history, color='blue', label='Portfolio Value')
    plt.title(f"Real-World Trading Environment: {ticker}")
    plt.ylabel("USD ($)")
    plt.xlabel("Trading Days")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    run_simulation("NVDA")