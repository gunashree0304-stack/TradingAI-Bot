import gymnasium as gym
from gymnasium import spaces
import numpy as np

class TradingAIEnv(gym.Env):
    def __init__(self, data):
        super(TradingAIEnv, self).__init__()
        self.data = data
        self.current_step = 0
        self.balance = 1000.0
        self.shares_held = 0
        
        self.action_space = spaces.Discrete(3) # 0: Hold, 1: Buy, 2: Sell
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.balance = 1000.0
        self.shares_held = 0
        return self._get_obs(), {}

    def step(self, action):
        current_price = self.data[self.current_step]
        
        if action == 1 and self.balance >= current_price: # Buy
            self.shares_held += 1
            self.balance -= current_price
        elif action == 2 and self.shares_held > 0: # Sell
            self.shares_held -= 1
            self.balance += current_price

        self.current_step += 1
        terminated = self.current_step >= len(self.data) - 1
        
        obs = self._get_obs()
        reward = self.balance + (self.shares_held * current_price) - 1000.0
        
        info = {"balance": self.balance, "shares": self.shares_held}
        return obs, float(reward), terminated, False, info

    def _get_obs(self):
        if self.current_step < 5:
            return np.pad(self.data[:self.current_step+1], (4-self.current_step, 0), mode='edge')
        return self.data[self.current_step-4 : self.current_step+1].astype(np.float32)