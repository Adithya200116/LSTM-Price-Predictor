# rl_env.py
"""
Trading environment for RL training.

- Prefers gymnasium (maintained) but falls back to gym.
- Ensures action/observation spaces are created from the same 'gym' module imported,
  preventing gym vs gymnasium type mismatches (important for stable-baselines3).
- Reset/step are compatible with gymnasium and gym.
"""

# Prefer gymnasium if available
try:
    import gymnasium as gym
    USING_GYMNASIUM = True
except Exception:
    import gym
    USING_GYMNASIUM = False

import numpy as np

# IMPORTANT: use spaces from the imported gym/gymnasium module
spaces = gym.spaces

class TradingEnv(gym.Env):
    """
    Simple trading environment:
      - Observations: window of features (window_size x n_features)
      - Actions: Discrete(3) -> 0: Sell, 1: Hold, 2: Buy
      - Reward: change in net worth after action

    Notes:
      - This is a pedagogical environment, not a production backtester.
      - Prices and features should be aligned arrays passed into the constructor.
    """

    metadata = {"render.modes": ["human"]}

    def __init__(self, df_features, prices, window_size=60, initial_balance=10000.0, transaction_cost_pct=0.001):
        """
        Args:
            df_features: numpy array or list-like of shape (n_rows, n_features)
            prices: array-like of length n_rows with price for each row (Close prices)
            window_size: number of past rows returned in observation
            initial_balance: starting cash
            transaction_cost_pct: proportion fee per trade (e.g., 0.001 = 0.1%)
        """
        super().__init__()

        # convert to numpy for speed/sanity
        self.df = np.asarray(df_features, dtype=np.float32)
        if self.df.ndim != 2:
            raise ValueError("df_features must be 2D (n_rows, n_features).")
        self.prices = np.asarray(prices, dtype=np.float32)
        if len(self.prices) != len(self.df):
            raise ValueError("prices length must equal number of rows in df_features.")

        self.window = int(window_size)
        if self.window <= 0:
            raise ValueError("window_size must be positive integer.")

        self.initial_balance = float(initial_balance)
        self.transaction_cost = float(transaction_cost_pct)
        self._max_step = len(self.df) - 1  # last valid index

        # Observation: window x n_features (float)
        obs_shape = (self.window, self.df.shape[1])
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)

        # Action: Discrete(3) => Sell, Hold, Buy
        # Using spaces from the gym/gymnasium module imported above ensures compatibility with SB3
        self.action_space = spaces.Discrete(3)

        # initialize state
        self.reset()

    def reset(self, *, seed=None, options=None):
        """
        Reset environment to start state.

        For gymnasium: signature reset(self, *, seed=None, options=None) -> obs, info
        For classic gym: signature reset(self) -> obs
        """
        # seed is ignored here but preserved in signature for compatibility
        self.current_step = self.window
        self.balance = float(self.initial_balance)
        self.shares_held = 0
        self.net_worth = float(self.initial_balance)
        self.max_net_worth = float(self.initial_balance)
        self.trades = []

        obs = self._get_obs()
        if USING_GYMNASIUM:
            return obs, {}
        else:
            return obs

    def _get_obs(self):
        """Return observation of shape (window, n_features)"""
        start = self.current_step - self.window
        return self.df[start:self.current_step].astype(np.float32)

    def step(self, action):
        """
        Execute one time step within the environment.

        For gymnasium: return obs, reward, terminated, truncated, info
        For gym: return obs, reward, done, info
        """
        # ensure action is int
        action = int(action)

        price = float(self.prices[self.current_step])
        prev_net_worth = float(self.net_worth)

        # Execute action
        # Buy -> action == 2 (buy 1 share)
        # Sell -> action == 0 (sell 1 share)
        if action == 2:  # buy 1 share
            cost = price * (1.0 + self.transaction_cost)
            if self.balance >= cost:
                self.balance -= cost
                self.shares_held += 1
                self.trades.append(("buy", self.current_step, price))
        elif action == 0:  # sell 1 share
            if self.shares_held > 0:
                proceeds = price * (1.0 - self.transaction_cost)
                self.balance += proceeds
                self.shares_held -= 1
                self.trades.append(("sell", self.current_step, price))
        # action == 1 => hold (no-op)

        # advance step
        self.current_step += 1

        # compute net worth using next-step price if available, else use last price
        if self.current_step > self._max_step:
            # reached beyond end; use last price for final net worth and mark done
            current_price = float(self.prices[self._max_step])
            self.net_worth = self.balance + self.shares_held * current_price
            done = True
        else:
            current_price = float(self.prices[self.current_step])
            self.net_worth = self.balance + self.shares_held * current_price
            done = False

        # reward: change in net worth
        reward = float(self.net_worth - prev_net_worth)
        self.max_net_worth = max(self.max_net_worth, self.net_worth)

        info = {
            "net_worth": float(self.net_worth),
            "balance": float(self.balance),
            "shares_held": int(self.shares_held),
            "current_step": int(self.current_step)
        }

        obs = self._get_obs()

        if USING_GYMNASIUM:
            # gymnasium expects terminated, truncated booleans separately.
            # We don't apply truncation logic here (no time limit), so truncated=False.
            terminated = done
            truncated = False
            return obs, reward, terminated, truncated, info
        else:
            # classic gym API
            return obs, reward, done, info

    def render(self, mode="human"):
        print(f"Step: {self.current_step} | Net worth: {self.net_worth:.2f} | Balance: {self.balance:.2f} | Shares: {self.shares_held}")

    def close(self):
        # nothing special to close in this simple env, but provided for completeness
        pass
