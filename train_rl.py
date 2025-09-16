# train_rl.py
"""
Train RL agent (PPO) using the prepared features and LSTM predictions.
This version:
- loads LSTM model safely (tries .keras then .h5, compile=False)
- supports gymnasium or gym
- uses a small default TOTAL_TIMESTEPS for quick tests; increase for real runs
"""

import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

# Import TradingEnv from your rl_env.py (it will import gym/gymnasium depending on the earlier edit)
from rl_env import TradingEnv

# reuse utils for feature building
from utils import (
    fetch_stock,
    fetch_tweets_query,
    sentiment_vader_per_tweet,
    add_technical_indicators,
    merge_price_and_sentiment,
    load_scalers
)

# SETTINGS (tweak)
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-09-01"
SEQ_LEN = 60
# small default for quick testing — raise to 200_000+ for real training
TOTAL_TIMESTEPS = 20_000
MODEL_FOLDER = "models"
os.makedirs(MODEL_FOLDER, exist_ok=True)

LSTM_CANDIDATES = [
    os.path.join(MODEL_FOLDER, "lstm_model.keras"),
    os.path.join(MODEL_FOLDER, "lstm_best.keras"),
    os.path.join(MODEL_FOLDER, "lstm_model.h5"),
    os.path.join(MODEL_FOLDER, "lstm_best.h5"),
]

def load_lstm_model_safe():
    """Try to load a saved LSTM model (native .keras preferred). Use compile=False."""
    for p in LSTM_CANDIDATES:
        if os.path.exists(p):
            print("Loading LSTM model from:", p)
            model = load_model(p, compile=False)
            return model
    raise FileNotFoundError("No LSTM model found. Train LSTM first (python train_lstm.py) to create models/lstm_model.keras")

def prepare_env_features():
    """
    Recreate features same as train_lstm.py, compute LSTM predictions and append as a feature.
    Returns:
        scaled_rl: numpy array shape (n_rows, n_features_rl)
        prices: np.array of Close prices aligned with rows.
    """
    # 1) fetch price and sentiment (tweet scraping optional)
    price = fetch_stock(TICKER, START, END)
    try:
        tweets = fetch_tweets_query(TICKER, START, END, max_tweets=2000)
        sentiment_daily = sentiment_vader_per_tweet(tweets)
    except Exception as e:
        print("Tweets not available:", e)
        sentiment_daily = pd.DataFrame(columns=["Date","tweet_sentiment"])

    # 2) merge and indicators
    df = merge_price_and_sentiment(price, sentiment_daily)
    df = add_technical_indicators(df)
    df = df.sort_values("Date").reset_index(drop=True)

    # 3) load LSTM and its scaler (scaler_x)
    # We saved scaler_x.joblib in train_lstm.py (if you used the provided pipeline)
    scaler_path = os.path.join(MODEL_FOLDER, "scaler_x.joblib")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train_lstm.py first.")
    scaler_x = joblib.load(scaler_path)

    lstm = load_lstm_model_safe()

    # 4) Prepare features (same base features)
    base_features = ["Close","Volume","rsi_14","sma_20","sma_50","tweet_sentiment"]
    for f in base_features:
        if f not in df.columns:
            df[f] = 0.0
    df[base_features] = df[base_features].apply(pd.to_numeric, errors="coerce").ffill().bfill().fillna(0.0)

    # 5) compute scaled X for LSTM predictions
    X_scaled_all = scaler_x.transform(df[base_features].values)

    # build sequences for LSTM prediction
    X_seq = []
    for i in range(SEQ_LEN, len(X_scaled_all)):
        X_seq.append(X_scaled_all[i-SEQ_LEN:i])
    X_seq = np.array(X_seq)
    if X_seq.size == 0:
        raise RuntimeError("Not enough data to build LSTM sequences. Reduce SEQ_LEN or increase range.")

    # 6) predict next-close (LSTM returns predicted next-return if trained that way).
    # If your LSTM expects to predict returns, adapt accordingly. Here we assume it outputs the same target used in training.
    preds = lstm.predict(X_seq, verbose=0).flatten()

    # 7) align predictions back to full df length: pad first SEQ_LEN values (we'll bfill)
    preds_full = np.concatenate([np.full(SEQ_LEN, np.nan), preds])
    df["lstm_pred"] = preds_full
    # fill NaNs sensibly
    df["lstm_pred"] = df["lstm_pred"].bfill().ffill().fillna(0.0)

    # 8) Build final RL feature set by appending lstm_pred to base_features
    rl_features = base_features + ["lstm_pred"]
    from sklearn.preprocessing import MinMaxScaler
    scaler_rl = MinMaxScaler()
    scaled_rl = scaler_rl.fit_transform(df[rl_features].values)

    prices = pd.to_numeric(df["Close"], errors="coerce").ffill().bfill().fillna(0.0).values

    return scaled_rl, prices

def main():
    scaled_feats, prices = prepare_env_features()

    # environment factory
    def make_env():
        return TradingEnv(scaled_feats, prices, window_size=SEQ_LEN, initial_balance=10000)

    # Wrap in DummyVecEnv
    env = DummyVecEnv([make_env])

    # Create a PPO agent
    model = PPO("MlpPolicy", env, verbose=1)

    print(f"Starting RL training for {TOTAL_TIMESTEPS} timesteps (adjust TOTAL_TIMESTEPS upward for real training)...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    save_path = os.path.join(MODEL_FOLDER, "ppo_trader")
    model.save(save_path)
    print("Saved RL model to:", save_path)

if __name__ == "__main__":
    main()
