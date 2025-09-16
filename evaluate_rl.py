# evaluate_rl.py
"""
Evaluate a saved PPO agent on the TradingEnv.

This script:
- Loads the PPO agent saved by stable-baselines3 (models/ppo_trader.zip)
- Recreates features and prices (same as train_rl.prepare_env_features)
- Creates a single TradingEnv (not vectorized) and steps through it using the agent's deterministic policy
- Handles gym vs gymnasium API differences (reset/step signatures) and unwraps obs tuples before calling model.predict()
"""

import os
import joblib
import numpy as np
from stable_baselines3 import PPO
from rl_env import TradingEnv
from utils import fetch_stock, fetch_tweets_query, sentiment_vader_per_tweet, add_technical_indicators, merge_price_and_sentiment

MODEL_FOLDER = "models"
PPO_MODEL = os.path.join(MODEL_FOLDER, "ppo_trader.zip")  # or ppo_trader.zip

# Settings used to prepare features (must match how train_rl prepared them)
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-09-01"
SEQ_LEN = 60

def prepare_env_features_quick():
    """Recreate scaled RL features and prices the same way train_rl.py did."""
    # This replicates the feature-prep in train_rl.py
    price = fetch_stock(TICKER, START, END)
    try:
        tweets = fetch_tweets_query(TICKER, START, END, max_tweets=2000)
        sentiment_daily = sentiment_vader_per_tweet(tweets)
    except Exception:
        sentiment_daily = None

    df = merge_price_and_sentiment(price, sentiment_daily)
    df = add_technical_indicators(df)
    df = df.sort_values("Date").reset_index(drop=True)

    base_features = ["Close","Volume","rsi_14","sma_20","sma_50","tweet_sentiment"]
    for f in base_features:
        if f not in df.columns:
            df[f] = 0.0
    df[base_features] = df[base_features].apply(lambda x: x.astype(float)).ffill().bfill().fillna(0.0)

    # load scaler_x saved by train_lstm.py (used when computing LSTM pred feature)
    scaler_path = os.path.join(MODEL_FOLDER, "scaler_x.joblib")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError("scaler_x.joblib not found. Run train_lstm.py first.")
    scaler_x = joblib.load(scaler_path)

    # load trained LSTM (we used this to compute lstm_pred in train_rl)
    # try a few names (prefer .keras)
    from tensorflow.keras.models import load_model
    lstm_candidates = [
        os.path.join(MODEL_FOLDER, "lstm_model.keras"),
        os.path.join(MODEL_FOLDER, "lstm_best.keras"),
        os.path.join(MODEL_FOLDER, "lstm_model.h5"),
        os.path.join(MODEL_FOLDER, "lstm_best.h5"),
    ]
    model_lstm = None
    for p in lstm_candidates:
        if os.path.exists(p):
            model_lstm = load_model(p, compile=False)
            break
    if model_lstm is None:
        raise FileNotFoundError("No LSTM model found. Run train_lstm.py to create models/lstm_model.keras")

    # prepare X for LSTM and predict (same logic used in train_rl.py)
    X_scaled_all = scaler_x.transform(df[base_features].values)
    X_seq = []
    for i in range(SEQ_LEN, len(X_scaled_all)):
        X_seq.append(X_scaled_all[i-SEQ_LEN:i])
    X_seq = np.array(X_seq)
    preds = model_lstm.predict(X_seq, verbose=0).flatten() if X_seq.size else np.array([])
    preds_full = np.concatenate([np.full(SEQ_LEN, np.nan), preds]) if preds.size else np.full(len(df), 0.0)
    df["lstm_pred"] = preds_full
    df["lstm_pred"] = df["lstm_pred"].bfill().ffill().fillna(0.0)

    # final RL features
    rl_features = base_features + ["lstm_pred"]
    from sklearn.preprocessing import MinMaxScaler
    scaler_rl = MinMaxScaler()
    scaled_rl = scaler_rl.fit_transform(df[rl_features].values)  # same as train_rl.py

    prices = df["Close"].astype(float).ffill().bfill().fillna(0.0).values

    return scaled_rl, prices

def evaluate_agent(model_path=PPO_MODEL):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"PPO model not found at {model_path}. Run train_rl.py to create it.")
    print("Loading PPO agent from", model_path)
    model = PPO.load(model_path)

    print("Preparing features...")
    scaled_feats, prices = prepare_env_features_quick()
    env = TradingEnv(scaled_feats, prices, window_size=SEQ_LEN, initial_balance=10000)

    # reset env — gymnasium returns (obs, info), gym returns obs
    reset_out = env.reset()
    if isinstance(reset_out, tuple):
        obs = reset_out[0]
    else:
        obs = reset_out

    done = False
    step_count = 0
    last_info = {}
    while True:
        # SB3 expects a numpy array (not a tuple). Make sure obs is array-shaped.
        # If obs is 2D observation (window, n_features), model.predict can accept it.
        # To be safe, pass obs as-is (SB3 accepts single-observation arrays).
        action, _states = model.predict(obs, deterministic=True)
        # model.predict may return a nested array (for VecEnv) — coerce to scalar int
        try:
            act = int(action) if np.isscalar(action) else int(action[0])
        except Exception:
            # as fallback, try casting numpy array to int
            act = int(np.asarray(action).reshape(-1)[0])

        # step the env; handle gymnasium step signature (obs, reward, terminated, truncated, info)
        step_out = env.step(act)
        if isinstance(step_out, tuple) and len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = bool(terminated or truncated)
        elif isinstance(step_out, tuple) and len(step_out) == 4:
            obs, reward, done, info = step_out
            done = bool(done)
        else:
            # unexpected signature
            raise RuntimeError("Unexpected env.step() return signature: " + str(type(step_out)))

        step_count += 1
        last_info = info
        if done:
            break
        # safety: prevent infinite loop (shouldn't happen)
        if step_count > len(prices) + 5:
            print("Breaking after too many steps.")
            break

    print("Evaluation finished. Steps:", step_count)
    print("Final info:", last_info)
    # Print trades summary if env has trades
    try:
        trades = getattr(env, "trades", [])
        print("Number of trades executed:", len(trades))
        if trades:
            print("Last 10 trades:")
            for t in trades[-10:]:
                print(t)
    except Exception as e:
        print("Could not read trades:", e)

if __name__ == "__main__":
    evaluate_agent()