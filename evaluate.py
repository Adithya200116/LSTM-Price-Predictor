# evaluate.py (debug-friendly)
"""
Evaluation with robust debugging for missing/NaN true returns.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt
from tensorflow.keras.models import load_model
import joblib

from utils import (
    fetch_stock,
    fetch_tweets_query,
    sentiment_vader_per_tweet,
    add_technical_indicators,
    merge_price_and_sentiment
)

# Settings
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-09-01"
SEQ_LEN = 60
MODEL_FOLDER = "models"
MODEL_NAMES = [
    os.path.join(MODEL_FOLDER, "lstm_model.keras"),
    os.path.join(MODEL_FOLDER, "lstm_model.h5"),
    os.path.join(MODEL_FOLDER, "lstm_best.keras"),
    os.path.join(MODEL_FOLDER, "lstm_best.h5"),
]

def find_model_path():
    for p in MODEL_NAMES:
        if os.path.exists(p):
            return p
    return None

def build_sequences(features_array, seq_len=60):
    Xs = []
    for i in range(seq_len, len(features_array)):
        Xs.append(features_array[i-seq_len:i])
    return np.array(Xs)

def safe_rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    is_finite = np.isfinite(y_true) & np.isfinite(y_pred)
    n_total = len(y_true)
    n_valid = int(is_finite.sum())
    if n_valid == 0:
        return None, y_true, y_pred, n_total, n_valid
    y_true_clean = y_true[is_finite]
    y_pred_clean = y_pred[is_finite]
    return sqrt(np.mean((y_true_clean - y_pred_clean) ** 2)), y_true_clean, y_pred_clean, n_total, n_valid

def main():
    # 1) Load model
    model_path = find_model_path()
    if model_path is None:
        raise FileNotFoundError(f"No model found. Expected one of: {MODEL_NAMES}")
    print("Loading model from:", model_path)
    model = load_model(model_path, compile=False)

    # 2) load scaler
    scaler_path = os.path.join(MODEL_FOLDER, "scaler_x.joblib")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found at {scaler_path}. Run train_lstm.py to produce it.")
    scaler_x = joblib.load(scaler_path)

    # 3) rebuild features & target (same pipeline as train)
    print(f"Fetching data for {TICKER} from {START} to {END} ...")
    price = fetch_stock(TICKER, START, END)
    print("\n--- price.head() ---")
    try:
        print(price.head(8).to_string())
        print("price.columns:", price.columns.tolist())
    except Exception as e:
        print("Could not print price.head():", e)

    try:
        tweets = fetch_tweets_query(TICKER, START, END, max_tweets=2000)
        sentiment_daily = sentiment_vader_per_tweet(tweets)
    except Exception as e:
        print("Tweets not available:", e)
        sentiment_daily = pd.DataFrame(columns=['Date','tweet_sentiment'])

    df = merge_price_and_sentiment(price, sentiment_daily)
    df = add_technical_indicators(df)
    df = df.sort_values('Date').reset_index(drop=True)

    # Debug print of critical columns
    print("\n--- df sample (Date, Close, Adj_Close, tweet_sentiment) ---")
    for col in ['Date','Close','Adj_Close','tweet_sentiment']:
        if col not in df.columns:
            print(f"NOTE: {col} missing from df.")
    try:
        print(df[['Date','Close','Adj_Close','tweet_sentiment']].head(12).to_string())
    except Exception as e:
        print("Could not print df sample:", e)

    # 4) Build target next_return carefully with fallbacks
    # If Close missing or all zeros, try Adj_Close
    if 'Close' not in df.columns or df['Close'].isna().all() or (df['Close']==0).all():
        print("Fallback: 'Close' missing/empty/zero — trying to use 'Adj_Close' for returns.")
        if 'Adj_Close' in df.columns:
            df['Close'] = df['Adj_Close'].astype(float)
        else:
            print("Adj_Close not available either. Attempting to compute returns via pct_change on any numeric price column.")
            # try to find any numeric column usable for price
            cand = None
            for c in ['Adj_Close','Open','High','Low']:
                if c in df.columns and df[c].notna().any():
                    cand = c
                    break
            if cand is not None:
                print(f"Using column '{cand}' as price proxy.")
                df['Close'] = pd.to_numeric(df[cand], errors='coerce')
            else:
                print("No usable price column found. Aborting.")
                return

    # Compute next_close & next_return
    df['next_close'] = df['Close'].shift(-1)
    df['next_return'] = (df['next_close'] - df['Close']) / df['Close']

    print("\n--- next_return diagnostics ---")
    print("next_return sample (first 12):")
    print(df['next_return'].head(12).to_string())

    # If next_return all NaN, attempt alternative: use pct_change forward-filled
    if df['next_return'].notna().sum() == 0:
        print("All next_return values are NaN. Attempting alternate return computation using pct_change().")
        df['next_return'] = df['Close'].pct_change().shift(-1)  # shift so target is next-day return
        print("After pct_change fallback, sample:")
        print(df['next_return'].head(12).to_string())

    # drop last row (if still NaN at end) and reset
    df = df[:-1].reset_index(drop=True)

    # 5) ensure features present
    features = ['Close','Volume','rsi_14','sma_20','sma_50','tweet_sentiment']
    for f in features:
        if f not in df.columns:
            print(f"Feature {f} missing — creating fallback zeros.")
            df[f] = 0.0
    df[features] = df[features].apply(pd.to_numeric, errors='coerce').ffill().bfill().fillna(0.0)

    # 6) scale & create sequences
    X_all_scaled = scaler_x.transform(df[features].values)
    X_seq = build_sequences(X_all_scaled, seq_len=SEQ_LEN)
    if X_seq.size == 0:
        print("No sequences created. Check SEQ_LEN and data length.")
        return

    # 7) predict
    preds = model.predict(X_seq, verbose=0).flatten()
    pred_dates = df['Date'].iloc[SEQ_LEN:].reset_index(drop=True)
    true_returns = df['next_return'].iloc[SEQ_LEN:].reset_index(drop=True)

    print("\nRaw predictions sample (first 12):", preds[:12])
    print("Raw true_returns sample (first 12):", true_returns.head(12).to_string())

    # 8) compute safe RMSE, cleaning NaNs/infs
    rmse_result = safe_rmse(true_returns.values, preds)
    if rmse_result[0] is None:
        # nothing finite
        print("\nERROR: After cleaning, no valid (finite) pairs remain.")
        print("-> true_returns finite count:", np.isfinite(true_returns.values).sum())
        print("-> preds finite count:", np.isfinite(preds).sum())
        print("Please inspect the printed 'price.head()' and 'df sample' above to diagnose why returns are NaN.")
        return
    rmse, true_clean, pred_clean, n_total, n_valid = rmse_result
    print(f"\nRMSE (returns) on cleaned pairs: {rmse:.6e}  (kept {n_valid}/{n_total} pairs)")

    # Diagnostics of cleaned arrays
    print("True returns stats: min {:.6e} max {:.6e} mean {:.6e} std {:.6e}".format(
        np.min(true_clean), np.max(true_clean), np.mean(true_clean), np.std(true_clean)))
    print("Pred returns stats: min {:.6e} max {:.6e} mean {:.6e} std {:.6e}".format(
        np.min(pred_clean), np.max(pred_clean), np.mean(pred_clean), np.std(pred_clean)))

    # 9) Plot (first N)
    N = min(300, len(true_clean))
    dates_plot = pred_dates.iloc[:len(true_clean)].reset_index(drop=True)
    plt.figure(figsize=(12,5))
    plt.plot(dates_plot.iloc[:N], true_clean[:N], label='True next_return')
    plt.plot(dates_plot.iloc[:N], pred_clean[:N], label='Predicted')
    plt.legend()
    plt.title(f"{TICKER} next-day returns: True vs Predicted (RMSE={rmse:.6e})")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.show()

    # 10) Basic naive strategy
    signals = (pred_clean > 0).astype(int)
    strat_returns = signals * true_clean
    equity = (1 + pd.Series(strat_returns)).cumprod().reset_index(drop=True)
    bh_equity = (1 + pd.Series(true_clean)).cumprod().reset_index(drop=True)

    plt.figure(figsize=(12,6))
    plt.plot(dates_plot.iloc[:len(equity)], equity, label='Strategy equity')
    plt.plot(dates_plot.iloc[:len(bh_equity)], bh_equity, label='Buy & Hold equity')
    plt.legend()
    plt.title("Equity curves (naive)")
    plt.xticks(rotation=25)
    plt.tight_layout()
    plt.show()

    print(f"Strategy total return: {equity.iloc[-1]-1:.2%}, Buy&Hold total return: {bh_equity.iloc[-1]-1:.2%}")
    print(f"Strategy long days: {int(signals.sum())} / {len(signals)} cleaned days")

if __name__ == "__main__":
    main()