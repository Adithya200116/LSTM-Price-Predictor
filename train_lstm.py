# train_lstm.py
"""
Train two LSTM models:
 - lstm_vader.keras : uses VADER tweet sentiment feature (tweet_sentiment)
 - lstm_tf.keras    : uses Transformer tweet sentiment feature (tweet_sentiment_tf)

This script:
 - fetches price data (yfinance)
 - fetches tweets (snscrape) where available
 - computes VADER daily sentiment and (optionally) Transformer daily sentiment
 - adds technical indicators
 - builds next-day return target
 - trains two LSTM models with identical architecture
 - saves models and scalers under models/
"""

import os
import numpy as np
import pandas as pd
from math import sqrt
import joblib

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# utils must include: fetch_stock, fetch_tweets_query, sentiment_vader_per_tweet,
# fetch_transformer_sentiment_for_ticker, add_technical_indicators, merge_price_and_sentiment
from utils import (
    fetch_stock,
    fetch_tweets_query,
    sentiment_vader_per_tweet,
    fetch_transformer_sentiment_for_ticker,
    add_technical_indicators,
    merge_price_and_sentiment
)

# ------------------------
# Settings
# ------------------------
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-09-01"
SEQ_LEN = 60
EPOCHS = 30
BATCH = 32
MODEL_FOLDER = "models"
os.makedirs(MODEL_FOLDER, exist_ok=True)

# ------------------------
# Helpers
# ------------------------
def build_sequences(features_array: np.ndarray, target_array: np.ndarray, seq_len: int = 60):
    X, y = [], []
    for i in range(seq_len, len(features_array)):
        X.append(features_array[i-seq_len:i])
        y.append(target_array[i])
    return np.array(X), np.array(y)

def make_lstm_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

def train_and_save(X_train, y_train, X_val, y_val, model_name, save_prefix):
    model = make_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
    best_path = os.path.join(MODEL_FOLDER, f"{save_prefix}.keras")
    # NOTE: do not pass save_format to ModelCheckpoint (newer Keras infers from filename)
    checkpoint = ModelCheckpoint(best_path, save_best_only=True, monitor='val_loss')
    early = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    print(f"Training {model_name}: X {X_train.shape}, y {y_train.shape}")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=[checkpoint, early],
        verbose=2
    )
    final_path = os.path.join(MODEL_FOLDER, f"{save_prefix}_final.keras")
    # save final model (Keras infers format from file extension)
    model.save(final_path)
    print(f"Saved best checkpoint to {best_path} and final model to {final_path}")
    return model, history

# ------------------------
# Main
# ------------------------
def main():
    # 1) fetch price
    print(f"Fetching {TICKER} from {START} to {END} ...")
    price = fetch_stock(TICKER, START, END)

    # 2) fetch tweets (VADER) and compute VADER daily sentiment (baseline)
    try:
        tweets = fetch_tweets_query(TICKER, START, END, max_tweets=2000)
        sentiment_daily_vader = sentiment_vader_per_tweet(tweets)
        print("VADER daily sentiment rows:", len(sentiment_daily_vader))
    except Exception as e:
        print("VADER tweet fetch failed / not available:", e)
        tweets = pd.DataFrame(columns=['date','content'])
        sentiment_daily_vader = pd.DataFrame(columns=['Date','tweet_sentiment'])

    # 3) fetch transformer sentiment (cached) if available
    try:
        sentiment_daily_tf = fetch_transformer_sentiment_for_ticker(
            TICKER, START, END, max_tweets=2000,
            cache_key=f"{TICKER}_{START}_{END}_tf", batch_size=128
        )
        print("Transformer daily sentiment rows:", len(sentiment_daily_tf))
    except Exception as e:
        print("Transformer sentiment fetch failed or not available:", e)
        sentiment_daily_tf = pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    # 4) merge price with VADER sentiment first (merge_price_and_sentiment provides tweet_sentiment)
    df = merge_price_and_sentiment(price, sentiment_daily_vader)

    # 5) add transformer column if present
    if 'tweet_sentiment_tf' in sentiment_daily_tf.columns and not sentiment_daily_tf.empty:
        # ensure Date column named correctly
        if 'date' in sentiment_daily_tf.columns and 'Date' not in sentiment_daily_tf.columns:
            sentiment_daily_tf = sentiment_daily_tf.rename(columns={'date':'Date'})
        sentiment_daily_tf['Date'] = pd.to_datetime(sentiment_daily_tf['Date']).dt.date
        df = df.merge(sentiment_daily_tf[['Date','tweet_sentiment_tf']], how='left', on='Date')
        df['tweet_sentiment_tf'] = df['tweet_sentiment_tf'].fillna(0.0)
    else:
        df['tweet_sentiment_tf'] = 0.0

    # 6) add technical indicators
    df = add_technical_indicators(df)

    # 7) target: next-day return
    df = df.sort_values('Date').reset_index(drop=True)
    df['next_close'] = df['Close'].shift(-1)
    df['next_return'] = (df['next_close'] - df['Close']) / df['Close']
    df = df[:-1].reset_index(drop=True)  # drop last row

    # 8) features - create two variants
    base_features = ['Close','Volume','rsi_14','sma_20','sma_50','tweet_sentiment']  # VADER included
    features_vader = base_features.copy()  # baseline
    features_tf = base_features.copy()
    if 'tweet_sentiment_tf' not in df.columns:
        df['tweet_sentiment_tf'] = 0.0
    features_tf.append('tweet_sentiment_tf')

    # Ensure all features exist
    for f in set(features_tf + features_vader):
        if f not in df.columns:
            df[f] = 0.0
    df[features_tf] = df[features_tf].apply(pd.to_numeric, errors='coerce').ffill().bfill().fillna(0.0)

    # 9) Prepare X/y for both variants
    # scaler for VADER features
    scaler_vader = MinMaxScaler()
    X_vader_scaled = scaler_vader.fit_transform(df[features_vader].values)
    # scaler for TF features
    scaler_tf = MinMaxScaler()
    X_tf_scaled = scaler_tf.fit_transform(df[features_tf].values)

    y_all = pd.to_numeric(df['next_return'], errors='coerce').fillna(0.0).replace([np.inf, -np.inf], 0.0).values

    # sequences
    X_vader_seq, y_vader_seq = build_sequences(X_vader_scaled, y_all, seq_len=SEQ_LEN)
    X_tf_seq, y_tf_seq = build_sequences(X_tf_scaled, y_all, seq_len=SEQ_LEN)

    print("Seq shapes (vader):", X_vader_seq.shape, y_vader_seq.shape)
    print("Seq shapes (tf):   ", X_tf_seq.shape, y_tf_seq.shape)

    if X_vader_seq.size == 0 or X_tf_seq.size == 0:
        raise RuntimeError("Not enough data to create sequences. Reduce SEQ_LEN or increase date range.")

    # 10) train/test split (80/20)
    split_v = int(0.8 * len(X_vader_seq))
    Xv_train, Xv_test = X_vader_seq[:split_v], X_vader_seq[split_v:]
    yv_train, yv_test = y_vader_seq[:split_v], y_vader_seq[split_v:]

    split_t = int(0.8 * len(X_tf_seq))
    Xt_train, Xt_test = X_tf_seq[:split_t], X_tf_seq[split_t:]
    yt_train, yt_test = y_tf_seq[:split_t], y_tf_seq[split_t:]

    # 11) train both models and save scalers separately
    model_vader, hist_v = train_and_save(Xv_train, yv_train, Xv_test, yv_test, model_name="LSTM-VADER", save_prefix="lstm_vader")
    model_tf, hist_t = train_and_save(Xt_train, yt_train, Xt_test, yt_test, model_name="LSTM-TF", save_prefix="lstm_tf")

    # 12) save scalers (joblib) for each model
    joblib.dump(scaler_vader, os.path.join(MODEL_FOLDER, "scaler_x_vader.joblib"))
    joblib.dump(scaler_tf, os.path.join(MODEL_FOLDER, "scaler_x_tf.joblib"))
    print("Saved scalers: scaler_x_vader.joblib, scaler_x_tf.joblib")

    # 13) quick sanity preds (on test)
    try:
        preds_v = model_vader.predict(Xv_test, verbose=0).flatten()
        preds_t = model_tf.predict(Xt_test, verbose=0).flatten()
        rmse_v = sqrt(np.mean((yv_test - preds_v) ** 2))
        rmse_t = sqrt(np.mean((yt_test - preds_t) ** 2))
        print(f"VADER model RMSE on test: {rmse_v:.6e}")
        print(f"TF model RMSE on test:    {rmse_t:.6e}")
        # show sample
        print("Sample VADER true/pred (first 8):")
        for i in range(min(8, len(preds_v))):
            print(f"true {yv_test[i]:+.6e}  pred {preds_v[i]:+.6e}")
        print("Sample TF true/pred (first 8):")
        for i in range(min(8, len(preds_t))):
            print(f"true {yt_test[i]:+.6e}  pred {preds_t[i]:+.6e}")
    except Exception as e:
        print("Prediction sanity check failed:", e)

    print("Training complete. Models and scalers saved under models/")

if __name__ == "__main__":
    main()