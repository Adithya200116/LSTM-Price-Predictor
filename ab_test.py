# ab_test.py
"""
A/B test comparing lstm_vader.keras vs lstm_tf.keras on the same dataset.

Produces:
 - numeric metrics: RMSE, Directional Accuracy, Naive Strategy Return, Sharpe, Max Drawdown
 - plots saved to results/
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from math import sqrt
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error

from utils import fetch_stock, fetch_tweets_query, sentiment_vader_per_tweet, fetch_transformer_sentiment_for_ticker, add_technical_indicators, merge_price_and_sentiment

# Settings (match train_lstm.py)
TICKER = "AAPL"
START = "2018-01-01"
END = "2024-09-01"
SEQ_LEN = 60
MODEL_FOLDER = "models"
RESULTS_FOLDER = "results"
os.makedirs(RESULTS_FOLDER, exist_ok=True)

MODEL_INFO = {
    "vader": {
        "model_path": os.path.join(MODEL_FOLDER, "lstm_vader.keras"),
        "scaler_path": os.path.join(MODEL_FOLDER, "scaler_x_vader.joblib"),
        "features": ['Close','Volume','rsi_14','sma_20','sma_50','tweet_sentiment'],
    },
    "tf": {
        "model_path": os.path.join(MODEL_FOLDER, "lstm_tf.keras"),
        "scaler_path": os.path.join(MODEL_FOLDER, "scaler_x_tf.joblib"),
        "features": ['Close','Volume','rsi_14','sma_20','sma_50','tweet_sentiment','tweet_sentiment_tf'],
    }
}

def max_drawdown(equity: pd.Series):
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_dd = drawdown.min()
    end_idx = drawdown.idxmin()
    start_idx = (equity[:end_idx]).idxmax() if end_idx > 0 else 0
    return max_dd, start_idx, end_idx

def prepare_data():
    price = fetch_stock(TICKER, START, END)
    # attempt to fetch tweets (VADER) and TF (may be empty if snscrape missing)
    try:
        tweets = fetch_tweets_query(TICKER, START, END, max_tweets=5000)
        vader_daily = sentiment_vader_per_tweet(tweets)
    except Exception:
        vader_daily = pd.DataFrame(columns=['Date','tweet_sentiment'])
    try:
        tf_daily = fetch_transformer_sentiment_for_ticker(TICKER, START, END, max_tweets=5000, cache_key=f"{TICKER}_{START}_{END}_tf")
    except Exception:
        tf_daily = pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    df = merge_price_and_sentiment(price, vader_daily)
    if 'tweet_sentiment_tf' in tf_daily.columns and not tf_daily.empty:
        if 'date' in tf_daily.columns and 'Date' not in tf_daily.columns:
            tf_daily = tf_daily.rename(columns={'date':'Date'})
        tf_daily['Date'] = pd.to_datetime(tf_daily['Date']).dt.date
        df = df.merge(tf_daily[['Date','tweet_sentiment_tf']], how='left', on='Date')
        df['tweet_sentiment_tf'] = df['tweet_sentiment_tf'].fillna(0.0)
    else:
        df['tweet_sentiment_tf'] = 0.0

    df = add_technical_indicators(df)
    df = df.sort_values('Date').reset_index(drop=True)
    df['next_close'] = df['Close'].shift(-1)
    df['next_return'] = (df['next_close'] - df['Close']) / df['Close']
    df = df[:-1].reset_index(drop=True)
    return df

def build_sequences_from_df(df, feature_names, scaler, seq_len=60):
    # ensure features available
    for f in feature_names:
        if f not in df.columns:
            df[f] = 0.0
    X = scaler.transform(df[feature_names].values)
    X_seq = []
    for i in range(seq_len, len(X)):
        X_seq.append(X[i-seq_len:i])
    X_seq = np.array(X_seq)
    pred_dates = df['Date'].iloc[seq_len:].reset_index(drop=True)
    true_returns = df['next_return'].iloc[seq_len:].reset_index(drop=True)
    return X_seq, pred_dates, true_returns

def evaluate_model(key, df):
    info = MODEL_INFO[key]
    model_path = info['model_path']
    scaler_path = info['scaler_path']
    features = info['features']

    if not os.path.exists(model_path):
        print(f"[{key}] model not found at {model_path}. Skipping.")
        return None
    if not os.path.exists(scaler_path):
        print(f"[{key}] scaler not found at {scaler_path}. Skipping.")
        return None

    print(f"Loading model {key} from {model_path}")
    model = load_model(model_path, compile=False)
    scaler = joblib.load(scaler_path)

    X_seq, pred_dates, true_returns = build_sequences_from_df(df, features, scaler, seq_len=SEQ_LEN)
    if X_seq.size == 0:
        print(f"[{key}] no sequences created (too short).")
        return None

    preds = model.predict(X_seq, verbose=0).flatten()

    # Clean NaNs/infs
    mask = np.isfinite(preds) & np.isfinite(true_returns.values)
    if mask.sum() == 0:
        print(f"[{key}] no finite prediction/true pairs.")
        return None
    preds_c = preds[mask]
    true_c = true_returns.values[mask]
    dates_c = pred_dates[mask].reset_index(drop=True) if isinstance(pred_dates, pd.Series) else pred_dates[mask]

    rmse = sqrt(mean_squared_error(true_c, preds_c))
    # directional accuracy
    dir_acc = (np.sign(preds_c) == np.sign(true_c)).mean()

    # naive strategy: long when pred>0 else cash
    signals = (preds_c > 0).astype(int)
    strat_returns = signals * true_c  # per-day returns
    equity = (1 + pd.Series(strat_returns)).cumprod().reset_index(drop=True)
    bh_equity = (1 + pd.Series(true_c)).cumprod().reset_index(drop=True)
    total_return = equity.iloc[-1] - 1.0
    bh_total = bh_equity.iloc[-1] - 1.0

    # daily returns for strategy (series)
    daily_returns = equity.pct_change().fillna(0.0)  # percent changes of equity (approx strategy daily return)
    # For Sharpe, use mean/std of strategy daily returns (if std 0, Sharpe 0)
    ann_sharpe = 0.0
    if daily_returns.std() > 0:
        ann_sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)

    max_dd, dd_start, dd_end = max_drawdown(equity)

    result = {
        "key": key,
        "rmse": rmse,
        "dir_acc": dir_acc,
        "total_return": total_return,
        "bh_total": bh_total,
        "ann_sharpe": ann_sharpe,
        "max_drawdown": max_dd,
        "n_days": len(true_c),
        "preds": preds_c,
        "true": true_c,
        "dates": dates_c,
        "equity": equity,
        "bh_equity": bh_equity,
        "signals": signals
    }
    return result

def plot_results(results):
    # two-panel plots: true vs pred returns, equity curves
    for res in results:
        key = res['key']
        dates = pd.to_datetime(res['dates'])
        # True vs Pred
        plt.figure(figsize=(12,4))
        plt.plot(dates, res['true'], label='True next_return', linewidth=1)
        plt.plot(dates, res['preds'], label='Predicted', linewidth=1)
        plt.title(f"{TICKER} next-day returns - {key} (RMSE={res['rmse']:.4e})")
        plt.xlabel("Date")
        plt.xticks(rotation=25)
        plt.legend()
        plt.tight_layout()
        fname = os.path.join(RESULTS_FOLDER, f"{TICKER}_{key}_true_vs_pred.png")
        plt.savefig(fname)
        plt.close()

        # Equity curves
        plt.figure(figsize=(12,5))
        plt.plot(dates, res['equity'], label='Strategy equity (pred>0)')
        plt.plot(dates, res['bh_equity'], label='Buy & Hold equity')
        plt.title(f"{TICKER} equity curves - {key} (Total ret {res['total_return']:.2%})")
        plt.xlabel("Date")
        plt.xticks(rotation=25)
        plt.legend()
        plt.tight_layout()
        fname2 = os.path.join(RESULTS_FOLDER, f"{TICKER}_{key}_equity.png")
        plt.savefig(fname2)
        plt.close()

def print_summary(results):
    rows = []
    for r in results:
        rows.append({
            "model": r['key'],
            "RMSE": r['rmse'],
            "DirAcc": r['dir_acc'],
            "TotalRet%": f"{r['total_return']*100:.2f}",
            "BH%": f"{r['bh_total']*100:.2f}",
            "Sharpe(ann)": f"{r['ann_sharpe']:.2f}",
            "MaxDD%": f"{r['max_drawdown']*100:.2f}",
            "Days": r['n_days']
        })
    df = pd.DataFrame(rows).set_index('model')
    print("\n=== A/B Test Summary ===")
    print(df)
    print("\nPlots saved to:", os.path.abspath(RESULTS_FOLDER))

def main():
    df = prepare_data()
    print("Prepared dataset rows:", len(df))

    results = []
    for key in MODEL_INFO.keys():
        res = evaluate_model(key, df)
        if res is not None:
            results.append(res)
    if not results:
        print("No results produced (models/scalers missing or errors).")
        return

    plot_results(results)
    print_summary(results)

if __name__ == "__main__":
    main()
