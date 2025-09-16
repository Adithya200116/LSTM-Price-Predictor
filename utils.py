# utils.py
"""
Utility functions for stock + sentiment data pipeline.

Includes:
- fetch_stock: robust yfinance fetch with column normalization
- fetch_tweets_query: optional snscrape-based tweet collection
- sentiment_vader_per_tweet: VADER sentiment per tweet -> daily aggregation
- fetch_transformer_sentiment_for_ticker: Transformer sentiment integration using sentiment_tf.py (optional)
- add_technical_indicators: RSI, SMAs, returns
- merge_price_and_sentiment: robust merge
- save_scalers / load_scalers
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import yfinance as yf
import pandas as pd
import numpy as np
import joblib
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import ta

# Optional snscrape
try:
    from snscrape.modules.twitter import TwitterSearchScraper
    SNSCRAPE_AVAILABLE = True
except Exception:
    SNSCRAPE_AVAILABLE = False

# Optional transformer sentiment module (sentiment_tf.py)
try:
    # sentiment_tf should be in the same folder; importing may fail if not present or dependencies missing
    from sentiment_tf import score_tweets_df, aggregate_daily_sentiment, DEFAULT_MODEL as TF_DEFAULT_MODEL
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Ensure VADER lexicon downloaded
nltk.download('vader_lexicon', quiet=True)

# -------------------------
# Helpers
# -------------------------
def _flatten_multiindex_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns if present."""
    if isinstance(df.columns, pd.MultiIndex):
        new_cols = []
        for col in df.columns:
            parts = [str(c) for c in col if (c is not None and str(c) != "")]
            new_cols.append("_".join(parts) if parts else "")
        df.columns = new_cols
    return df

# -------------------------
# Stock fetching
# -------------------------
def fetch_stock(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Robust fetch that:
    - flattens MultiIndex columns
    - maps ticker-suffixed columns (Close_AAPL) to canonical names
    - returns DataFrame with columns Date, Open, High, Low, Close, Adj_Close, Volume (when available)
    """
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=['Date','Open','High','Low','Close','Adj_Close','Volume'])

    df = _flatten_multiindex_columns(df)

    # Normalize column names to strings, strip spaces
    df.columns = [str(c).strip() for c in df.columns]

    # Build mapping heuristics to canonical names
    desired = {
        'Open': ['open'],
        'High': ['high'],
        'Low': ['low'],
        'Close': ['close'],
        'Adj_Close': ['adj_close', 'adjclose', 'adj close'],
        'Volume': ['volume']
    }

    lower_to_col = {c.lower(): c for c in df.columns}
    lower_cols = list(lower_to_col.keys())

    rename_map = {}

    def find_match_for_patterns(patterns):
        for pat in patterns:
            pat_low = pat.lower()
            # direct match
            if pat_low in lower_to_col:
                return lower_to_col[pat_low]
            # suffix/prefix with ticker
            for lc in lower_cols:
                if lc.endswith('_' + ticker.lower()) and pat_low in lc:
                    return lower_to_col[lc]
                if lc.startswith(ticker.lower() + '_') and pat_low in lc:
                    return lower_to_col[lc]
            # fuzzy contains
            for lc in lower_cols:
                if pat_low in lc:
                    return lower_to_col[lc]
        return None

    for canon, pats in desired.items():
        pats_extended = pats + [canon.lower(), canon.lower() + '_' + ticker.lower(), ticker.lower() + '_' + canon.lower()]
        match = find_match_for_patterns(pats_extended)
        if match:
            rename_map[match] = canon

    if rename_map:
        df = df.rename(columns=rename_map)

    # Normalize underscores
    df.columns = [c.replace(' ', '_') if isinstance(c, str) else str(c) for c in df.columns]

    # Ensure Adj_Close/Close exist
    if 'Adj_Close' not in df.columns and 'Close' in df.columns:
        df['Adj_Close'] = df['Close']
    if 'Close' not in df.columns and 'Adj_Close' in df.columns:
        df['Close'] = df['Adj_Close']

    # Ensure Volume
    if 'Volume' not in df.columns:
        vol_found = None
        for c in df.columns:
            if 'volume' in c.lower():
                vol_found = c
                break
        if vol_found:
            df = df.rename(columns={vol_found: 'Volume'})
        else:
            df['Volume'] = 0

    # Convert numeric columns to numeric dtype
    for col in ['Open','High','Low','Close','Adj_Close','Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Reset index and ensure Date column is date
    out = df.reset_index()
    if 'Date' not in out.columns:
        out = out.rename(columns={out.columns[0]: 'Date'})
    out['Date'] = pd.to_datetime(out['Date']).dt.date

    # Fill numeric NaNs sensibly
    if 'Volume' in out.columns:
        out['Volume'] = out['Volume'].fillna(0)
    for c in ['Open','High','Low','Close','Adj_Close']:
        if c in out.columns:
            out[c] = out[c].ffill().bfill().fillna(0)

    return out

# -------------------------
# Tweets (snscrape optional)
# -------------------------
def fetch_tweets_query(query: str, start: str, end: str, max_tweets: int = 1000) -> pd.DataFrame:
    """
    Uses snscrape to fetch tweets matching query between start and end dates.
    Returns DataFrame with columns ['date','content'].
    start/end in 'YYYY-MM-DD' format.
    """
    if not SNSCRAPE_AVAILABLE:
        raise RuntimeError("snscrape not available. Install with `pip install snscrape` to enable tweet scraping.")
    tweets = []
    q = f'{query} since:{start} until:{end}'
    for i, t in enumerate(TwitterSearchScraper(q).get_items()):
        if i >= max_tweets:
            break
        tweets.append({'date': t.date.date(), 'content': t.content})
    return pd.DataFrame(tweets) if tweets else pd.DataFrame(columns=['date','content'])

# -------------------------
# VADER sentiment
# -------------------------
def sentiment_vader_per_tweet(df_tweets: pd.DataFrame) -> pd.DataFrame:
    """
    df_tweets: DataFrame with 'date' and 'content' columns.
    Returns daily sentiment df: ['Date','tweet_sentiment'] (mean compound per day)
    """
    sia = SentimentIntensityAnalyzer()
    if df_tweets is None or df_tweets.empty:
        return pd.DataFrame(columns=['Date','tweet_sentiment'])
    if 'Date' in df_tweets.columns and 'date' not in df_tweets.columns:
        df_tweets = df_tweets.rename(columns={'Date':'date'})
    df_tweets = df_tweets.dropna(subset=['content'])
    if df_tweets.empty:
        return pd.DataFrame(columns=['Date','tweet_sentiment'])
    df_tweets['sentiment'] = df_tweets['content'].apply(lambda x: sia.polarity_scores(x)['compound'])
    daily = df_tweets.groupby('date')['sentiment'].mean().reset_index().rename(columns={'date':'Date','sentiment':'tweet_sentiment'})
    return daily

# -------------------------
# Transformer sentiment integration
# -------------------------
def fetch_transformer_sentiment_for_ticker(ticker: str, start: str, end: str, max_tweets: int = 2000, cache_key: str = None, model_name: str = None, batch_size: int = 128) -> pd.DataFrame:
    """
    Fetch tweets and compute transformer-based sentiment aggregated per day.
    Returns DataFrame with ['Date','tweet_sentiment_tf'].
    If TF pipeline or snscrape not available, returns empty DataFrame.
    """
    model_name = model_name or (TF_DEFAULT_MODEL if TF_AVAILABLE else None)

    # 1) fetch tweets
    try:
        tweets = fetch_tweets_query(ticker, start, end, max_tweets=max_tweets)
    except Exception as e:
        print("tweet fetch failed:", e)
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    if tweets is None or tweets.empty:
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    if not TF_AVAILABLE:
        print("Transformer sentiment module not available. Please add sentiment_tf.py and dependencies.")
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    # 2) score tweets (score_tweets_df handles caching if cache_key provided)
    cache_key = cache_key or f"{ticker}_{start}_{end}_tf"
    try:
        scored = score_tweets_df(tweets, text_col='content', date_col='date', model_name=model_name, batch_size=batch_size, cache_key=cache_key)
    except Exception as e:
        print("Transformer scoring failed:", e)
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    if scored is None or scored.empty:
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    # 3) aggregate daily
    try:
        daily = aggregate_daily_sentiment(scored, date_col='date', score_col='sentiment_tf', how='mean')
    except Exception as e:
        print("Aggregation failed:", e)
        return pd.DataFrame(columns=['Date','tweet_sentiment_tf'])

    return daily

# -------------------------
# Technical indicators
# -------------------------
def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add RSI(14), SMA(20,50), and 1-day return.
    """
    df = df.copy()
    if 'Close' not in df.columns:
        df['Close'] = np.nan
    df['Close'] = pd.to_numeric(df['Close'], errors='coerce')

    try:
        df['rsi_14'] = ta.momentum.rsi(df['Close'], window=14)
    except Exception:
        df['rsi_14'] = 0.0
    df['sma_20'] = df['Close'].rolling(20).mean()
    df['sma_50'] = df['Close'].rolling(50).mean()
    try:
        df['return_1d'] = df['Close'].pct_change(fill_method=None)
    except TypeError:
        df['return_1d'] = df['Close'].pct_change()

    df = df.ffill().bfill()
    for col in df.columns:
        if df[col].dtype.kind in 'fi':
            df[col] = df[col].fillna(0)
    return df

# -------------------------
# Merge price and sentiment
# -------------------------
def merge_price_and_sentiment(price_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge price_df and sentiment_df on 'Date' robustly.
    If sentiment_df missing/empty, fills tweet_sentiment with 0.
    """
    price = price_df.copy()
    sent = sentiment_df.copy() if sentiment_df is not None else pd.DataFrame()

    if isinstance(price.columns, pd.MultiIndex):
        price = _flatten_multiindex_columns(price)
    if isinstance(sent.columns, pd.MultiIndex):
        sent = _flatten_multiindex_columns(sent)

    if 'Date' not in price.columns:
        price = price.reset_index().rename(columns={price.columns[0]:'Date'})
    price['Date'] = pd.to_datetime(price['Date']).dt.date

    if sent is None or sent.empty:
        sent = pd.DataFrame({'Date': price['Date'], 'tweet_sentiment': 0.0})
    else:
        if 'date' in sent.columns and 'Date' not in sent.columns:
            sent = sent.rename(columns={'date':'Date'})
        if 'Date' not in sent.columns:
            sent = sent.reset_index().rename(columns={sent.columns[0]:'Date'})
        sent['Date'] = pd.to_datetime(sent['Date']).dt.date
        # rename possible columns
        if 'tweet_sentiment' not in sent.columns and 'sentiment' in sent.columns:
            sent = sent.rename(columns={'sentiment':'tweet_sentiment'})

    # First merge VADER-style sentiment if present
    merged = price.merge(sent[['Date','tweet_sentiment']], how='left', on='Date')
    if 'tweet_sentiment' not in merged.columns:
        merged['tweet_sentiment'] = 0.0
    else:
        merged['tweet_sentiment'] = merged['tweet_sentiment'].fillna(0.0)
    return merged

# -------------------------
# Scalers persistence
# -------------------------
def save_scalers(scaler_x, scaler_y, folder: str = "models"):
    os.makedirs(folder, exist_ok=True)
    joblib.dump(scaler_x, os.path.join(folder,'scaler_x.joblib'))
    joblib.dump(scaler_y, os.path.join(folder,'scaler_y.joblib'))

def load_scalers(folder: str = "models"):
    sx = joblib.load(os.path.join(folder,'scaler_x.joblib'))
    sy = joblib.load(os.path.join(folder,'scaler_y.joblib'))
    return sx, sy