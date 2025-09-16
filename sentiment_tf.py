# sentiment_tf.py
"""
Transformer-based sentiment pipeline.
- Uses Hugging Face transformers to compute per-tweet sentiment scores.
- Provides batching, GPU/CPU auto-selection, caching, daily aggregation.
- Model default: "cardiffnlp/twitter-roberta-base-sentiment" (good for tweets).
"""

from pathlib import Path
from typing import List, Optional, Dict, Any
import os
import math
import json
import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

# Hugging Face imports
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModel,
)
import torch
import torch.nn.functional as F

# ---------------------------
# Configuration / Defaults
# ---------------------------
DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
CACHE_FOLDER = Path("cache_sentiment")
CACHE_FOLDER.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Utilities
# ---------------------------
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for numpy logits (2D)."""
    a = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(a)
    return e / np.sum(e, axis=-1, keepdims=True)

# ---------------------------
# Core class
# ---------------------------
class TransformerSentiment:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[torch.device] = None):
        self.model_name = model_name
        self.device = device or get_device()
        print(f"[TransformerSentiment] loading model '{model_name}' on device: {self.device}")
        # tokenizer and model for classification
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # Attempt to infer label mapping:
        # Many HF sentiment models have labels [0..K-1] where typically 0=negative, 1=neutral, 2=positive
        # We'll use a flexible mapping strategy when converting softmax -> sentiment score [-1 .. +1]
        self.num_labels = self.model.config.num_labels
        print(f"[TransformerSentiment] model has {self.num_labels} labels")

    def _logits_to_score(self, logits: np.ndarray) -> np.ndarray:
        """
        Convert logits (num_samples x num_labels) -> continuous sentiment score in [-1, +1].
        Strategy:
          - If 3 labels: map as score = p_pos - p_neg  (labels assumed [neg, neutral, pos])
          - If 2 labels: score = p_pos - p_neg  (labels [neg, pos])
          - If >3: use weighted sum with symmetric mapping around center.
        """
        probs = softmax_numpy(logits)
        nl = probs.shape[1]
        if nl == 1:
            # degenerate: treat as regression output already
            return probs[:, 0] * 2.0 - 1.0
        if nl == 2:
            # [neg, pos]
            return probs[:, 1] - probs[:, 0]
        if nl == 3:
            # [neg, neutral, pos]
            return probs[:, 2] - probs[:, 0]
        # general case: map label indices linearly to range [-1, +1]
        idx = np.arange(nl)
        weights = (idx / (nl - 1)) * 2.0 - 1.0  # -1 .. +1
        return probs.dot(weights)

    def predict_batch(self, texts: List[str], batch_size: int = 64, truncation: bool = True, max_length: int = 128) -> np.ndarray:
        """
        Run inference on a list of texts and return a numpy array of sentiment scores in [-1, +1].
        """
        all_scores = []
        n = len(texts)
        with torch.no_grad():
            for start in tqdm(range(0, n, batch_size), desc="TF Sentiment"):
                batch_texts = texts[start:start+batch_size]
                enc = self.tokenizer(batch_texts, truncation=truncation, padding=True, max_length=max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = self.model(**enc)
                logits = out.logits.detach().cpu().numpy()
                scores = self._logits_to_score(logits)
                all_scores.append(scores)
        if len(all_scores) == 0:
            return np.array([])
        return np.concatenate(all_scores, axis=0)

    def embed_batch(self, texts: List[str], batch_size: int = 64, max_length: int = 128, pooling: str = "cls") -> np.ndarray:
        """
        (Optional) Return embeddings using the base model's [CLS] hidden vector.
        This re-loads AutoModel (not classification head) for embeddings.
        """
        base_model = AutoModel.from_pretrained(self.model_name)
        base_model.to(self.device)
        base_model.eval()
        all_emb = []
        n = len(texts)
        with torch.no_grad():
            for start in tqdm(range(0, n, batch_size), desc="TF Embeddings"):
                batch_texts = texts[start:start+batch_size]
                enc = self.tokenizer(batch_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                out = base_model(**enc)
                last_hidden = out.last_hidden_state  # (batch, seq_len, hidden)
                if pooling == "cls":
                    emb = last_hidden[:, 0, :].detach().cpu().numpy()
                elif pooling == "mean":
                    emb = last_hidden.mean(dim=1).detach().cpu().numpy()
                else:
                    emb = last_hidden[:, 0, :].detach().cpu().numpy()
                all_emb.append(emb)
        base_model.cpu()
        return np.concatenate(all_emb, axis=0)

# ---------------------------
# High-level helpers: caching & daily aggregation
# ---------------------------
def _cache_path_for_query(key: str) -> Path:
    safe = key.replace("/", "_").replace(":", "_")
    return CACHE_FOLDER / f"{safe}.joblib"

def score_tweets_df(df_tweets: pd.DataFrame,
                    text_col: str = "content",
                    date_col: str = "date",
                    model_name: str = DEFAULT_MODEL,
                    batch_size: int = 128,
                    cache_key: Optional[str] = None,
                    max_length: int = 128) -> pd.DataFrame:
    """
    Input: DataFrame with at least [date, content] columns.
    Returns: DataFrame with original columns plus 'sentiment_tf' (float in [-1,1]).
    Caching: if cache_key provided, will store/read per-tweet scores to avoid re-inference.
    """
    if text_col not in df_tweets.columns:
        raise ValueError(f"text_col '{text_col}' not in df columns")

    df = df_tweets.copy().reset_index(drop=True)
    n = len(df)
    cache_file = None
    if cache_key:
        cache_file = _cache_path_for_query(cache_key)
        if cache_file.exists():
            try:
                cached = joblib.load(cache_file)
                # expect dict {index: score}
                scores = [cached.get(i, None) for i in range(n)]
                missing = [i for i, s in enumerate(scores) if s is None]
                if len(missing) == 0:
                    df["sentiment_tf"] = np.array(scores, dtype=float)
                    return df
                else:
                    print(f"[cache] {len(missing)}/{n} missing; will compute missing scores.")
            except Exception:
                print("[cache] failed to read cache, will recompute all.")
                cache_file = None

    # create model instance
    model = TransformerSentiment(model_name=model_name)
    texts = df[text_col].fillna("").astype(str).tolist()
    # ensure any extremely long tweets trimmed by tokenizer max_length option
    scores = model.predict_batch(texts, batch_size=batch_size, max_length=max_length)

    # attach scores
    df["sentiment_tf"] = scores

    # write cache (index -> score)
    if cache_key and cache_file is not None:
        try:
            mapping = {i: float(scores[i]) for i in range(len(scores))}
            joblib.dump(mapping, cache_file)
        except Exception as e:
            print("[cache] failed to write cache:", e)

    return df

def aggregate_daily_sentiment(df_tweets: pd.DataFrame,
                              date_col: str = "date",
                              score_col: str = "sentiment_tf",
                              how: str = "mean") -> pd.DataFrame:
    """
    Aggregate per-tweet sentiment into daily values.
    how: 'mean'|'median'|'weighted'|'count'|'sum'
    For 'weighted', weight by tweet length (chars) as a simple heuristic.
    Returns DataFrame with columns ['Date','sentiment_tf'] where Date is datetime.date
    """
    if score_col not in df_tweets.columns:
        raise ValueError(f"{score_col} not in df columns")

    df = df_tweets.copy()
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col]).dt.date
    else:
        raise ValueError(f"{date_col} missing from df")

    if how == "mean":
        daily = df.groupby(date_col)[score_col].mean().reset_index().rename(columns={date_col: "Date", score_col: "tweet_sentiment_tf"})
    elif how == "median":
        daily = df.groupby(date_col)[score_col].median().reset_index().rename(columns={date_col: "Date", score_col: "tweet_sentiment_tf"})
    elif how == "sum":
        daily = df.groupby(date_col)[score_col].sum().reset_index().rename(columns={date_col: "Date", score_col: "tweet_sentiment_tf"})
    elif how == "count":
        daily = df.groupby(date_col)[score_col].count().reset_index().rename(columns={date_col: "Date", score_col: "tweet_sentiment_tf"})
    elif how == "weighted":
        df["weight"] = df["content"].astype(str).str.len().fillna(1).astype(float)
        grouped = df.groupby(date_col).apply(lambda g: np.average(g[score_col].values, weights=g["weight"].values))
        daily = grouped.reset_index().rename(columns={0: "tweet_sentiment_tf", date_col: "Date"})
    else:
        raise ValueError("unsupported how: " + str(how))

    return daily

# ---------------------------
# Small CLI helpers / example usage
# ---------------------------
def run_on_csv(csv_path: str, out_csv: Optional[str] = None, model_name: str = DEFAULT_MODEL, cache_key: Optional[str] = None):
    """
    Example: run sentiment on a CSV containing columns 'date' and 'content' -> writes out CSV with sentiment_tf.
    """
    df = pd.read_csv(csv_path)
    scored = score_tweets_df(df, model_name=model_name, batch_size=128, cache_key=cache_key)
    if out_csv:
        scored.to_csv(out_csv, index=False)
    return scored
