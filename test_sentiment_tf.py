# test_sentiment_tf.py
import pandas as pd
from sentiment_tf import score_tweets_df

sample = pd.DataFrame({
  "date": ["2025-09-01","2025-09-01","2025-09-02"],
  "content": [
    "Apple stock to the moon 🚀",
    "terrible quarter, disappointed",
    "Mixed signals from the market, cautious"
  ]
})

# cache_key avoids re-running expensive inference if you run this again
scored = score_tweets_df(sample, cache_key="sample_aapl", batch_size=32)

print(scored[['date','content','sentiment_tf']])
