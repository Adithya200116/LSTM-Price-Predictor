# test_sentiment_direct.py
import pandas as pd
from sentiment_tf import score_tweets_df, aggregate_daily_sentiment

sample = pd.DataFrame({
  "date": ["2025-09-01","2025-09-01","2025-09-02"],
  "content": [
    "Apple stock to the moon 🚀",
    "terrible quarter, disappointed",
    "Mixed signals from the market, cautious"
  ]
})

scored = score_tweets_df(sample, cache_key="sample_aapl_direct", batch_size=32)
print(scored[['date','content','sentiment_tf']])

daily = aggregate_daily_sentiment(scored, date_col='date', score_col='sentiment_tf', how='mean')
print("\nDaily aggregated:\n", daily)
