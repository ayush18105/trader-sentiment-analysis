import pandas as pd
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

# ---------------- LOAD DATA ----------------
trades = pd.read_csv("data/historical_data.csv")
sentiment = pd.read_csv("data/fear_greed_index.csv")

# ---------------- DATE PROCESSING ----------------
# Trader timestamp (IST format: DD-MM-YYYY HH:MM)
trades['date'] = pd.to_datetime(
    trades['Timestamp IST'],
    dayfirst=True,
    format='mixed'
).dt.date

# Sentiment date already clean (YYYY-MM-DD)
sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date

# ---------------- MERGE ----------------
df = trades.merge(
    sentiment[['date', 'classification']],
    on='date',
    how='left'
)

print("\nMerged Data Sample:")
print(df[['Account', 'Coin', 'Closed PnL', 'classification']].head())

# ---------------- ANALYSIS ----------------
print("\nAverage PnL by Market Sentiment:")
print(df.groupby("classification")["Closed PnL"].mean())

print("\nTrade Count by Sentiment:")
print(df["classification"].value_counts())

# ---------------- VISUALIZATION ----------------
fear_pnl = df[df["classification"].str.contains("Fear", na=False)]["Closed PnL"]
greed_pnl = df[df["classification"].str.contains("Greed", na=False)]["Closed PnL"]

plt.figure()
plt.boxplot([fear_pnl, greed_pnl], labels=["Fear", "Greed"])
plt.title("Trader Profit/Loss: Fear vs Greed Market")
plt.ylabel("Closed PnL")
plt.show()
