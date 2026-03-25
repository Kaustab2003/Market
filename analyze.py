import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("--- Part A: Data Preparation ---")

# Load data
try:
    df_trades = pd.read_csv("historical_data.csv")
    df_fg = pd.read_csv("fear_greed_index.csv")
    
    # Clean Market Data
    df_trades["Timestamp IST"] = pd.to_datetime(df_trades["Timestamp IST"], format="mixed", dayfirst=True)
    df_trades["Date"] = df_trades["Timestamp IST"].dt.date
    df_trades["Closed PnL"] = pd.to_numeric(df_trades["Closed PnL"], errors="coerce").fillna(0)
    df_trades["Size USD"] = pd.to_numeric(df_trades["Size USD"], errors="coerce").fillna(0)
    df_trades["Fee"] = pd.to_numeric(df_trades["Fee"], errors="coerce").fillna(0)
    df_trades["Is_Win"] = df_trades["Closed PnL"] > 0
    
    # Check for missing/duplicates
    print(f"Trades Data -> Rows: {len(df_trades)}, Columns: {len(df_trades.columns)}")
    print(f"Missing Values:\n{df_trades.isnull().sum().max()} max in any column")
    
    # Prepare Fear Greed Data
    df_fg.rename(columns={'date': 'Date', 'classification': 'Classification'}, inplace=True)
    if 'Date' in df_fg.columns:
        df_fg["Date"] = pd.to_datetime(df_fg["Date"], format="mixed").dt.date
    
    # Merge datasets
    df = pd.merge(df_trades, df_fg, on="Date", how="inner")
    
    print("\n--- Summary of Merged Data ---")
    print(df.head())
    
    # Create required metrics
    daily_metrics = df.groupby(["Account", "Date", "Classification"]).agg(
        Total_PnL=("Closed PnL", "sum"),
        Total_Trades=("Order ID", "count"),
        Win_Rate=("Is_Win", "mean"),
        Avg_Trade_Size=("Size USD", "mean"),
        Total_Fee=("Fee", "sum")
    ).reset_index()
    
    print("\n--- Part B: Analysis ---")
    
    # 1. Performance differs between Fear vs Greed days
    sentiment_perf = daily_metrics.groupby("Classification").agg(
        Avg_PnL=("Total_PnL", "mean"),
        Avg_Win_Rate=("Win_Rate", "mean"),
        Avg_Trades_Per_Day=("Total_Trades", "mean"),
        Avg_Size=("Avg_Trade_Size", "mean")
    )
    print("\nPerformance by Sentiment:")
    print(sentiment_perf)
    
    # 2. Segments: Frequent vs Infrequent
    # define frequent > 10 trades a day
    daily_metrics["Trader_Type"] = daily_metrics["Total_Trades"].apply(lambda x: "Frequent (>10)" if x > 10 else "Infrequent (<=10)")
    segment_perf = daily_metrics.groupby(["Trader_Type", "Classification"]).agg(
        Avg_PnL=("Total_PnL", "mean"),
        Avg_Win_Rate=("Win_Rate", "mean")
    )
    print("\nPerformance by Trader Segment & Sentiment:")
    print(segment_perf)
    
    # Generative visualizations
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=daily_metrics, x="Classification", y="Avg_Trade_Size")
    plt.title("Average Trade Size (USD) by Market Sentiment")
    plt.savefig("trade_size_sentiment.png")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=daily_metrics, x="Trader_Type", y="Win_Rate", hue="Classification")
    plt.title("Win Rate by Trader Type & Sentiment")
    plt.savefig("win_rate_segment.png")
    
    print("\nCharts saved as 'trade_size_sentiment.png' and 'win_rate_segment.png'.")
    print("Project executed successfully!")
    
except Exception as e:
    print(f"Error executing analysis: {e}")
