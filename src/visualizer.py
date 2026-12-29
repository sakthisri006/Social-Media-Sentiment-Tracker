import os
import pandas as pd
import matplotlib.pyplot as plt


def generate_sentiment_charts(df: pd.DataFrame, output_path: str = "outputs/sentiment_report.png"):
    """Create and save a 2-panel chart: Sentiment Distribution and Daily Compound Trend."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Sentiment Distribution Bar Chart
    order = ["Positive", "Neutral", "Negative"]
    colors = ["#2ca02c", "#7f7f7f", "#d62728"]
    counts = [df[df["sentiment"] == label].shape[0] for label in order]

    bars = ax1.bar(order, counts, color=colors, width=0.55)
    ax1.set_title("Sentiment Distribution", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Number of Posts")
    for bar in bars:
        height = bar.get_height()
        ax1.annotate(
            f"{height}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )

    # Panel 2: Daily Average Compound Sentiment Trend
    if "date" in df.columns and df["date"].notna().any():
        daily = df.groupby("date")["compound"].mean().reset_index()
        ax2.plot(daily["date"].astype(str), daily["compound"], marker="o", color="#1f77b4", linewidth=2)
        ax2.axhline(0.05, color="green", linestyle="--", linewidth=1, label="Positive Threshold (+0.05)")
        ax2.axhline(-0.05, color="red", linestyle="--", linewidth=1, label="Negative Threshold (-0.05)")
        ax2.set_title("Daily Sentiment Trend (Compound Score)", fontsize=13, fontweight="bold")
        ax2.set_ylabel("Avg Compound Score (-1 to +1)")
        ax2.set_xlabel("Date")
        ax2.set_ylim(-1.0, 1.0)
        ax2.legend(loc="lower right", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No timestamp column available", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Chart saved successfully to '{output_path}'")
    plt.close()
