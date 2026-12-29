import os
from src.preprocess import load_and_clean_data
from src.analyzer import SocialSentimentTracker
from src.visualizer import generate_sentiment_charts


def main():
    input_csv = "data/sample_posts.csv"
    output_csv = "outputs/scored_posts.csv"
    output_chart = "outputs/sentiment_report.png"

    print("=== Social Media Sentiment Tracker ===")
    df = load_and_clean_data(input_csv)

    tracker = SocialSentimentTracker()
    scored_df = tracker.analyze_dataframe(df)
    summary = tracker.get_summary_metrics(scored_df)

    print("\n--- Sentiment Summary Report ---")
    for key, value in summary.items():
        print(f"{key:<22}: {value}")

    os.makedirs("outputs", exist_ok=True)
    scored_df.to_csv(output_csv, index=False)
    print(f"\nScored dataset saved to '{output_csv}'")

    generate_sentiment_charts(scored_df, output_chart)


if __name__ == "__main__":
    main()
