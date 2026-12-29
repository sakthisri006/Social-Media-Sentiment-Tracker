import sys
import os
import pandas as pd
import streamlit as st

# Allow importing from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import clean_social_text, load_and_clean_data
from src.analyzer import SocialSentimentTracker

st.set_page_config(page_title="Social Media Sentiment Tracker", layout="wide")
st.title("Social Media Sentiment Tracker")
st.caption("Real-time NLP sentiment scoring and trend monitoring powered by VADER")

tracker = SocialSentimentTracker()

# Section 1: Live Single-Post Analyzer
st.subheader("1. Analyze a Live Social Media Post")
user_post = st.text_area(
    "Enter a tweet, caption, or comment:",
    "Loving the new update! The speed is incredible 🔥🚀",
)
if st.button("Analyze Sentiment"):
    cleaned = clean_social_text(user_post)
    result = tracker.score_text(cleaned)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Sentiment", result["sentiment"])
    col2.metric("Compound Score", result["compound"])
    col3.metric("Positive Ratio", f"{result['pos'] * 100:.1f}%")
    col4.metric("Negative Ratio", f"{result['neg'] * 100:.1f}%")

st.divider()

# Section 2: Batch CSV Tracker
st.subheader("2. Batch Social Media Dataset Tracker")
uploaded_file = st.file_uploader("Upload a CSV file (must contain a 'text' column)", type=["csv"])

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
    raw_df["cleaned_text"] = raw_df["text"].astype(str).apply(clean_social_text)
    if "timestamp" in raw_df.columns:
        raw_df["date"] = pd.to_datetime(raw_df["timestamp"], errors="coerce").dt.date
else:
    raw_df = load_and_clean_data("data/sample_posts.csv")
    st.info("Showing built-in sample dataset (`data/sample_posts.csv`). Upload your own CSV above to analyze custom data.")

scored_df = tracker.analyze_dataframe(raw_df)
metrics = tracker.get_summary_metrics(scored_df)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Posts", metrics["Total Posts"])
m2.metric("Positive", f"{metrics['Positive']} ({metrics['Positive (%)']}%)")
m3.metric("Neutral", metrics["Neutral"])
m4.metric("Negative", f"{metrics['Negative']} ({metrics['Negative (%)']}%)")

st.bar_chart(scored_df["sentiment"].value_counts())

if "date" in scored_df.columns and scored_df["date"].notna().any():
    st.subheader("Sentiment Trend Over Time")
    daily_trend = scored_df.groupby("date")["compound"].mean()
    st.line_chart(daily_trend)

st.subheader("Analyzed Posts Table")
st.dataframe(scored_df[["platform", "text", "sentiment", "compound"]] if "platform" in scored_df.columns else scored_df)

csv_export = scored_df.to_csv(index=False).encode("utf-8")
st.download_button("Download Scored CSV", csv_export, "scored_social_posts.csv", "text/csv")
