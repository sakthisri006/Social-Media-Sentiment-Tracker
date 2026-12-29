# Core sentiment analysis package
import re
import pandas as pd


def clean_social_text(text: str) -> str:
    """Clean social media noise while retaining emojis, punctuation, and casing for VADER."""
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)
    # Remove @mentions
    text = re.sub(r"@\w+", "", text)
    # Strip '#' symbol but keep the hashtag word
    text = re.sub(r"#", "", text)
    # Normalize multiple spaces/newlines
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_clean_data(csv_path: str) -> pd.DataFrame:
    """Load social media CSV data, parse timestamps, and clean post text."""
    df = pd.read_csv(csv_path)

    if "text" not in df.columns:
        raise ValueError("Input CSV must contain a 'text' column.")

    df = df.dropna(subset=["text"]).copy()
    df["cleaned_text"] = df["text"].apply(clean_social_text)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["date"] = df["timestamp"].dt.date

    return df
