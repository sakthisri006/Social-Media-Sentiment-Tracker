import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class SocialSentimentTracker:
    """Analyze and track sentiment across social media posts using VADER."""

    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()

    def score_text(self, text: str) -> dict:
        """Return VADER polarity scores and sentiment label for a single post."""
        scores = self.analyzer.polarity_scores(text)
        compound = scores["compound"]

        if compound >= 0.05:
            label = "Positive"
        elif compound <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        return {
            "neg": round(scores["neg"], 3),
            "neu": round(scores["neu"], 3),
            "pos": round(scores["pos"], 3),
            "compound": round(compound, 4),
            "sentiment": label,
        }

    def analyze_dataframe(self, df: pd.DataFrame, text_col: str = "cleaned_text") -> pd.DataFrame:
        """Apply sentiment scoring across an entire DataFrame of posts."""
        results = df[text_col].apply(self.score_text).apply(pd.Series)
        return pd.concat([df.reset_index(drop=True), results], axis=1)

    @staticmethod
    def get_summary_metrics(df: pd.DataFrame) -> dict:
        """Compute aggregate sentiment distribution and average compound score."""
        total = len(df)
        counts = df["sentiment"].value_counts().to_dict()

        return {
            "Total Posts": total,
            "Positive": counts.get("Positive", 0),
            "Neutral": counts.get("Neutral", 0),
            "Negative": counts.get("Negative", 0),
            "Positive (%)": round((counts.get("Positive", 0) / total) * 100, 1) if total else 0.0,
            "Negative (%)": round((counts.get("Negative", 0) / total) * 100, 1) if total else 0.0,
            "Avg Compound Score": round(float(df["compound"].mean()), 4) if total else 0.0,
        }
