# Social Media Sentiment Tracker

**Intern ID:** CIS996

An NLP-powered social media monitoring and sentiment tracking system built in Python using VADER Sentiment Analysis and Streamlit. It cleans raw social media posts, scores emotional polarity, tracks daily sentiment shifts, and provides an interactive web dashboard.

## Project Structure
```text
Social-media-sentiment-tracker/
├── data/
│   └── sample_posts.csv       # Sample multi-platform social media dataset
├── src/
│   ├── __init__.py
│   ├── preprocess.py          # URL, mention, and hashtag noise cleaning
│   ├── analyzer.py            # VADER polarity scoring & sentiment classification
│   └── visualizer.py          # Distribution and time-series trend charts
├── app/
│   └── dashboard.py           # Interactive Streamlit web dashboard
├── main.py                    # CLI pipeline runner
├── requirements.txt           # Project dependencies
└── README.md
