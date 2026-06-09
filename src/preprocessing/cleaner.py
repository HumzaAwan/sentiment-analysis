import re
import emoji
import pandas as pd
from typing import Optional


def clean_text(text: str) -> str:
    """Full cleaning pipeline for raw social media text."""
    if not isinstance(text, str):
        return ""

    # Convert emojis to text
    text = emoji.demojize(text, delimiters=(" ", " "))

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)

    # Remove @mentions and #hashtags
    text = re.sub(r'@\w+|#\w+', '', text)

    # Remove special characters, keep alphanumeric and spaces
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def clean_dataframe(df: pd.DataFrame, text_col: str = 'text', min_length: int = 5) -> pd.DataFrame:
    """Apply cleaning to a dataframe and remove invalid rows."""
    df = df.copy()
    df[text_col] = df[text_col].apply(clean_text)

    # Remove rows that are too short after cleaning
    df = df[df[text_col].str.len() >= min_length]

    # Remove duplicates
    df = df.drop_duplicates(subset=[text_col])

    df = df.reset_index(drop=True)
    return df
