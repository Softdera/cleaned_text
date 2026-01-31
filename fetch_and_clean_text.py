import re
import string
import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK resources
nltk.download("punkt")
nltk.download("stopwords")

def clean_text(text, stop_words):
    """
    Clean text by lowercasing, removing punctuation,
    tokenizing, and removing stopwords.
    """
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = word_tokenize(text)

    cleaned_tokens = [
        token for token in tokens
        if token.isalpha() and token not in stop_words
    ]

    return " ".join(cleaned_tokens)


def main():
    categories = ["sci.space", "rec.sport.baseball"]
    dataset = fetch_20newsgroups(subset="train", categories=categories)

    stop_words = set(stopwords.words("english"))

    cleaned_texts = []
    for text in dataset.data[:200]:
        cleaned_texts.append(clean_text(text, stop_words))

    df = pd.DataFrame({"cleaned_text": cleaned_texts})
    df.to_csv("cleaned_text_dataset.csv", index=False)

    print("cleaned_text_dataset.csv generated successfully.")


if __name__ == "__main__":
    main()
