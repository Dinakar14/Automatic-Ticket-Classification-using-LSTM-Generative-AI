import re
import nltk
import numpy as np
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from nltk.tokenize import word_tokenize

# Required NLTK resources
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

def clean_text(text):
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text):
    if not text:
        return []
    return word_tokenize(text)

def build_vocab(texts, max_vocab_size):
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)
    return vocab

def encode_text(text, vocab, max_len):
    tokens = tokenize(text)
    encoded = [vocab.get(t, vocab["<UNK>"]) for t in tokens][:max_len]
    return encoded + [0] * (max_len - len(encoded))

def preprocess(data, max_vocab_size, max_seq_len):
    texts, labels = [], []

    for row in data:
        body = clean_text(row.get("body"))
        queue = row.get("queue")

        if body and queue:
            texts.append(body)
            labels.append(queue)

    vocab = build_vocab(texts, max_vocab_size)

    X = np.array([encode_text(t, vocab, max_seq_len) for t in texts])
    le = LabelEncoder()
    y = le.fit_transform(labels)

    return X, y, vocab, le
