import torch
from sklearn.model_selection import train_test_split

from data_loader import load_data
from preprocessing import preprocess
from model import TicketLSTM
from train import train_model
from evaluate import evaluate
from gemini_reply import generate_reply
from config import *

# Load dataset
data = load_data()

# LIMIT DATASET SIZE (CRITICAL FIX)
data = data.shuffle(seed=42).select(range(MAX_SAMPLES))

# Preprocess
X, y, vocab, le = preprocess(
    data,
    MAX_VOCAB_SIZE,
    MAX_SEQ_LEN
)

# Train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Model
model = TicketLSTM(
    vocab_size=len(vocab),
    embed_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    output_dim=len(le.classes_)
)

# Train
model = train_model(
    model,
    X_train,
    y_train,
    EPOCHS,
    BATCH_SIZE,
    LR
)

# Evaluate
evaluate(model, X_val, y_val, le)

# Sample prediction + Gemini reply
sample_text = data[0]["body"]
sample_encoded = torch.LongTensor(
    [X_val[0]]
)

pred = model(sample_encoded).argmax(dim=1).item()
queue = le.inverse_transform([pred])[0]

print("\nPredicted Queue:", queue)
print("\nGemini Reply:\n", generate_reply(sample_text, queue))
