"""
============================================================
WEEK 3 LESSON — LSTM vs GRU Comparison
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT THIS SCRIPT DOES:
  Compares three different sequence models side by side:
    1. Simple LSTM
    2. Simple GRU
    3. Bidirectional LSTM (more powerful)

  You will see how each model performs differently and
  understand the trade-offs between speed and accuracy.

KEY CONCEPT:
  LSTM  = Long Short-Term Memory
    - Has 3 gates: forget, input, output
    - Good at remembering long-range dependencies
    - Slower to train, usually more accurate

  GRU   = Gated Recurrent Unit
    - Has 2 gates: reset, update
    - Simpler than LSTM, faster to train
    - Often competitive with LSTM on smaller datasets

RUN THIS FILE:
  python Week_3/week3_lstm_gru_compare.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import sys
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Embedding, LSTM, GRU, Bidirectional, Dropout
)

# ─── Configuration ────────────────────────────────────────────────────────────
VOCAB_SIZE = 10000
EMBEDDING_DIM = 32
MAX_LENGTH = 100
EPOCHS = 5
NUM_SAMPLES = 40000     # Use 40K samples for a quick comparison

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
TWITTER_CSV_PATH = os.path.join(DATASET_DIR, "training_cleaned.csv")

print("=" * 60)
print("  WEEK 3 — LSTM vs GRU Comparison")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)


# ─── Load and Preprocess Data ────────────────────────────────────────────────
print("\n[STEP 1] Loading data and preprocessing...")
if not os.path.exists(TWITTER_CSV_PATH):
    print(f"  ERROR: Dataset not found. Run: python datasets/download_datasets.py")
    sys.exit(1)

sentences, labels = [], []
with open(TWITTER_CSV_PATH, "r", encoding="latin-1") as f:
    reader = csv.reader(f)
    for i, row in enumerate(reader):
        if i >= NUM_SAMPLES:
            break
        if len(row) >= 6:
            labels.append(0 if row[0] == "0" else 1)
            sentences.append(row[5])

split = int(len(sentences) * 0.8)
train_s, test_s = sentences[:split], sentences[split:]
train_l, test_l = np.array(labels[:split]), np.array(labels[split:])

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
tokenizer.fit_on_texts(train_s)

def prepare(texts):
    seq = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seq, maxlen=MAX_LENGTH, padding="post", truncating="post")

X_train = prepare(train_s)
X_test = prepare(test_s)
print(f"  Ready: {len(train_s):,} train, {len(test_s):,} test samples")


# ─── Define 3 Models ─────────────────────────────────────────────────────────
def build_lstm():
    """Simple LSTM model."""
    m = Sequential([
        Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
        LSTM(64),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    m.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return m

def build_gru():
    """Simple GRU model — faster than LSTM but often similar accuracy."""
    m = Sequential([
        Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
        GRU(64),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    m.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return m

def build_bilstm():
    """Bidirectional LSTM — reads sequence both ways for better context."""
    m = Sequential([
        Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),
        Bidirectional(LSTM(64)),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    m.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
    return m


# ─── Train and Compare All 3 ─────────────────────────────────────────────────
print(f"\n[STEP 2] Training all 3 models for {EPOCHS} epochs each...")
print("  (This compares LSTM, GRU, and Bidirectional LSTM side by side)\n")

results = {}

for name, build_fn in [("LSTM", build_lstm), ("GRU", build_gru), ("Bidirectional LSTM", build_bilstm)]:
    print(f"\n  ─── Training {name} ───")
    model = build_fn()
    start = time.time()

    history = model.fit(
        X_train, train_l,
        epochs=EPOCHS,
        validation_data=(X_test, test_l),
        batch_size=64,
        verbose=1
    )

    elapsed = time.time() - start
    _, val_acc = model.evaluate(X_test, test_l, verbose=0)

    results[name] = {
        "val_acc": val_acc,
        "time": elapsed,
        "history": history.history
    }
    print(f"  {name} → Validation Accuracy: {val_acc*100:.2f}%, Time: {elapsed:.0f}s")


# ─── Print Comparison Table ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  COMPARISON RESULTS")
print("=" * 60)
print(f"  {'Model':<22} {'Val Accuracy':>14} {'Training Time':>14}")
print(f"  {'-'*22} {'-'*14} {'-'*14}")
for name, data in results.items():
    print(f"  {name:<22} {data['val_acc']*100:>13.2f}% {data['time']:>13.0f}s")
print("=" * 60)


# ─── Plot Comparison ─────────────────────────────────────────────────────────
print("\n[STEP 3] Saving comparison plot...")

output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Week 3 — LSTM vs GRU vs Bidirectional LSTM\nKKR Gen AI Innovations | kkrgenaiinnovations.com",
             fontsize=13, fontweight="bold")

colors = ["blue", "green", "orange"]
for (name, data), color in zip(results.items(), colors):
    axes[0].plot(data["history"]["val_accuracy"], label=name, color=color)
    axes[1].plot(data["history"]["val_loss"], label=name, color=color)

axes[0].set_title("Validation Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].set_title("Validation Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(output_dir, "week3_model_comparison.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  Plot saved to: {plot_path}")


print("\n" + "=" * 60)
print("  KEY TAKEAWAYS:")
print("  1. GRU is faster to train than LSTM")
print("  2. Bidirectional LSTM is usually the most accurate")
print("  3. For most NLP tasks, Bidirectional LSTM is the best choice")
print("  4. Experiment with YOUR data to see what works best!")
print("=" * 60)
print("\n  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
