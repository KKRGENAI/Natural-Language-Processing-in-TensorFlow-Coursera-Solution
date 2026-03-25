"""
============================================================
WEEK 3 — Sentiment Analysis with RNNs (LSTM & GRU)
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT YOU WILL LEARN:
  - Why sequence models (RNN, LSTM, GRU) are better than embeddings alone
  - How LSTM remembers context over long sequences
  - How to train an LSTM on Twitter sentiment data
  - How to compare LSTM vs GRU performance
  - How to use Bidirectional LSTM for better accuracy

THE KEY PROBLEM WITH BASIC EMBEDDINGS (Week 2):
  "I love this movie, it is not bad" → Positive
  "I love this movie, it is bad"     → Negative

  Basic embeddings + averaging LOSE the word ORDER.
  Both sentences have almost the same word vectors!
  LSTM/GRU remember ORDER → they read left-to-right and
  remember "not" before "bad", changing the meaning.

DATASET:
  - Twitter sentiment dataset (1.6 million tweets)
  - Labels: 0 = Negative, 4 = Positive (we convert 4 → 1)
  - We use 160,000 samples to keep training time reasonable

RUN THIS FILE:
  python Week_3/week3_sentiment_rnns.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Embedding, LSTM, GRU, Bidirectional, Dropout, GlobalAveragePooling1D
)

# ─── Configuration ────────────────────────────────────────────────────────────
VOCAB_SIZE = 10000      # Top 10,000 most common words
EMBEDDING_DIM = 64      # 64-dimensional word vectors
MAX_LENGTH = 120        # Truncate/pad tweets to 120 words
TRUNC_TYPE = "post"
PADDING_TYPE = "post"
OOV_TOKEN = "<OOV>"
TRAINING_SPLIT = 0.8
EPOCHS = 10
NUM_SAMPLES = 160000    # Use 160K of 1.6M tweets for speed

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
TWITTER_CSV_PATH = os.path.join(DATASET_DIR, "training_cleaned.csv")

print("=" * 60)
print("  WEEK 3 — Sentiment Analysis with LSTM/GRU")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)
print(f"\n  Configuration:")
print(f"    Vocabulary size  : {VOCAB_SIZE:,}")
print(f"    Embedding dim    : {EMBEDDING_DIM}")
print(f"    Max sequence len : {MAX_LENGTH}")
print(f"    Samples used     : {NUM_SAMPLES:,}")
print(f"    Epochs           : {EPOCHS}")


# ─── STEP 1: Load Dataset ─────────────────────────────────────────────────────
print(f"\n[STEP 1] Loading Twitter sentiment dataset...")
if not os.path.exists(TWITTER_CSV_PATH):
    print(f"  ERROR: Dataset not found. Run: python datasets/download_datasets.py")
    sys.exit(1)

sentences = []
labels = []

with open(TWITTER_CSV_PATH, "r", encoding="latin-1") as f:
    reader = csv.reader(f)
    for i, row in enumerate(reader):
        if i >= NUM_SAMPLES:
            break
        if len(row) >= 6:
            # Column 0 = sentiment (0=negative, 4=positive)
            # Column 5 = tweet text
            label = 0 if row[0] == "0" else 1  # Convert 4 → 1
            text = row[5]
            sentences.append(text)
            labels.append(label)

print(f"  Loaded {len(sentences):,} tweets")
print(f"  Positive tweets: {sum(labels):,} ({sum(labels)/len(labels)*100:.1f}%)")
print(f"  Negative tweets: {len(labels)-sum(labels):,} ({(1-sum(labels)/len(labels))*100:.1f}%)")
print(f"\n  Sample tweet (positive): '{sentences[0]}'")
print(f"  Sample tweet (negative): '{next(s for s, l in zip(sentences, labels) if l == 0)}'")


# ─── STEP 2: Split Data ───────────────────────────────────────────────────────
print(f"\n[STEP 2] Splitting into train/test sets ({TRAINING_SPLIT:.0%}/{1-TRAINING_SPLIT:.0%})...")
split_index = int(len(sentences) * TRAINING_SPLIT)

train_sentences = sentences[:split_index]
test_sentences = sentences[split_index:]
train_labels = np.array(labels[:split_index])
test_labels = np.array(labels[split_index:])

print(f"  Training samples: {len(train_sentences):,}")
print(f"  Testing samples : {len(test_sentences):,}")


# ─── STEP 3: Tokenize ────────────────────────────────────────────────────────
print(f"\n[STEP 3] Building vocabulary and tokenizing...")

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN)
tokenizer.fit_on_texts(train_sentences)

train_sequences = tokenizer.texts_to_sequences(train_sentences)
train_padded = pad_sequences(
    train_sequences, maxlen=MAX_LENGTH,
    padding=PADDING_TYPE, truncating=TRUNC_TYPE
)

test_sequences = tokenizer.texts_to_sequences(test_sentences)
test_padded = pad_sequences(
    test_sequences, maxlen=MAX_LENGTH,
    padding=PADDING_TYPE, truncating=TRUNC_TYPE
)

print(f"  Vocabulary size     : {VOCAB_SIZE:,}")
print(f"  Train padded shape  : {train_padded.shape}")
print(f"  Test padded shape   : {test_padded.shape}")


# ─── STEP 4: Build LSTM Model ─────────────────────────────────────────────────
print(f"\n[STEP 4] Building Bidirectional LSTM model...")
print("""
  Why Bidirectional LSTM?
  ─────────────────────────────────────────────────────────
  Normal LSTM reads left → right:
    "I love this"  reads: I → love → this

  Bidirectional LSTM reads BOTH ways:
    Forward  (→): I → love → this
    Backward (←): this → love → I

  This gives the model more context and improves accuracy!
  ─────────────────────────────────────────────────────────
""")

model = Sequential([
    # Word embeddings
    Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),

    # Bidirectional LSTM — reads sequence both forward and backward
    Bidirectional(LSTM(64, return_sequences=True)),

    # Dropout — prevents overfitting (randomly disables 20% of neurons during training)
    Dropout(0.2),

    # Second LSTM layer
    Bidirectional(LSTM(32)),

    # Dense layers for final classification
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(1, activation="sigmoid")  # Output: 0=Negative, 1=Positive
])

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()


# ─── STEP 5: Train the Model ─────────────────────────────────────────────────
print(f"\n[STEP 5] Training Bidirectional LSTM for {EPOCHS} epochs...")
print("  (This may take 5-15 minutes on CPU — use Google Colab with GPU for speed)")
print()

history = model.fit(
    train_padded,
    train_labels,
    epochs=EPOCHS,
    validation_data=(test_padded, test_labels),
    batch_size=64,
    verbose=1
)


# ─── STEP 6: Evaluate ────────────────────────────────────────────────────────
print(f"\n[STEP 6] Final evaluation...")
train_loss, train_acc = model.evaluate(train_padded, train_labels, verbose=0)
test_loss, test_acc = model.evaluate(test_padded, test_labels, verbose=0)

print(f"\n  Final Results:")
print(f"    Training accuracy  : {train_acc*100:.2f}%")
print(f"    Validation accuracy: {test_acc*100:.2f}%")


# ─── STEP 7: Test on New Tweets ──────────────────────────────────────────────
print(f"\n[STEP 7] Testing on custom sentences...")

test_texts = [
    "I absolutely love this product, it is fantastic!",
    "This is terrible, I hate it so much",
    "Not bad, could be better but I am somewhat satisfied",
    "Amazing experience, will definitely recommend to everyone",
    "Worst purchase I have ever made, complete waste of money",
]

test_sequences_new = tokenizer.texts_to_sequences(test_texts)
test_padded_new = pad_sequences(test_sequences_new, maxlen=MAX_LENGTH, padding=PADDING_TYPE)
predictions = model.predict(test_padded_new, verbose=0)

print("\n  Custom Sentence Predictions:")
print(f"  {'Sentence':<55} {'Sentiment':<12} {'Confidence'}")
print(f"  {'-'*55} {'-'*12} {'-'*10}")
for text, pred in zip(test_texts, predictions):
    score = pred[0]
    sentiment = "Positive" if score > 0.5 else "Negative"
    confidence = max(score, 1 - score)
    display_text = text[:52] + "..." if len(text) > 52 else text
    print(f"  {display_text:<55} {sentiment:<12} {confidence:.0%}")


# ─── STEP 8: Plot Results ────────────────────────────────────────────────────
print(f"\n[STEP 8] Saving training plots...")

output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Week 3 — Bidirectional LSTM Training Results\nKKR Gen AI Innovations | kkrgenaiinnovations.com",
             fontsize=13, fontweight="bold")

axes[0].plot(history.history["accuracy"], label="Training", color="blue")
axes[0].plot(history.history["val_accuracy"], label="Validation", color="orange")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["loss"], label="Training", color="blue")
axes[1].plot(history.history["val_loss"], label="Validation", color="orange")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(output_dir, "week3_lstm_training.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  Plot saved to: {plot_path}")


# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WEEK 3 SUMMARY — Results")
print("=" * 60)
print(f"  Model type         : Bidirectional LSTM")
print(f"  Training samples   : {len(train_sentences):,}")
print(f"  Training accuracy  : {train_acc*100:.2f}%")
print(f"  Validation accuracy: {test_acc*100:.2f}%")
print(f"  Plot saved         : outputs/week3_lstm_training.png")
print("=" * 60)
print("\n  Week 3 complete! Move to Week 4 next.")
print("\n  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
