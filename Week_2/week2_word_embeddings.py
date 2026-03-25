"""
============================================================
WEEK 2 — Word Embeddings for Text Classification
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT YOU WILL LEARN:
  - What word embeddings are and why they're better than simple tokenization
  - How to build a classification model using the Embedding layer
  - How to split data into training and test sets
  - How to train and evaluate the model
  - How to visualize training accuracy and loss

DATASET:
  - BBC News articles (same as Week 1)
  - 2,225 articles → 80% train (1780), 20% test (445)

KEY CONCEPT — EMBEDDINGS:
  In Week 1, "football" = 231 (just a number).
  With embeddings, "football" = [0.12, -0.34, 0.89, ...] (a vector of floats)

  Why? Because similar words get similar vectors:
    "football" ≈ [0.12, -0.34, 0.89]
    "soccer"   ≈ [0.11, -0.31, 0.87]  ← very similar!
    "cooking"  ≈ [-0.78, 0.45, -0.12] ← very different

  This helps the model understand that football and soccer are related.

RUN THIS FILE:
  python Week_2/week2_word_embeddings.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Embedding, GlobalAveragePooling1D, Flatten
)

# ─── Configuration ────────────────────────────────────────────────────────────
# These are the hyperparameters you can tune to improve performance

VOCAB_SIZE = 10000        # Maximum vocabulary size (top 10,000 most common words)
EMBEDDING_DIM = 16        # Each word represented as a 16-dimensional vector
MAX_LENGTH = 120          # Maximum sequence length (truncate/pad to this)
TRUNC_TYPE = "post"       # Truncate from the end
PADDING_TYPE = "post"     # Add padding zeros at the end
OOV_TOKEN = "<OOV>"       # Token for unknown words
TRAINING_SPLIT = 0.8      # 80% of data for training, 20% for testing
EPOCHS = 30               # Number of training epochs

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
BBC_CSV_PATH = os.path.join(DATASET_DIR, "bbc-text.csv")

print("=" * 60)
print("  WEEK 2 — Word Embeddings for Text Classification")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)
print(f"\n  Configuration:")
print(f"    Vocabulary size  : {VOCAB_SIZE:,}")
print(f"    Embedding dim    : {EMBEDDING_DIM}")
print(f"    Max sequence len : {MAX_LENGTH}")
print(f"    Training split   : {TRAINING_SPLIT:.0%}")
print(f"    Epochs           : {EPOCHS}")


# ─── STEP 1: Load Dataset ─────────────────────────────────────────────────────
print(f"\n[STEP 1] Loading BBC dataset...")
if not os.path.exists(BBC_CSV_PATH):
    print(f"  ERROR: Dataset not found. Run: python datasets/download_datasets.py")
    sys.exit(1)

sentences = []
labels = []

with open(BBC_CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    next(reader)  # Skip header
    for row in reader:
        labels.append(row[0])
        sentences.append(row[1])

print(f"  Loaded {len(sentences):,} articles with {len(set(labels))} categories")


# ─── STEP 2: Split into Train and Test ───────────────────────────────────────
print(f"\n[STEP 2] Splitting into train/test sets...")

split_index = int(len(sentences) * TRAINING_SPLIT)

train_sentences = sentences[:split_index]
test_sentences = sentences[split_index:]
train_labels = labels[:split_index]
test_labels = labels[split_index:]

print(f"  Training samples : {len(train_sentences)}")
print(f"  Testing samples  : {len(test_sentences)}")


# ─── STEP 3: Tokenize ────────────────────────────────────────────────────────
print(f"\n[STEP 3] Tokenizing text...")

tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token=OOV_TOKEN)
tokenizer.fit_on_texts(train_sentences)  # Only fit on TRAINING data!
# Important: We don't include test data in the vocabulary
# This tests how the model handles unseen words

word_index = tokenizer.word_index
print(f"  Vocabulary built with {min(len(word_index), VOCAB_SIZE):,} words")


# ─── STEP 4: Convert to Sequences and Pad ────────────────────────────────────
print(f"\n[STEP 4] Converting to padded sequences...")

train_sequences = tokenizer.texts_to_sequences(train_sentences)
train_padded = pad_sequences(
    train_sequences,
    maxlen=MAX_LENGTH,
    padding=PADDING_TYPE,
    truncating=TRUNC_TYPE
)

test_sequences = tokenizer.texts_to_sequences(test_sentences)
test_padded = pad_sequences(
    test_sequences,
    maxlen=MAX_LENGTH,
    padding=PADDING_TYPE,
    truncating=TRUNC_TYPE
)

print(f"  Train padded shape: {train_padded.shape}")
print(f"  Test padded shape : {test_padded.shape}")


# ─── STEP 5: Encode Labels ───────────────────────────────────────────────────
print(f"\n[STEP 5] Encoding labels...")

label_tokenizer = Tokenizer()
label_tokenizer.fit_on_texts(labels)

# Convert to arrays (subtract 1 so labels start at 0)
train_label_seq = np.array(label_tokenizer.texts_to_sequences(train_labels))
test_label_seq = np.array(label_tokenizer.texts_to_sequences(test_labels))

label_map = label_tokenizer.word_index
print(f"  Label mapping: {label_map}")


# ─── STEP 6: Build the Model ─────────────────────────────────────────────────
print(f"\n[STEP 6] Building the model...")
print("""
  Model Architecture:
  ┌─────────────────────────────────────────────────────────┐
  │  Input: sequence of word IDs (length 120)               │
  │                        ↓                                │
  │  Embedding(10000, 16)  — word ID → 16-dim vector        │
  │                        ↓                                │
  │  GlobalAveragePooling1D — average all word vectors      │
  │                        ↓                                │
  │  Dense(24, relu)       — learn patterns                 │
  │                        ↓                                │
  │  Dense(6, softmax)     — output probabilities per class │
  └─────────────────────────────────────────────────────────┘
""")

num_classes = len(label_map) + 1  # +1 because label tokenizer starts at 1

model = Sequential([
    # Embedding layer: converts word IDs to dense vectors
    # Input: (batch_size, MAX_LENGTH)     → each word ID
    # Output: (batch_size, MAX_LENGTH, EMBEDDING_DIM) → each word as a vector
    Embedding(VOCAB_SIZE, EMBEDDING_DIM, input_length=MAX_LENGTH),

    # Average all word vectors → one vector per article
    GlobalAveragePooling1D(),

    # Fully connected layers for classification
    Dense(24, activation="relu"),
    Dense(num_classes, activation="softmax")  # 6 output nodes (1 per class)
])

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()


# ─── STEP 7: Train the Model ─────────────────────────────────────────────────
print(f"\n[STEP 7] Training the model for {EPOCHS} epochs...")
print("  (This should take about 30-60 seconds on CPU)")
print()

history = model.fit(
    train_padded,
    train_label_seq,
    epochs=EPOCHS,
    validation_data=(test_padded, test_label_seq),
    verbose=1
)


# ─── STEP 8: Evaluate ────────────────────────────────────────────────────────
print(f"\n[STEP 8] Evaluating model performance...")
train_loss, train_acc = model.evaluate(train_padded, train_label_seq, verbose=0)
test_loss, test_acc = model.evaluate(test_padded, test_label_seq, verbose=0)

print(f"\n  Final Results:")
print(f"    Training accuracy  : {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"    Validation accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"    Training loss      : {train_loss:.4f}")
print(f"    Validation loss    : {test_loss:.4f}")


# ─── STEP 9: Plot Training History ───────────────────────────────────────────
print(f"\n[STEP 9] Saving training plots...")

output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Week 2 — Word Embeddings Training Results\nKKR Gen AI Innovations | kkrgenaiinnovations.com",
             fontsize=13, fontweight="bold")

# Accuracy plot
axes[0].plot(history.history["accuracy"], label="Training Accuracy", color="blue")
axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy", color="orange")
axes[0].set_title("Model Accuracy Over Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history["loss"], label="Training Loss", color="blue")
axes[1].plot(history.history["val_loss"], label="Validation Loss", color="orange")
axes[1].set_title("Model Loss Over Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(output_dir, "week2_training_history.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  Plot saved to: {plot_path}")


# ─── STEP 10: Summary ────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WEEK 2 SUMMARY — Results")
print("=" * 60)
print(f"  Model type         : Embedding + GlobalAveragePooling")
print(f"  Vocabulary size    : {VOCAB_SIZE:,}")
print(f"  Embedding dimension: {EMBEDDING_DIM}")
print(f"  Training accuracy  : {train_acc*100:.2f}%")
print(f"  Validation accuracy: {test_acc*100:.2f}%")
print(f"  Training plot saved: outputs/week2_training_history.png")
print("=" * 60)
print("\n  Week 2 complete! Move to Week 3 next.")
print("\n  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
