"""
============================================================
WEEK 2 LESSON 1 — Basic Embeddings (Concept Demo)
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT THIS SCRIPT DEMONSTRATES:
  - The difference between simple integer encoding and embeddings
  - How the Embedding layer works step by step
  - A minimal working example with a small toy dataset

This is a LEARNING demo — it uses a tiny dataset to make
concepts easy to understand. The full exercise is in:
  week2_word_embeddings.py

RUN THIS FILE:
  python Week_2/week2_lesson1_basic_embeddings.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense

print("=" * 60)
print("  WEEK 2 LESSON 1 — Embeddings Concept Demo")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)


# ─── Toy Dataset ─────────────────────────────────────────────────────────────
# Simple positive/negative sentences to demonstrate the concept

sentences = [
    "I love this movie",           # Positive
    "This film is amazing",        # Positive
    "Wonderful performance today", # Positive
    "I hate this movie",           # Negative
    "This film is terrible",       # Negative
    "What a horrible experience",  # Negative
    "Great story and acting",      # Positive
    "Worst film I have seen",      # Negative
]
labels = [1, 1, 1, 0, 0, 0, 1, 0]  # 1 = Positive, 0 = Negative

print("\n[DEMO] Toy Dataset:")
for sentence, label in zip(sentences, labels):
    sentiment = "Positive" if label == 1 else "Negative"
    print(f"  [{sentiment}] '{sentence}'")


# ─── Tokenize ────────────────────────────────────────────────────────────────
print("\n[STEP 1] Tokenizing the toy sentences...")
tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)
word_index = tokenizer.word_index

print(f"\n  Word → Number mapping:")
for word, idx in list(word_index.items())[:10]:
    print(f"    '{word}' → {idx}")

sequences = tokenizer.texts_to_sequences(sentences)
padded = pad_sequences(sequences, maxlen=6, padding="post")

print(f"\n  Padded sequences (maxlen=6):")
for i, (seq, sentence) in enumerate(zip(padded, sentences)):
    print(f"    {seq}  ← '{sentence}'")


# ─── What Are Embeddings? ─────────────────────────────────────────────────────
print("""
[CONCEPT] What Are Embeddings?

  Without embeddings (one-hot encoding):
    "I"       → [1, 0, 0, 0, 0, 0, 0, 0, ...]  ← 1 at position for "I"
    "love"    → [0, 1, 0, 0, 0, 0, 0, 0, ...]  ← 1 at position for "love"
    "hate"    → [0, 0, 1, 0, 0, 0, 0, 0, ...]  ← 1 at position for "hate"

    Problem: "love" and "hate" look equally different from each other
    as they do from "I". No semantic meaning.

  With embeddings (dense vectors):
    "I"       → [ 0.12, -0.34,  0.56, -0.78]  ← 4D vector (learned)
    "love"    → [ 0.89,  0.23, -0.45,  0.67]
    "hate"    → [-0.87, -0.21,  0.43, -0.65]  ← opposite direction to "love"!

    The model LEARNS that "love" and "hate" are opposites.
    These vector positions are NOT manually set — the model learns them!
""")


# ─── Build Mini Model ────────────────────────────────────────────────────────
print("[STEP 2] Building mini embedding model...")

VOCAB_SIZE = len(word_index) + 1  # +1 for the <OOV> token
EMBED_DIM = 4                     # Using 4D vectors for this demo

model = Sequential([
    Embedding(VOCAB_SIZE, EMBED_DIM, input_length=6),
    Flatten(),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")  # Binary: 0=negative, 1=positive
])

model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
model.summary()


# ─── Train ────────────────────────────────────────────────────────────────────
print("\n[STEP 3] Training the mini model...")
X = padded
y = np.array(labels)

history = model.fit(X, y, epochs=50, verbose=0)

# Show progress at key epochs
print(f"  Epoch  1 → accuracy: {history.history['accuracy'][0]:.4f}")
print(f"  Epoch 25 → accuracy: {history.history['accuracy'][24]:.4f}")
print(f"  Epoch 50 → accuracy: {history.history['accuracy'][49]:.4f}")


# ─── Show Learned Embeddings ─────────────────────────────────────────────────
print("\n[STEP 4] Examining learned word vectors...")

# Get the embedding weights
embeddings = model.layers[0].get_weights()[0]

print(f"\n  Word vectors learned by the model (4D each):")
interesting_words = ["love", "hate", "amazing", "terrible", "great", "horrible"]
for word in interesting_words:
    if word in word_index:
        idx = word_index[word]
        vector = embeddings[idx]
        print(f"    '{word}' → [{', '.join(f'{v:.3f}' for v in vector)}]")


# ─── Predict on New Sentences ────────────────────────────────────────────────
print("\n[STEP 5] Making predictions on new sentences...")

new_sentences = [
    "I really love this amazing film",    # Should be Positive
    "This is a terrible horrible movie",  # Should be Negative
    "Great story with wonderful acting",  # Should be Positive
]

new_sequences = tokenizer.texts_to_sequences(new_sentences)
new_padded = pad_sequences(new_sequences, maxlen=6, padding="post")
predictions = model.predict(new_padded, verbose=0)

print(f"\n  Predictions:")
for sentence, pred in zip(new_sentences, predictions):
    label = "Positive" if pred[0] > 0.5 else "Negative"
    confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
    print(f"    [{label} ({confidence:.0%} confident)] '{sentence}'")


print("\n" + "=" * 60)
print("  Lesson 1 complete!")
print("  Now run the full exercise: week2_word_embeddings.py")
print("\n  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
