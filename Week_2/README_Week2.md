# Week 2 — Word Embeddings

**Course:** Natural Language Processing in TensorFlow (Coursera)
**Prepared by:** [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)

---

## What You Will Learn

1. **What word embeddings are** and why they're better than simple integers
2. **How to build** a text classification model with an Embedding layer
3. **Train/test splitting** — why you must NOT train on test data
4. **Model training and evaluation** with accuracy/loss metrics
5. **Visualizing** training progress with matplotlib

---

## Concepts Explained Simply

### Embeddings vs. Simple Tokenization

| Approach | "love" | "hate" | Relationship? |
|----------|--------|--------|---------------|
| Simple integer | `14` | `15` | No — just numbers |
| Embedding | `[0.89, 0.23, -0.45]` | `[-0.87, -0.21, 0.43]` | Yes — opposite directions! |

With embeddings, **the model learns that similar words have similar vectors**.

### How the Model Works

```
Input: "tech company launches new product"
   ↓ Tokenize
[45, 231, 89, 3, 711]
   ↓ Embedding Layer (word ID → 16D vector)
[[0.12, -0.34, ...], [0.89, 0.23, ...], ...]  ← shape: (5, 16)
   ↓ GlobalAveragePooling1D (average all vectors)
[0.34, -0.12, ...]  ← shape: (16,) — one vector for entire sentence
   ↓ Dense(24, relu)
[0.45, 0.0, 0.78, ...]  ← shape: (24,)
   ↓ Dense(6, softmax)
[0.01, 0.02, 0.03, 0.89, 0.03, 0.02]  ← probabilities for 6 categories
   ↓ argmax
Category 4 = "tech"  ✓
```

---

## Files

| File | Description |
|------|-------------|
| `week2_lesson1_basic_embeddings.py` | Concept demo with a tiny 8-sentence dataset |
| `week2_word_embeddings.py` | Full BBC news classification with embeddings |

## How to Run

```bash
# Learn the concept first (fast, ~10 seconds)
python Week_2/week2_lesson1_basic_embeddings.py

# Then run the full exercise (takes ~1-2 minutes)
python Week_2/week2_word_embeddings.py
```

---

## Expected Output (Full Exercise)

```
WEEK 2 — Word Embeddings for Text Classification
  Configuration:
    Vocabulary size  : 10,000
    Embedding dim    : 16
    Max sequence len : 120
    Training split   : 80%
    Epochs           : 30

[STEP 2] Splitting into train/test sets...
  Training samples : 1780
  Testing samples  : 445

Epoch 30/30
56/56 ━━━━━━━━━━━━━━━━━━━━ 0s 4ms/step - accuracy: 0.9567 - loss: 0.1234

  Final Results:
    Training accuracy  : 0.9567 (95.67%)
    Validation accuracy: 0.9123 (91.23%)
    Training loss      : 0.1234
    Validation loss    : 0.2456
```

---

## Next Step

Proceed to [Week 3 →](../Week_3/README_Week3.md) to learn about **Sequence Models (RNN, LSTM, GRU)**.
