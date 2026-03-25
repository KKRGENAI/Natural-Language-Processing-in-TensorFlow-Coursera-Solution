# Week 3 — Sequence Models (RNN, LSTM, GRU)

**Course:** Natural Language Processing in TensorFlow (Coursera)
**Prepared by:** [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)

---

## What You Will Learn

1. **Why word order matters** — the limitation of GlobalAveragePooling
2. **LSTM** — Long Short-Term Memory networks
3. **GRU** — Gated Recurrent Units (a simpler, faster alternative)
4. **Bidirectional LSTM** — reading sequences forward AND backward
5. **Dropout** — preventing overfitting in sequence models

---

## Why Sequence Models?

### The Problem with Week 2's Approach

```
Sentence A: "This movie is not bad"   → Label: Positive
Sentence B: "This movie is bad"       → Label: Negative
```

Using `GlobalAveragePooling1D` (Week 2), we AVERAGE all word vectors.
Both sentences have nearly the same words → nearly the same average → wrong prediction!

### The LSTM Solution

LSTM reads words **one at a time, in order**, and maintains a "memory" of what it read:

```
Step 1: Read "This"     → memory: [0.1, 0.0, ...]
Step 2: Read "movie"    → memory: [0.2, 0.3, ...]
Step 3: Read "is"       → memory: [0.2, 0.3, ...]  (barely changes)
Step 4: Read "not"      → memory: [0.1, -0.4, ...]  ← "not" triggers a shift!
Step 5: Read "bad"      → memory: [0.3, -0.1, ...]  ← "not bad" = somewhat positive
```

---

## Model Architecture

### Simple LSTM
```
Embedding → LSTM(64) → Dense(32, relu) → Dense(1, sigmoid)
```

### Bidirectional LSTM (Best Performance)
```
Embedding → BiLSTM(64) → BiLSTM(32) → Dropout(0.2) → Dense(64, relu) → Dense(1, sigmoid)
```

---

## Files

| File | Description |
|------|-------------|
| `week3_sentiment_rnns.py` | Full sentiment analysis with Bidirectional LSTM |
| `week3_lstm_gru_compare.py` | Side-by-side comparison of LSTM, GRU, BiLSTM |

## How to Run

```bash
# Full exercise (takes 5-15 min on CPU)
python Week_3/week3_sentiment_rnns.py

# Model comparison (takes 3-8 min)
python Week_3/week3_lstm_gru_compare.py
```

---

## Expected Output

```
WEEK 3 SUMMARY — Results
  Model type         : Bidirectional LSTM
  Training samples   : 128,000
  Training accuracy  : 89.12%
  Validation accuracy: 83.56%

Custom Sentence Predictions:
  Sentence                                                Sentiment    Confidence
  ------------------------------------------------------- ------------ ----------
  I absolutely love this product, it is fantastic!        Positive     94%
  This is terrible, I hate it so much                     Negative     97%
  Not bad, could be better but I am somewhat satisfied    Positive     61%
```

---

## Model Comparison Table

| Model | Val Accuracy | Training Time |
|-------|-------------|---------------|
| Simple LSTM | ~82% | ~60s |
| GRU | ~81% | ~45s |
| Bidirectional LSTM | ~85% | ~90s |

---

## Next Step

Proceed to [Week 4 →](../Week_4/README_Week4.md) to learn **Text Generation with Shakespeare** using LSTMs.
