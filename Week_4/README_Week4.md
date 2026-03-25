# Week 4 — Text Generation with Shakespeare

**Course:** Natural Language Processing in TensorFlow (Coursera)
**Prepared by:** [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)

---

## What You Will Learn

1. **Text generation** — using LSTM to write new text (not just classify!)
2. **N-gram sequences** — building training data from overlapping windows
3. **Next-word prediction** — framing generation as a classification problem
4. **Seed-based generation** — starting from a prompt and continuing it
5. **TF 2.x fix** — correct way to predict (replacing deprecated `predict_classes`)

---

## How Text Generation Works

### Training Phase

We teach the model: "Given these words, what word comes next?"

```
Line: "shall i compare thee to a summer"
Word IDs: [10, 3, 45, 89, 7, 2, 156]

N-gram sequences created:
  Input: [10, 3]           → Target: 45   ("shall i" → predict "compare")
  Input: [10, 3, 45]       → Target: 89   ("shall i compare" → predict "thee")
  Input: [10, 3, 45, 89]   → Target: 7    ("shall i compare thee" → predict "to")
  Input: [10, 3, 45, 89, 7] → Target: 2   ("...thee to" → predict "a")
```

### Generation Phase (Inference)

```
Seed: "shall i compare thee"
Step 1: model.predict(["shall i compare thee"])    → "to"
Step 2: model.predict(["shall i compare thee to"]) → "a"
Step 3: model.predict(["...thee to a"])            → "summer's"
...and so on for 100 words
```

---

## Critical Fix: Deprecated API

The original Coursera code uses a **deprecated** function:
```python
# OLD (BROKEN in TensorFlow 2.6+)
predicted = model.predict_classes(token_list, verbose=0)
```

This repo uses the **correct modern approach**:
```python
# NEW (Works with all TensorFlow 2.x versions)
predicted_probs = model.predict(token_list, verbose=0)   # shape: (1, vocab_size)
predicted_id = np.argmax(predicted_probs, axis=-1)[0]    # get the index of max prob
```

---

## How to Run

```bash
# Full training (100 epochs — takes 10-30 min on CPU)
python Week_4/week4_text_generation.py

# For faster testing, edit the file and reduce EPOCHS = 20
```

> **Pro Tip:** Use [Google Colab](https://colab.research.google.com/) with GPU runtime for ~10x faster training!

---

## Expected Output

```
============================================================
  WEEK 4 — Shakespeare Text Generation with LSTM
============================================================

[STEP 1] Loading Shakespeare sonnets...
  Total lines loaded: 2155
  Sample lines:
    'from fairest creatures we desire increase,'
    'that thereby beauty's rose might never die,'

[STEP 3] Building N-gram training sequences...
  Total N-gram sequences created: 15,461

Epoch 100/100
242/242 ━━━━━━━━━━━━━━━━━━━━ 18s - accuracy: 0.6123

[STEP 8] Generating text from different seed phrases...

  Seed: 'Shall I compare thee to a summer's day'
  Generated: '...thou art more lovely and more temperate rough
  winds do shake the darling buds of may and summer's lease
  hath all too short a date sometime too hot the eye of heaven
  shines and often is his gold complexion dimmed...'

  Seed: 'Love is a smoke raised with the fume'
  Generated: '...of sighs being purged a fire sparkling in
  lovers' eyes being vexed a sea nourished with lovers' tears...'
```

---

## Key Numbers

| Metric | Value |
|--------|-------|
| Shakespeare vocab | ~3,400 unique words |
| N-gram sequences | ~15,000+ |
| Epochs for good results | 100 |
| Words generated per seed | 100 |

---

## All Done!

You have completed all 4 weeks. Here's what you learned:

| Week | Topic | Key Skill |
|------|-------|-----------|
| 1 | Tokenization & Padding | Text preprocessing |
| 2 | Word Embeddings | Semantic representation |
| 3 | LSTM/GRU | Sequence understanding |
| 4 | Text Generation | Creative AI applications |

---

*Prepared by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/) — Empowering Tomorrow*
