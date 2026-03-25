# Week 1 — Tokenization & Text Preprocessing

**Course:** Natural Language Processing in TensorFlow (Coursera)
**Prepared by:** [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)

---

## What You Will Learn

By the end of Week 1, you will understand:

1. **Why text needs preprocessing** before feeding it into an ML model
2. **Stopword removal** — filtering out meaningless common words
3. **Tokenization** — converting words into numbers
4. **Padding** — making all sequences the same length
5. **Label encoding** — converting category names to numbers

---

## Concepts Explained Simply

### What is Tokenization?
A computer cannot understand words — it only understands numbers.
Tokenization converts each unique word into a unique number.

```
"I love football"  →  [3, 14, 231]
"I love cricket"   →  [3, 14, 88]
```

### What is OOV (Out of Vocabulary)?
If the model encounters a word it was never trained on, it needs a fallback.
`<OOV>` is that fallback — it stands for "unknown word".

```
Training vocabulary: ["football", "cricket", "tennis"]
New word "badminton" → replaced with <OOV> token
```

### What is Padding?
Different articles have different lengths. Neural networks need **fixed-size inputs**.
Padding adds zeros to shorter sequences until they match the longest one.

```
Article 1 (length 5): [12, 45, 231, 89, 0]    ← 1 zero added
Article 2 (length 3): [88, 19, 44, 0, 0]       ← 2 zeros added
Article 3 (length 5): [7, 23, 91, 45, 231]     ← no change needed
```

---

## How to Run

```bash
# From the project root folder
python Week_1/week1_bbc_text_classification.py
```

---

## Expected Output

```
============================================================
  WEEK 1 — BBC News Text Classification
  KKR Gen AI Innovations | kkrgenaiinnovations.com
============================================================

[STEP 1] Checking dataset...
  Dataset found: datasets/bbc-text.csv

[STEP 2] Loading and cleaning BBC news data...
  Total articles loaded: 2225
  Categories found: {'sport', 'business', 'politics', 'tech', 'entertainment'}
  Sample original label: 'tech'
  Sample cleaned text (first 100 chars):
  'tv future hands viewers home theatre systems plasma high-definition...'

[STEP 3] Tokenizing text (word → number)...
  Total unique words in vocabulary: 29,714
  '<OOV>' token index: 1
  Sample word→index mappings:
    '<OOV>' → 1
    'said' → 2
    'mr' → 3
    'year' → 4
    'new' → 5

[STEP 4] Converting texts to sequences...
  First article as a number sequence (first 10 values):
  [53, 154, 712, 1203, 89, 445, 231, 19, 88, 371]...

[STEP 5] Padding sequences to equal length...
  Padded sequences shape: (2225, 2442)
    → 2225 articles, each padded to 2442 numbers
  First padded sequence (last 10 values showing padding zeros):
  [14  3 45  0  0  0  0  0  0  0]

[STEP 6] Encoding category labels...
  Label mapping (category → number):
    'business' → 1
    'entertainment' → 2
    'politics' → 3
    'sport' → 4
    'tech' → 5

  First 5 article labels as numbers: [5, 4, 3, 1, 2]
  Corresponding categories: ['tech', 'sport', 'politics', 'business', 'entertainment']

============================================================
  WEEK 1 SUMMARY — Results
============================================================
  Articles loaded          : 2,225
  Unique words (vocabulary): 29,714
  Padded sequence shape    : (2225, 2442)
  Number of categories     : 5
  Category labels          : ['business', 'entertainment', 'politics', 'sport', 'tech']
============================================================
```

---

## Key Numbers to Remember

| Metric | Value |
|--------|-------|
| Total articles | 2,225 |
| Unique vocabulary (after stopword removal) | ~29,714 |
| Padded sequence length | 2,442 |
| Number of categories | 5 |

---

## Next Step

Proceed to [Week 2 →](../Week_2/README_Week2.md) to learn about **Word Embeddings**.
