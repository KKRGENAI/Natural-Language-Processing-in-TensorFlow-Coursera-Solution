"""
============================================================
WEEK 1 — BBC News Text Classification
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT YOU WILL LEARN:
  - How to load and clean real text data (BBC news articles)
  - How to remove common words (stopwords) that don't carry meaning
  - How to convert words into numbers (tokenization)
  - How to make all sequences the same length (padding)
  - How to encode text labels (category names → numbers)

DATASET:
  - BBC News articles with 5 categories:
    sport, business, politics, tech, entertainment
  - 2,225 articles total

RUN THIS FILE:
  python Week_1/week1_bbc_text_classification.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import csv
import sys

# ─── TensorFlow NLP Imports ───────────────────────────────────────────────────
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ─── Path Setup ───────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
BBC_CSV_PATH = os.path.join(DATASET_DIR, "bbc-text.csv")


# ─── STEP 1: Define Stopwords ─────────────────────────────────────────────────
# These are very common English words that appear in almost every sentence.
# They don't help us understand the TOPIC of the text, so we remove them.
#
# Example: "The football team won the game"
#   → After removing stopwords: "football team won game"
#   → This is more useful for classifying it as "sport"

STOPWORDS = [
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can't",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "get", "got", "had", "hadn't", "has", "hasn't", "have",
    "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't",
    "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't",
    "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only",
    "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "shan't", "she", "she'd", "she'll", "she's", "should",
    "shouldn't", "so", "some", "such", "than", "that", "that's", "the",
    "their", "theirs", "them", "themselves", "then", "there", "there's",
    "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "wasn't", "we", "we'd", "we'll", "we're", "we've", "were", "weren't",
    "what", "what's", "when", "when's", "where", "where's", "which", "while",
    "who", "who's", "whom", "why", "why's", "will", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
]

print("=" * 60)
print("  WEEK 1 — BBC News Text Classification")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)


# ─── STEP 2: Check Dataset ────────────────────────────────────────────────────
print("\n[STEP 1] Checking dataset...")
if not os.path.exists(BBC_CSV_PATH):
    print(f"  ERROR: Dataset not found at: {BBC_CSV_PATH}")
    print("  Please run: python datasets/download_datasets.py")
    sys.exit(1)
print(f"  Dataset found: {BBC_CSV_PATH}")


# ─── STEP 3: Load and Clean Data ─────────────────────────────────────────────
# We read the CSV file row by row.
# Each row has: [category, article_text]
# We remove stopwords from each article text before storing it.

print("\n[STEP 2] Loading and cleaning BBC news data...")

sentences = []   # List of cleaned article texts
labels = []      # List of category labels (sport, business, etc.)

with open(BBC_CSV_PATH, "r", encoding="utf-8") as csvfile:
    reader = csv.reader(csvfile, delimiter=",")
    next(reader)  # Skip the header row ("category,text")

    for row in reader:
        label = row[0]      # e.g., "sport"
        sentence = row[1]   # e.g., "The team won the championship..."

        # Remove each stopword from the sentence
        # We add spaces around each word to avoid partial matches
        # e.g., "is" should not remove "this" → we look for " is "
        for word in STOPWORDS:
            token = " " + word + " "
            sentence = sentence.replace(token, " ")
            sentence = sentence.replace("  ", " ")  # Remove double spaces

        sentences.append(sentence)
        labels.append(label)

print(f"  Total articles loaded: {len(sentences)}")
print(f"  Categories found: {set(labels)}")
print(f"\n  Sample original label: '{labels[0]}'")
print(f"  Sample cleaned text (first 100 chars):")
print(f"  '{sentences[0][:100]}...'")


# ─── STEP 4: Tokenize the Articles ───────────────────────────────────────────
# Tokenization = converting words to numbers
#
# Example:
#   "football team won" → [231, 89, 445]
#
# oov_token="<OOV>" means:
#   If the model sees a word it has never seen before (Out of Vocabulary),
#   it replaces it with the special token <OOV> instead of crashing.

print("\n[STEP 3] Tokenizing text (word → number)...")

tokenizer = Tokenizer(oov_token="<OOV>")
tokenizer.fit_on_texts(sentences)  # Build the vocabulary from all articles

word_index = tokenizer.word_index  # Dictionary: word → number
print(f"  Total unique words in vocabulary: {len(word_index):,}")
print(f"  '<OOV>' token index: {word_index.get('<OOV>')}")
print(f"  Sample word→index mappings:")
sample_words = list(word_index.items())[:5]
for word, idx in sample_words:
    print(f"    '{word}' → {idx}")


# ─── STEP 5: Convert Text to Sequences ───────────────────────────────────────
# Now convert every article into a list of numbers using the vocabulary

print("\n[STEP 4] Converting texts to sequences...")
sequences = tokenizer.texts_to_sequences(sentences)
print(f"  First article as a number sequence (first 10 values):")
print(f"  {sequences[0][:10]}...")


# ─── STEP 6: Pad Sequences ───────────────────────────────────────────────────
# Problem: Articles have different lengths.
#   Article 1: 120 words → [12, 45, 231, ...]
#   Article 2: 50 words  → [88, 19, ...]
#
# Solution: Padding — add zeros at the END to make all articles equal length.
#   Article 1: [12, 45, 231, ..., 0, 0, 0]  ← no change needed
#   Article 2: [88, 19,  ..., 0, 0, 0, 0, 0, ..., 0]  ← zeros added at end
#
# padding='post' means zeros are added AFTER the actual content.

print("\n[STEP 5] Padding sequences to equal length...")
padded = pad_sequences(sequences, padding="post")
print(f"  Padded sequences shape: {padded.shape}")
print(f"    → {padded.shape[0]} articles, each padded to {padded.shape[1]} numbers")
print(f"  First padded sequence (last 10 values showing padding zeros):")
print(f"  {padded[0][-10:]}")


# ─── STEP 7: Encode Labels ───────────────────────────────────────────────────
# Convert category names to numbers:
#   "sport" → 1, "business" → 2, "politics" → 3, "tech" → 4, "entertainment" → 5

print("\n[STEP 6] Encoding category labels...")
label_tokenizer = Tokenizer()
label_tokenizer.fit_on_texts(labels)
label_word_index = label_tokenizer.word_index
label_sequences = label_tokenizer.texts_to_sequences(labels)

print(f"  Label mapping (category → number):")
for category, idx in sorted(label_word_index.items(), key=lambda x: x[1]):
    print(f"    '{category}' → {idx}")

print(f"\n  First 5 article labels as numbers: {[seq[0] for seq in label_sequences[:5]]}")
print(f"  Corresponding categories: {labels[:5]}")


# ─── STEP 8: Summary ─────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WEEK 1 SUMMARY — Results")
print("=" * 60)
print(f"  Articles loaded          : {len(sentences):,}")
print(f"  Unique words (vocabulary): {len(word_index):,}")
print(f"  Padded sequence shape    : {padded.shape}")
print(f"  Number of categories     : {len(label_word_index)}")
print(f"  Category labels          : {list(label_word_index.keys())}")
print("=" * 60)
print("\n  Week 1 complete! Move to Week 2 next.")
print("\n  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
