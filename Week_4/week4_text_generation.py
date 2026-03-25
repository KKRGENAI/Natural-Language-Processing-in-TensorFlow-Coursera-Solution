"""
============================================================
WEEK 4 — Text Generation with Shakespeare Sonnets
Course: Natural Language Processing in TensorFlow (Coursera)
============================================================

WHAT YOU WILL LEARN:
  - How to use an LSTM to GENERATE new text (not just classify it!)
  - What N-gram sequences are and how to build them
  - How to train a model to predict "what word comes next"
  - How to generate text from a "seed" prompt

HOW TEXT GENERATION WORKS:
  Training:
    Input:  "Shall I compare thee"   → Predict: "to"
    Input:  "Shall I compare thee to" → Predict: "a"
    Input:  "Shall I compare thee to a" → Predict: "summer's"

  Generation (inference):
    Seed text: "Help me"
    Step 1: "Help me" → predict "please"
    Step 2: "Help me please" → predict "now"
    Step 3: "Help me please now" → predict "for"
    ...continues for N words

IMPORTANT FIXES from original code:
  OLD (deprecated): model.predict_classes(token_list)
  NEW (correct)   : np.argmax(model.predict(token_list), axis=-1)

DATASET:
  - Shakespeare's 154 sonnets (~2,800 lines)
  - Small dataset — model generates poetic/unusual text

RUN THIS FILE:
  python Week_4/week4_text_generation.py

  NOTE: Training takes ~10-30 minutes on CPU for 100 epochs.
  For faster training, use Google Colab with GPU:
  https://colab.research.google.com/

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding, LSTM, Dense, Dropout, Bidirectional
)

# ─── Configuration ────────────────────────────────────────────────────────────
EMBEDDING_DIM = 100     # Each word as a 100-dimensional vector
LSTM_UNITS_1 = 150      # First LSTM layer neurons
LSTM_UNITS_2 = 100      # Second LSTM layer neurons
DROPOUT_RATE = 0.2      # 20% dropout to prevent overfitting
EPOCHS = 100            # Training epochs (reduce for faster testing)
BATCH_SIZE = 64         # Samples per gradient update

# Text generation settings
NUM_WORDS_TO_GENERATE = 100  # How many words to add after the seed

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "datasets")
SONNETS_PATH = os.path.join(DATASET_DIR, "sonnets.txt")

print("=" * 60)
print("  WEEK 4 — Shakespeare Text Generation with LSTM")
print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
print("=" * 60)


# ─── STEP 1: Load Shakespeare Sonnets ────────────────────────────────────────
print("\n[STEP 1] Loading Shakespeare sonnets...")
if not os.path.exists(SONNETS_PATH):
    print(f"  ERROR: Dataset not found. Run: python datasets/download_datasets.py")
    sys.exit(1)

with open(SONNETS_PATH, "r") as f:
    data = f.read()

# Split into lines (each line becomes a training "sentence")
corpus = data.lower().split("\n")
# Remove empty lines
corpus = [line.strip() for line in corpus if line.strip()]

print(f"  Total lines loaded: {len(corpus)}")
print(f"  Sample lines:")
for line in corpus[10:13]:
    print(f"    '{line}'")


# ─── STEP 2: Tokenize ────────────────────────────────────────────────────────
print(f"\n[STEP 2] Building vocabulary from sonnets...")

tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)
total_words = len(tokenizer.word_index) + 1  # +1 for padding (index 0)

print(f"  Unique words in Shakespeare's sonnets: {total_words - 1}")
print(f"  Total words including padding token  : {total_words}")

# Show some interesting word mappings
sample_words = ["love", "death", "beauty", "time", "heart"]
print(f"\n  Sample word → ID mappings:")
for word in sample_words:
    if word in tokenizer.word_index:
        print(f"    '{word}' → {tokenizer.word_index[word]}")


# ─── STEP 3: Create N-gram Sequences ─────────────────────────────────────────
print(f"\n[STEP 3] Building N-gram training sequences...")
print("""
  What are N-gram sequences?
  ─────────────────────────────────────────────────────────
  Line: "shall i compare thee"
  Word IDs: [10, 3, 45, 89]

  N-gram sequences from this line:
    [10, 3]           → predict: 45  ("shall i" → "compare")
    [10, 3, 45]       → predict: 89  ("shall i compare" → "thee")

  Each sequence teaches the model: "given these words, what comes next?"
  ─────────────────────────────────────────────────────────
""")

input_sequences = []

for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    # For each position in the line, create a prefix sequence
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i + 1]  # tokens up to and including position i
        input_sequences.append(n_gram_sequence)

print(f"  Total N-gram sequences created: {len(input_sequences):,}")
print(f"  Example sequences (from first line):")
first_line_tokens = tokenizer.texts_to_sequences([corpus[0]])[0]
for i in range(1, min(4, len(first_line_tokens))):
    example = first_line_tokens[:i + 1]
    words = [tokenizer.index_word.get(idx, "?") for idx in example]
    print(f"    {example} → {' '.join(words)}")


# ─── STEP 4: Pad Sequences ───────────────────────────────────────────────────
print(f"\n[STEP 4] Padding sequences...")

# All sequences must be the same length
# We pad BEFORE the actual sequence (padding='pre')
# This is better for LSTMs — the prediction happens at the END
max_sequence_len = max([len(x) for x in input_sequences])
print(f"  Longest sequence: {max_sequence_len} words")

input_sequences = np.array(
    pad_sequences(input_sequences, maxlen=max_sequence_len, padding="pre")
)
print(f"  Padded sequences shape: {input_sequences.shape}")


# ─── STEP 5: Split into Features and Labels ───────────────────────────────────
print(f"\n[STEP 5] Splitting sequences into inputs (X) and targets (y)...")

# Each sequence: [w1, w2, w3, w4, LABEL]
# X = all words EXCEPT the last = [w1, w2, w3, w4]
# y = the LAST word = LABEL (what the model should predict)

X = input_sequences[:, :-1]   # Everything except last column
y_raw = input_sequences[:, -1]  # Only the last column (next word ID)

# Convert y to one-hot encoding (required for softmax + categorical crossentropy)
y = tf.keras.utils.to_categorical(y_raw, num_classes=total_words)

print(f"  X shape: {X.shape}  (input sequences, each of length {X.shape[1]})")
print(f"  y shape: {y.shape}  (one-hot vectors, one per word in vocabulary)")


# ─── STEP 6: Build the Model ─────────────────────────────────────────────────
print(f"\n[STEP 6] Building the text generation model...")
print("""
  Model Architecture:
  ┌─────────────────────────────────────────────────────────┐
  │  Input: sequence of word IDs (padded to max_len)        │
  │                        ↓                                │
  │  Embedding(vocab, 100) — word ID → 100D vector          │
  │                        ↓                                │
  │  Bidirectional LSTM(150, return_sequences=True)         │
  │    → outputs sequence for next layer                    │
  │                        ↓                                │
  │  Dropout(0.2)          — prevent overfitting            │
  │                        ↓                                │
  │  LSTM(100)             — final sequence processing      │
  │                        ↓                                │
  │  Dense(vocab/2, relu)  — intermediate layer             │
  │                        ↓                                │
  │  Dense(vocab, softmax) — predict probability of each   │
  │                          word in vocabulary             │
  └─────────────────────────────────────────────────────────┘
""")

model = Sequential([
    # Embedding: converts word IDs to dense vectors
    Embedding(total_words, EMBEDDING_DIM, input_length=max_sequence_len - 1),

    # Bidirectional LSTM: reads the sequence forward and backward
    # return_sequences=True: passes full sequence to next layer
    Bidirectional(LSTM(LSTM_UNITS_1, return_sequences=True)),

    # Dropout: randomly "turn off" neurons to prevent memorization
    Dropout(DROPOUT_RATE),

    # Second LSTM: processes the sequence further
    LSTM(LSTM_UNITS_2),

    # Dense layers
    Dense(int(total_words / 2), activation="relu"),
    Dense(total_words, activation="softmax")  # Predict next word from entire vocab
])

model.compile(
    loss="categorical_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

model.summary()
print(f"\n  Total trainable parameters: {model.count_params():,}")


# ─── STEP 7: Train the Model ─────────────────────────────────────────────────
print(f"\n[STEP 7] Training the model for {EPOCHS} epochs...")
print("  TIP: Reduce EPOCHS to 20-30 for a quick test, 100 for best results")
print("  TIP: Use Google Colab with GPU for 10x faster training")
print()

history = model.fit(
    X,
    y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)

final_accuracy = history.history["accuracy"][-1]
print(f"\n  Final training accuracy: {final_accuracy*100:.2f}%")


# ─── STEP 8: Generate Text ───────────────────────────────────────────────────
def generate_text(seed_text, num_words, model, tokenizer, max_sequence_len):
    """
    Generate new text given a starting seed phrase.

    How it works:
      1. Tokenize the seed text into IDs
      2. Pad the sequence to max_sequence_len
      3. Model predicts probability of each word being next
      4. Pick the word with highest probability
      5. Add that word to the seed text
      6. Repeat for num_words steps

    Args:
        seed_text: Starting text (e.g., "Shall I compare thee")
        num_words: Number of words to generate
        model: Trained Keras model
        tokenizer: Fitted Tokenizer
        max_sequence_len: Length to pad sequences to

    Returns:
        Generated text as a string
    """
    generated = seed_text

    for _ in range(num_words):
        # Convert current text to token IDs
        token_list = tokenizer.texts_to_sequences([generated])[0]

        # Pad to max_sequence_len - 1 (because model input doesn't include label)
        token_list = pad_sequences(
            [token_list],
            maxlen=max_sequence_len - 1,
            padding="pre"
        )

        # ─── IMPORTANT FIX ───────────────────────────────────────────────────
        # OLD (deprecated in TF 2.x):
        #   predicted = model.predict_classes(token_list, verbose=0)
        #
        # NEW (correct for TF 2.x):
        #   predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)
        #
        # Explanation:
        #   model.predict() returns probabilities for each word: [0.001, 0.002, 0.89, ...]
        #   np.argmax() picks the index with the HIGHEST probability
        # ─────────────────────────────────────────────────────────────────────
        predicted_probs = model.predict(token_list, verbose=0)
        predicted_id = np.argmax(predicted_probs, axis=-1)[0]

        # Convert predicted ID back to a word
        predicted_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_id:
                predicted_word = word
                break

        if predicted_word:
            generated += " " + predicted_word

    return generated


print(f"\n[STEP 8] Generating text from different seed phrases...")
print(f"  (Generating {NUM_WORDS_TO_GENERATE} words after each seed)\n")

seed_phrases = [
    "Shall I compare thee to a summer's day",
    "Love is a smoke raised with the fume",
    "From fairest creatures we desire increase",
    "When forty winters shall besiege thy brow",
    "Not marble nor the gilded monuments",
]

generated_results = []
for seed in seed_phrases:
    print(f"  Seed: '{seed}'")
    generated = generate_text(
        seed_text=seed,
        num_words=NUM_WORDS_TO_GENERATE,
        model=model,
        tokenizer=tokenizer,
        max_sequence_len=max_sequence_len
    )
    generated_results.append((seed, generated))

    # Print the generated part only (after the seed)
    generated_part = generated[len(seed):]
    print(f"  Generated: '...{generated_part[:200]}'")
    print()


# ─── STEP 9: Plot Training History ───────────────────────────────────────────
print(f"\n[STEP 9] Saving training plot...")

output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(output_dir, exist_ok=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Week 4 — Shakespeare Text Generation ({EPOCHS} epochs)\nKKR Gen AI Innovations | kkrgenaiinnovations.com",
             fontsize=13, fontweight="bold")

axes[0].plot(history.history["accuracy"], color="blue")
axes[0].set_title("Training Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history["loss"], color="red")
axes[1].set_title("Training Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(output_dir, "week4_text_generation.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"  Plot saved to: {plot_path}")


# ─── Save Generated Samples ──────────────────────────────────────────────────
output_text_path = os.path.join(output_dir, "week4_generated_samples.txt")
with open(output_text_path, "w", encoding="utf-8") as f:
    f.write("=" * 70 + "\n")
    f.write("  WEEK 4 — Generated Shakespeare Text\n")
    f.write("  KKR Gen AI Innovations | kkrgenaiinnovations.com\n")
    f.write("=" * 70 + "\n\n")
    for seed, text in generated_results:
        f.write(f"SEED: {seed}\n")
        f.write(f"GENERATED:\n{text}\n")
        f.write("-" * 70 + "\n\n")

print(f"  Generated samples saved to: {output_text_path}")


# ─── Summary ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  WEEK 4 SUMMARY — Results")
print("=" * 60)
print(f"  Model type        : Bidirectional LSTM (text generation)")
print(f"  Shakespeare vocab : {total_words - 1} unique words")
print(f"  N-gram sequences  : {len(input_sequences):,}")
print(f"  Training epochs   : {EPOCHS}")
print(f"  Final accuracy    : {final_accuracy*100:.2f}%")
print(f"  Outputs saved to  : outputs/")
print("=" * 60)
print("\n  ALL 4 WEEKS COMPLETE! Congratulations!")
print("""
  What you built:
    Week 1: Text preprocessing (tokenization, padding)
    Week 2: Text classification with word embeddings
    Week 3: Sentiment analysis with LSTM/GRU
    Week 4: Text generation with sequence models

  Next steps:
    - Try the Coursera Certificate exam
    - Experiment with different datasets
    - Try Transfer Learning with pre-trained models (BERT, GPT)
    - Explore Hugging Face Transformers library
""")
print("  Need help? KKR Gen AI Innovations")
print("  Website  : https://kkrgenaiinnovations.com/")
print("  WhatsApp : +1 470-861-6312")
print("=" * 60)
