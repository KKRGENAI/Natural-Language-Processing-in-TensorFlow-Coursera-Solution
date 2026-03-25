# 🧠 Natural Language Processing in TensorFlow — Coursera Solutions

<div align="center">

![NLP TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python)
![Coursera](https://img.shields.io/badge/Coursera-NLP%20in%20TensorFlow-0056D2?style=for-the-badge&logo=coursera)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Prepared & Maintained by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/)**

*Empowering Tomorrow — A leading global IT solutions provider committed to revolutionizing the way businesses operate through cutting-edge AI and data-driven solutions.*

</div>

---

## 📌 About This Repository

This repository contains **fully updated, student-friendly solutions** for **Course 3 — Natural Language Processing in TensorFlow** from the [DeepLearning.AI TensorFlow in Practice Specialization](https://www.coursera.org/specializations/tensorflow-in-practice) on Coursera.

All code has been updated to **TensorFlow 2.x** (latest compatible), deprecated APIs have been fixed, and each exercise includes:

- ✅ Clear, commented code
- ✅ Expected output examples
- ✅ Step-by-step execution instructions
- ✅ Beginner-friendly explanations

---

## 🗂️ Repository Structure

```
Natural-Language-Processing-in-TensorFlow-Coursera-Solution/
│
├── README.md                          ← You are here
├── requirements.txt                   ← Install all dependencies
│
├── Week_1/                            ← BBC News Text Classification
│   ├── week1_bbc_text_classification.py
│   └── README_Week1.md
│
├── Week_2/                            ← Word Embeddings & Sentiment Analysis
│   ├── week2_word_embeddings.py
│   ├── week2_lesson1_basic_embeddings.py
│   └── README_Week2.md
│
├── Week_3/                            ← Sequence Models (RNN, LSTM, GRU)
│   ├── week3_sentiment_rnns.py
│   ├── week3_lstm_gru_compare.py
│   └── README_Week3.md
│
├── Week_4/                            ← Text Generation (Shakespeare)
│   ├── week4_text_generation.py
│   └── README_Week4.md
│
├── datasets/                          ← Dataset download utility
│   └── download_datasets.py
│
└── outputs/                           ← Sample output screenshots/logs
    └── (auto-generated when you run the scripts)
```

---

## 🚀 Quick Start — Step-by-Step Setup Guide

### Step 1: Prerequisites

Make sure you have the following installed:

| Tool | Version | Download Link |
|------|---------|---------------|
| Python | 3.8 or higher | [python.org](https://www.python.org/downloads/) |
| pip | Latest | Comes with Python |
| Git | Any | [git-scm.com](https://git-scm.com/) |

### Step 2: Clone This Repository

Open your terminal (Command Prompt / PowerShell / Terminal) and run:

```bash
git clone https://github.com/KKRGENAI/Natural-Language-Processing-in-TensorFlow-Coursera-Solution.git
cd Natural-Language-Processing-in-TensorFlow-Coursera-Solution
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv nlp_env

# Activate it — Windows
nlp_env\Scripts\activate

# Activate it — Mac/Linux
source nlp_env/bin/activate
```

### Step 4: Install All Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Download the Datasets

```bash
python datasets/download_datasets.py
```

This automatically downloads all required datasets:
- `bbc-text.csv` — BBC News articles (Week 1 & 2)
- `training_cleaned.csv` — Twitter sentiment data (Week 3)
- `sonnets.txt` — Shakespeare sonnets (Week 4)

### Step 6: Run Any Week's Code

```bash
# Run Week 1
python Week_1/week1_bbc_text_classification.py

# Run Week 2
python Week_2/week2_word_embeddings.py

# Run Week 3
python Week_3/week3_sentiment_rnns.py

# Run Week 4 (takes longer — trains for 100 epochs)
python Week_4/week4_text_generation.py
```

---

## 📅 Weekly Breakdown

### Week 1 — Tokenization & Text Preprocessing
**Topic:** Tokenizing BBC news text, removing stopwords, padding sequences

| Concept | Description |
|---------|-------------|
| Tokenizer | Converts words to numeric IDs |
| OOV Token | Handles unseen/unknown words |
| Padding | Makes all sequences the same length |
| Label Encoding | Converts category names to numbers |

**Expected Output:**
```
Total unique words (after stopword removal): 29,714
Sequence padded shape: (2225, 2442)
Label mapping: {'sport': 1, 'business': 2, 'politics': 3, 'tech': 4, 'entertainment': 5}
Sample padded sequence (first 10 values): [  0   0   0 ... 45 231  89]
```

---

### Week 2 — Word Embeddings
**Topic:** Training word embeddings on BBC news, visualizing word relationships

| Concept | Description |
|---------|-------------|
| Embedding Layer | Maps words to dense vectors |
| Train/Test Split | Splits data for evaluation |
| Model Training | Learns word representations |
| Accuracy | Measures classification performance |

**Expected Output:**
```
Epoch 10/10
157/157 ━━━━━━━━━━━━━━━━━━━━ 2s 12ms/step - accuracy: 0.9834 - loss: 0.0612
Training Accuracy: 98.34%
Validation Accuracy: 93.21%
```

---

### Week 3 — Sequence Models (RNN, LSTM, GRU)
**Topic:** Sentiment analysis on Twitter data using RNN/LSTM/GRU

| Concept | Description |
|---------|-------------|
| RNN | Basic recurrent neural network |
| LSTM | Long Short-Term Memory network |
| GRU | Gated Recurrent Unit |
| Bidirectional | Reads sequence forward AND backward |

**Expected Output:**
```
Training LSTM model...
Epoch 10/10
1562/1562 ━━━━━━━━━━━━━━━━━━━━ 45s 29ms/step - accuracy: 0.8912 - loss: 0.2734
Test Accuracy: 84.23%
```

---

### Week 4 — Text Generation (Shakespeare)
**Topic:** LSTM-based text generation trained on Shakespeare's sonnets

| Concept | Description |
|---------|-------------|
| N-gram Sequences | Builds training sequences from text |
| Bidirectional LSTM | Captures context from both directions |
| Categorical Output | Predicts next word from vocabulary |
| Text Seeding | Starts generation from a prompt |

**Expected Output:**
```
Seed: "Shall I compare thee to a summer's day"
Generated: "Shall I compare thee to a summer's day thou art more lovely and more temperate rough winds do shake the darling buds of may and summer's lease hath all too short a date sometime too hot the eye of heaven shines and often is his gold complexion dimmed..."
```

---

## 📦 Requirements

See [requirements.txt](requirements.txt) for full list.

**Core dependencies:**
```
tensorflow>=2.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
requests>=2.26.0
scikit-learn>=0.24.0
```

---

## ⚠️ Common Issues & Fixes

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow` |
| Dataset file not found | Run `python datasets/download_datasets.py` |
| `AttributeError: predict_classes` | Already fixed in this repo (uses `np.argmax`) |
| Low accuracy | Increase epochs or use a GPU |
| Memory error on Week 3/4 | Reduce `vocab_size` or `embedding_dim` |
| Slow training | Use Google Colab with GPU runtime |

---

## 🎯 Learning Outcomes

After completing all 4 weeks, you will be able to:

1. **Tokenize** and preprocess raw text data for ML models
2. **Build** word embedding models from scratch
3. **Train** RNN, LSTM, GRU models for text classification
4. **Generate** new text using sequence-to-sequence LSTM models
5. **Evaluate** NLP model performance with accuracy/loss metrics

---

## 💡 Tips for Students

> **Tip 1:** Run each week in order — concepts build on each other.

> **Tip 2:** Use [Google Colab](https://colab.research.google.com/) for free GPU access if your laptop is slow.

> **Tip 3:** Read the comments in each `.py` file — they explain every line of code.

> **Tip 4:** Try changing hyperparameters (learning rate, epochs, LSTM units) to see how they affect results.

> **Tip 5:** Watch the Coursera lecture videos before running the code — they explain the theory.

---

## 🏢 About KKR Gen AI Innovations

<div align="center">

[![Website](https://img.shields.io/badge/Website-kkrgenaiinnovations.com-blue?style=flat-square&logo=google-chrome)](https://kkrgenaiinnovations.com/)
[![Twitter](https://img.shields.io/badge/Twitter-@kkr__genai__-1DA1F2?style=flat-square&logo=twitter)](https://x.com/kkr_genai_)
[![Facebook](https://img.shields.io/badge/Facebook-KKRGenAIInnovations-1877F2?style=flat-square&logo=facebook)](https://www.facebook.com/kkrgenaiinnovations)
[![Instagram](https://img.shields.io/badge/Instagram-@kkrgenaiinnovations-E4405F?style=flat-square&logo=instagram)](https://www.instagram.com/kkrgenaiinnovations/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-KKR%20Gen%20AI%20Innovations-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/company/kkr-genai-innovations/about/)
[![WhatsApp](https://img.shields.io/badge/WhatsApp-Chat%20Us-25D366?style=flat-square&logo=whatsapp)](https://wa.me/14708616312)

</div>

**KKR Gen AI Innovations** is a leading global IT solutions provider committed to revolutionizing the way businesses operate through the power of innovative design, cutting-edge technology, and intelligent, data-driven solutions.

### Our Services
- 🤖 AI Solutions & Machine Learning
- 📊 Data Analytics
- 💻 Software Development
- 📱 App & Web Development
- ☁️ Cloud Management
- 🎓 AI Training (Corporate, Kids, IT & Non-IT Professionals)
- 📈 Digital Marketing & SEO

### Contact Us
- 🌐 Website: [kkrgenaiinnovations.com](https://kkrgenaiinnovations.com/)
- 📧 Email: info@kkrgenaiinnovations.com
- 📞 Phone: +91 6300591685
- 💬 WhatsApp: [+1 470-861-6312](https://wa.me/14708616312)
- 📍 Address: Andhra Pradesh, India

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

Original course content belongs to [DeepLearning.AI](https://www.deeplearning.ai/).

---

<div align="center">

**Made with ❤️ by [KKR Gen AI Innovations](https://kkrgenaiinnovations.com/) — Empowering Tomorrow**

*Star ⭐ this repo if it helped you learn NLP with TensorFlow!*

</div>
