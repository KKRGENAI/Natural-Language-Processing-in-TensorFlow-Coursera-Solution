"""
============================================================
Dataset Downloader — NLP in TensorFlow (Coursera)
============================================================
This script automatically downloads all datasets required
for the 4-week NLP course exercises.

Usage:
    python datasets/download_datasets.py

Prepared by: KKR Gen AI Innovations
Website    : https://kkrgenaiinnovations.com/
WhatsApp   : +1 470-861-6312
============================================================
"""

import os
import requests
from tqdm import tqdm

# ─── Dataset URLs ────────────────────────────────────────────────────────────
DATASETS = {
    "bbc-text.csv": {
        "url": "https://storage.googleapis.com/laurencemoroney-blog.appspot.com/bbc-text.csv",
        "description": "BBC News articles (used in Week 1 & 2)",
        "weeks": "Week 1, Week 2"
    },
    "training_cleaned.csv": {
        "url": "https://storage.googleapis.com/laurencemoroney-blog.appspot.com/training_cleaned.csv",
        "description": "Twitter sentiment dataset (used in Week 3)",
        "weeks": "Week 3"
    },
    "sonnets.txt": {
        "url": "https://storage.googleapis.com/laurencemoroney-blog.appspot.com/sonnets.txt",
        "description": "Shakespeare's sonnets (used in Week 4 — text generation)",
        "weeks": "Week 4"
    }
}

# ─── Download Directory ───────────────────────────────────────────────────────
SAVE_DIR = os.path.dirname(os.path.abspath(__file__))


def download_file(filename, url, description, weeks):
    """Download a single dataset file with progress tracking."""
    filepath = os.path.join(SAVE_DIR, filename)

    # Skip if already downloaded
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  [SKIP] {filename} already exists ({size_mb:.2f} MB)")
        return True

    print(f"\n  Downloading: {filename}")
    print(f"  Description: {description}")
    print(f"  Used in    : {weeks}")

    try:
        response = requests.get(url, stream=True, timeout=60)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        block_size = 8192  # 8 KB chunks

        with open(filepath, "wb") as f, tqdm(
            desc=f"    {filename}",
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=block_size):
                f.write(chunk)
                bar.update(len(chunk))

        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  [OK] Downloaded: {filename} ({size_mb:.2f} MB)")
        return True

    except requests.exceptions.RequestException as e:
        print(f"  [ERROR] Failed to download {filename}: {e}")
        return False


def main():
    """Download all required datasets."""
    print("=" * 60)
    print("  NLP in TensorFlow — Dataset Downloader")
    print("  KKR Gen AI Innovations | kkrgenaiinnovations.com")
    print("=" * 60)
    print(f"\nSaving datasets to: {SAVE_DIR}\n")

    success_count = 0
    for filename, info in DATASETS.items():
        result = download_file(
            filename=filename,
            url=info["url"],
            description=info["description"],
            weeks=info["weeks"]
        )
        if result:
            success_count += 1

    print("\n" + "=" * 60)
    print(f"  Download complete: {success_count}/{len(DATASETS)} datasets ready")
    print("=" * 60)

    if success_count == len(DATASETS):
        print("\n  All datasets downloaded! You can now run:")
        print("    python Week_1/week1_bbc_text_classification.py")
        print("    python Week_2/week2_word_embeddings.py")
        print("    python Week_3/week3_sentiment_rnns.py")
        print("    python Week_4/week4_text_generation.py")
    else:
        print("\n  Some downloads failed. Check your internet connection and retry.")

    print("\n  Need help? Contact KKR Gen AI Innovations:")
    print("  Website  : https://kkrgenaiinnovations.com/")
    print("  WhatsApp : +1 470-861-6312")
    print("=" * 60)


if __name__ == "__main__":
    main()
