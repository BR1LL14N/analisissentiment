import os
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from emoji import replace_emoji
from tqdm import tqdm

# Load NLTK resources
try:
    nltk.data.find('corpora/stopwords')
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("Downloading NLTK resources...")
    nltk.download('stopwords')
    nltk.download('punkt')

# Simple dictionary for Indonesian slang words normalization
SLANG_DICT = {
    "yg": "yang",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "dgn": "dengan",
    "bgt": "banget",
    "kalo": "kalau",
    "aja": "saja",
    "sdh": "sudah",
    "udh": "sudah",
    "udah": "sudah",
    "tp": "tetapi",
    "tapi": "tetapi",
    "dpt": "dapat",
    "bisaa": "bisa",
    "bs": "bisa",
    "jd": "jadi",
    "krn": "karena",
    "karna": "karena",
    "dr": "dari",
    "sy": "saya",
    "aku": "saya",
    "lu": "kamu",
    "lo": "kamu",
    "loe": "kamu",
    "gw": "saya",
    "gue": "saya",
    "nyg": "yang",
    "utk": "untuk",
    "adalah": "yaitu",
    "lg": "lagi",
    "ny": "nya",
    "org": "orang",
}

# Initialize Sastrawi Stemmer
print("Initializing Stemmer...")
factory = StemmerFactory()
stemmer = factory.create_stemmer()

# Load Indonesian Stopwords
indonesian_stopwords = set(stopwords.words('indonesian'))
# Keep negation words as they are critical for sentiment analysis
negation_words = {"tidak", "kurang", "bukan", "belum", "jangan", "tidaklah"}
indonesian_stopwords = indonesian_stopwords - negation_words

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove URL
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove mentions (@username) and hashtags (#hashtag)
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)
    text = re.sub(r'#[A-Za-z0-9_]+', '', text)
    
    # Remove Emojis
    text = replace_emoji(text, replace='')
    
    # Keep only letters, numbers, and basic punctuation (whitespace)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Normalize slang & Remove stopwords & Stemming
    cleaned_tokens = []
    for token in tokens:
        # 1. Normalisasi Slang
        word = SLANG_DICT.get(token, token)
        
        # 2. Stopword Removal
        if word not in indonesian_stopwords and len(word) > 1:
            # 3. Stemming (optional, but highly recommended for lexicon matching)
            stemmed_word = stemmer.stem(word)
            if stemmed_word:
                cleaned_tokens.append(stemmed_word)
            else:
                cleaned_tokens.append(word)
                
    return " ".join(cleaned_tokens)

def main():
    raw_path = os.path.join("data", "raw", "comments_raw.csv")
    processed_path = os.path.join("data", "processed", "comments_clean.csv")

    if not os.path.exists(raw_path):
        print(f"Error: Raw comments file not found at {raw_path}. Jalankan script fetch_comments terlebih dahulu.")
        return

    # === MEKANISME SKIP: Jika cleaned CSV sudah ada dan lebih baru dari raw CSV, lewati ===
    if os.path.exists(processed_path):
        raw_mtime = os.path.getmtime(raw_path)
        processed_mtime = os.path.getmtime(processed_path)
        if processed_mtime >= raw_mtime:
            print(f"Data komentar belum berubah. Menggunakan file preprocessing yang sudah ada: {processed_path}")
            print("Jika ingin memproses ulang, hapus file tersebut atau ganti video di .env")
            return

    print(f"Loading raw comments from {raw_path}...")
    df = pd.read_csv(raw_path)

    print("Pre-processing and cleaning comments (this might take a minute due to Sastrawi Stemmer)...")

    # Register tqdm with pandas to show progress bar
    tqdm.pandas(desc="Cleaning comments")
    df['clean_text'] = df['text'].progress_apply(clean_text)

    # Drop rows where clean_text is empty
    df = df[df['clean_text'].str.strip() != ""]

    # Save processed comments
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_csv(processed_path, index=False, encoding='utf-8-sig')
    print(f"Preprocessed comments saved successfully to {processed_path}")

if __name__ == "__main__":
    main()
