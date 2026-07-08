import os
import time
import json
import re
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Jumlah komentar yang dikirim dalam satu request ke AI
# Sesuaikan jika masih terkena rate limit (turunkan) atau ingin lebih cepat (naikkan)
BATCH_SIZE = 20


def get_ai_client():
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY is not set in .env file.")

    # NVIDIA NIM LLM API adalah OpenAI-compatible
    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key
    )
    return client


def analyze_batch_sentiment(client, comments_batch, model_name):
    """
    Mengirim SATU batch berisi banyak komentar ke AI dalam satu request.
    AI diminta mengembalikan JSON array berisi label sentimen untuk setiap komentar.
    
    Contoh prompt (3 komentar):
        1. "mantap banget kontennya"
        2. "ga suka deh ini jelek"
        3. "oke sih"
    Contoh response AI yang diharapkan:
        ["positif", "negatif", "netral"]
    """
    n = len(comments_batch)

    # Format komentar dengan nomor urut
    numbered = "\n".join([f'{i+1}. "{c}"' for i, c in enumerate(comments_batch)])

    prompt = (
        f"Analisis sentimen dari {n} komentar YouTube berikut (Bahasa Indonesia/campuran).\n"
        f"Klasifikasikan SETIAP komentar sebagai salah satu dari: 'positif', 'negatif', atau 'netral'.\n\n"
        f"PENTING: Kembalikan HANYA sebuah JSON array dengan tepat {n} elemen string.\n"
        f"Format output yang benar: [\"positif\", \"negatif\", \"netral\", ...]\n"
        f"Jangan tambahkan penjelasan, markdown, atau teks apapun selain JSON array.\n\n"
        f"Komentar:\n{numbered}"
    )

    max_retries = 4
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Kamu adalah sistem analisis sentimen untuk teks Bahasa Indonesia. "
                            "Output kamu HARUS selalu berupa JSON array berisi label 'positif', 'negatif', atau 'netral'. "
                            "Tidak ada teks lain selain JSON array."
                        )
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.05,
                max_tokens=n * 20  # Estimasi ~20 token per label dalam JSON
            )

            raw = response.choices[0].message.content.strip()

            # Ekstrak JSON array dari response (lebih robust terhadap teks tambahan)
            json_match = re.search(r'\[.*?\]', raw, re.DOTALL)
            if not json_match:
                raise ValueError(f"Tidak ditemukan JSON array dalam response: {raw[:200]}")

            labels_raw = json.loads(json_match.group())

            # Normalisasi setiap label ke salah satu dari tiga kategori
            labels = []
            for lbl in labels_raw:
                lbl_clean = str(lbl).lower().strip().strip('"').strip("'")
                if "positif" in lbl_clean:
                    labels.append("positif")
                elif "negatif" in lbl_clean:
                    labels.append("negatif")
                else:
                    labels.append("netral")

            # Validasi: jumlah label harus sama dengan jumlah komentar
            if len(labels) != n:
                raise ValueError(
                    f"Jumlah label ({len(labels)}) tidak sesuai jumlah komentar ({n}). "
                    f"Response: {raw[:200]}"
                )

            return labels

        except Exception as e:
            wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s, 8s
            if attempt < max_retries - 1:
                print(f"\n[Percobaan {attempt+1}/{max_retries}] Error: {e}. Menunggu {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"\n[Batch GAGAL] Setelah {max_retries} percobaan: {e}")
                print(f"  → Komentar dalam batch ini akan dilabeli 'netral' sebagai fallback.")
                return ["netral"] * n

    return ["netral"] * n


def main():
    processed_path = os.path.join("data", "processed", "comments_clean.csv")

    if not os.path.exists(processed_path):
        print(f"Error: File tidak ditemukan: {processed_path}. Jalankan script preprocess terlebih dahulu.")
        return

    print(f"Memuat komentar dari {processed_path}...")
    df = pd.read_csv(processed_path)

    try:
        client = get_ai_client()
    except ValueError as e:
        print(e)
        return

    model_name = os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct")
    print(f"Menggunakan NVIDIA NIM Model: {model_name}")
    print(f"Mode: Batch (mengirim {BATCH_SIZE} komentar per request)")

    # Gunakan teks asli (bukan clean_text) agar AI memahami konteks penuh,
    # termasuk emoji, slang, dan nada yang membantu penentuan sentimen.
    all_texts = df['text'].astype(str).tolist()
    total = len(all_texts)

    # Bagi semua komentar menjadi beberapa batch
    batches = [all_texts[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
    num_batches = len(batches)

    print(f"\nTotal komentar: {total} | Jumlah batch: {num_batches} (maks {BATCH_SIZE} per batch)\n")

    all_labels = []

    for batch_idx, batch in enumerate(tqdm(batches, desc="Batch AI Sentiment")):
        labels = analyze_batch_sentiment(client, batch, model_name)
        all_labels.extend(labels)

        # Jeda kecil antar batch untuk menghindari rate limit
        if batch_idx < num_batches - 1:
            time.sleep(1.5)

    # Pasangkan label hasil AI ke DataFrame
    df['ai_label'] = all_labels

    # Simpan hasil ke CSV
    output_path = os.path.join("data", "processed", "comments_clean.csv")
    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    # Statistik distribusi label AI
    print(f"\nBerhasil menyimpan label AI ke {output_path}")
    print("\n--- Distribusi Label AI ---")
    print(df['ai_label'].value_counts())


if __name__ == "__main__":
    main()
