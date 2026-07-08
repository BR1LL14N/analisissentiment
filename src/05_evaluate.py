import os
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, cohen_kappa_score

def calculate_metrics(y_true, y_pred, name):
    accuracy = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    
    # Interpretation of Kappa
    if kappa < 0:
        kappa_desc = "Tidak ada kesepakatan (No agreement)"
    elif kappa <= 0.20:
        kappa_desc = "Sangat lemah (Slight agreement)"
    elif kappa <= 0.40:
        kappa_desc = "Adil / Cukup (Fair agreement)"
    elif kappa <= 0.60:
        kappa_desc = "Sedang / Cukup Kuat (Moderate agreement)"
    elif kappa <= 0.80:
        kappa_desc = "Kuat / Signifikan (Substantial agreement)"
    else:
        kappa_desc = "Sangat Kuat / Hampir Sempurna (Almost perfect agreement)"
        
    labels = sorted(list(set(y_true.unique()) | set(y_pred.unique())))
    report = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"Actual_{l}" for l in labels], columns=[f"Predicted_{l}" for l in labels])
    
    out = []
    out.append(f"--- EVALUASI METODE: {name} ---")
    out.append(f"Akurasi / Keselarasan: {accuracy:.2%}")
    out.append(f"Cohen's Kappa: {kappa:.4f} ({kappa_desc})")
    out.append("\n--- Laporan Klasifikasi ---")
    out.append(report)
    out.append("--- Confusion Matrix ---")
    out.append(cm_df.to_string())
    out.append("\n" + "="*50 + "\n")
    
    return "\n".join(out), accuracy, kappa

def main():
    manual_path = os.path.join("data", "processed", "comments_manual.csv")
    clean_path = os.path.join("data", "processed", "comments_clean.csv")
    
    if not os.path.exists(manual_path):
        print(f"Error: File manual label tidak ditemukan di {manual_path}.")
        print("Silakan buat file tersebut terlebih dahulu.")
        return
        
    if not os.path.exists(clean_path):
        print(f"Error: File comments_clean.csv tidak ditemukan di {clean_path}.")
        print("Silakan jalankan pipeline hingga selesai terlebih dahulu.")
        return
        
    df_manual = pd.read_csv(manual_path)
    df_clean = pd.read_csv(clean_path)
    
    # Check columns
    if 'comment_id' not in df_manual.columns or 'comment_id' not in df_clean.columns:
        print("Error: Kolom 'comment_id' tidak ditemukan di salah satu file.")
        return
        
    if 'manual_label' not in df_manual.columns:
        print("Error: Kolom 'manual_label' tidak ditemukan di comments_manual.csv.")
        return
        
    # Standardize and filter manual labels
    df_manual['manual_label'] = df_manual['manual_label'].astype(str).str.strip().str.lower()
    df_manual = df_manual[df_manual['manual_label'].isin(['positif', 'negatif', 'netral'])]
    
    if df_manual.empty:
        print("\n==================================================")
        print("INFO: Belum ada label manual yang diisi di data/processed/comments_manual.csv!")
        print("Silakan buka file tersebut dan isi kolom 'manual_label' dengan 'positif', 'negatif', atau 'netral'.")
        print("==================================================\n")
        return
        
    # Merge predictions
    df_eval = pd.merge(df_manual[['comment_id', 'manual_label']], df_clean, on='comment_id', how='inner')
    
    if df_eval.empty:
        print("Error: Tidak ada data kecocokan comment_id antara comments_manual.csv dan comments_clean.csv.")
        return
        
    if 'ai_label' not in df_eval.columns or 'lexicon_label' not in df_eval.columns:
        print("Error: Kolom 'ai_label' atau 'lexicon_label' tidak ditemukan di comments_clean.csv.")
        print("Silakan jalankan analisis AI dan Lexicon sentiment terlebih dahulu.")
        return
        
    y_true = df_eval['manual_label']
    y_ai = df_eval['ai_label'].astype(str)
    y_lex = df_eval['lexicon_label'].astype(str)
    
    print("\n==================================================")
    print("      EVALUASI PERBANDINGAN METODE SENTIMEN      ")
    print("      (GROUND TRUTH: PENDAPAT MANUAL USER)      ")
    print("==================================================")
    print(f"Jumlah Data Terlabeli Manual: {len(df_eval)} dari {len(df_clean)} total data.")
    
    ai_summary, ai_acc, ai_kappa = calculate_metrics(y_true, y_ai, "AI (NVIDIA NIM)")
    lex_summary, lex_acc, lex_kappa = calculate_metrics(y_true, y_lex, "Lexicon-Based (InSet)")
    
    print("\n" + ai_summary)
    print(lex_summary)
    
    # Perbandingan singkat
    comparison_text = []
    comparison_text.append("--- KESIMPULAN PERBANDINGAN ---")
    comparison_text.append(f"Akurasi AI: {ai_acc:.2%}")
    comparison_text.append(f"Akurasi Lexicon: {lex_acc:.2%}")
    if ai_acc > lex_acc:
        comparison_text.append(f"Hasil: Metode AI lebih akurat dibandingkan Lexicon sebesar {ai_acc - lex_acc:.2%}")
    elif lex_acc > ai_acc:
        comparison_text.append(f"Hasil: Metode Lexicon lebih akurat dibandingkan AI sebesar {lex_acc - ai_acc:.2%}")
    else:
        comparison_text.append("Hasil: Kedua metode memiliki akurasi yang sama.")
        
    comparison_str = "\n".join(comparison_text)
    print(comparison_str)
    
    # Save results to a file
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    summary_path = os.path.join("data", "processed", "evaluation_summary.txt")
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("==================================================\n")
        f.write("      EVALUASI PERBANDINGAN METODE SENTIMEN      \n")
        f.write("      (GROUND TRUTH: PENDAPAT MANUAL USER)      \n")
        f.write("==================================================\n")
        f.write(f"Jumlah Data Terlabeli Manual: {len(df_eval)}\n\n")
        f.write(ai_summary)
        f.write(lex_summary)
        f.write(comparison_str)
        f.write("\n")
        
    print(f"\nSummary saved to {summary_path}")

if __name__ == "__main__":
    main()
