import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix

def main():
    manual_path = os.path.join("data", "processed", "comments_manual.csv")
    clean_path = os.path.join("data", "processed", "comments_clean.csv")
    output_dir = os.path.join("data", "processed")
    
    if not os.path.exists(manual_path) or not os.path.exists(clean_path):
        print(f"Error: Manual comments or clean comments files not found.")
        print("Please make sure both comments_manual.csv and comments_clean.csv exist.")
        return
        
    df_manual = pd.read_csv(manual_path)
    df_clean = pd.read_csv(clean_path)
    
    # Check columns
    if 'comment_id' not in df_manual.columns or 'comment_id' not in df_clean.columns:
        print("Error: Column 'comment_id' not found in one of the files.")
        return
        
    if 'manual_label' not in df_manual.columns:
        print("Error: Column 'manual_label' not found in comments_manual.csv.")
        return
        
    # Standardize manual labels
    df_manual['manual_label'] = df_manual['manual_label'].astype(str).str.strip().str.lower()
    df_manual = df_manual[df_manual['manual_label'].isin(['positif', 'negatif', 'netral'])]
    
    if df_manual.empty:
        print("Warning: Belum ada label manual yang diisi di comments_manual.csv. Lewati visualisasi.")
        return
        
    # Merge predictions
    df = pd.merge(df_manual[['comment_id', 'manual_label']], df_clean, on='comment_id', how='inner')
    
    if df.empty:
        print("Error: Tidak ada data kecocokan comment_id untuk visualisasi.")
        return
        
    if 'ai_label' not in df.columns or 'lexicon_label' not in df.columns:
        print("Error: Kolom 'ai_label' atau 'lexicon_label' tidak ditemukan.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    print("Generating visualizations...")
    
    # 1. Bar Chart: Sentiment Distribution Comparison (3 groups)
    plt.figure(figsize=(10, 6))
    
    ai_counts = df['ai_label'].value_counts()
    lex_counts = df['lexicon_label'].value_counts()
    man_counts = df['manual_label'].value_counts()
    
    # Align classes
    classes = ['positif', 'negatif', 'netral']
    ai_counts = [ai_counts.get(c, 0) for c in classes]
    lex_counts = [lex_counts.get(c, 0) for c in classes]
    man_counts = [man_counts.get(c, 0) for c in classes]
    
    x = range(len(classes))
    width = 0.25
    
    plt.bar([i - width for i in x], man_counts, width, label='Ground Truth (Manual)', color='#4A90E2')
    plt.bar([i for i in x], ai_counts, width, label='AI (NVIDIA NIM)', color='#76B900')
    plt.bar([i + width for i in x], lex_counts, width, label='Lexicon-Based (InSet)', color='#FF786D')
    
    plt.xlabel('Kategori Sentimen')
    plt.ylabel('Jumlah Komentar')
    plt.title('Perbandingan Distribusi Sentimen Terhadap Ground Truth')
    plt.xticks(x, classes)
    plt.legend()
    plt.tight_layout()
    
    dist_path = os.path.join(output_dir, "sentiment_distribution.png")
    plt.savefig(dist_path, dpi=150)
    plt.close()
    print(f"Saved sentiment distribution chart to {dist_path}")
    
    # 2. Confusion Matrix Heatmaps (Side-by-side)
    labels = sorted(list(df['manual_label'].unique()))
    cm_ai = confusion_matrix(df['manual_label'], df['ai_label'], labels=labels)
    cm_lex = confusion_matrix(df['manual_label'], df['lexicon_label'], labels=labels)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # AI Heatmap
    sns.heatmap(cm_ai, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_xlabel('Prediksi (AI)')
    axes[0].set_ylabel('Sebenarnya (Manual)')
    axes[0].set_title('Confusion Matrix: AI vs Manual')
    
    # Lexicon Heatmap
    sns.heatmap(cm_lex, annot=True, fmt='d', cmap='Oranges', xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_xlabel('Prediksi (Lexicon)')
    axes[1].set_ylabel('Sebenarnya (Manual)')
    axes[1].set_title('Confusion Matrix: Lexicon vs Manual')
    
    plt.suptitle('Perbandingan Confusion Matrix Terhadap Ground Truth', fontsize=14, y=0.98)
    plt.tight_layout()
    
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved combined confusion matrix heatmap to {cm_path}")
    
    # 3. Word Cloud for Positive and Negative (using manual labels as reference)
    positive_comments = " ".join(df[df['manual_label'] == 'positif']['clean_text'].astype(str))
    negative_comments = " ".join(df[df['manual_label'] == 'negatif']['clean_text'].astype(str))
    
    # Positive Word Cloud
    if positive_comments.strip():
        wordcloud_pos = WordCloud(width=800, height=400, background_color='white', max_words=100, colormap='Greens').generate(positive_comments)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud_pos, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud - Komentar Positif (Ground Truth Manual)', fontsize=15)
        plt.tight_layout()
        wc_pos_path = os.path.join(output_dir, "wordcloud_positive.png")
        plt.savefig(wc_pos_path, dpi=150)
        plt.close()
        print(f"Saved positive word cloud to {wc_pos_path}")
    else:
        print("Skip generating positive word cloud (no positive comments in manual label).")
        
    # Negative Word Cloud
    if negative_comments.strip():
        wordcloud_neg = WordCloud(width=800, height=400, background_color='white', max_words=100, colormap='Reds').generate(negative_comments)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud_neg, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud - Komentar Negatif (Ground Truth Manual)', fontsize=15)
        plt.tight_layout()
        wc_neg_path = os.path.join(output_dir, "wordcloud_negative.png")
        plt.savefig(wc_neg_path, dpi=150)
        plt.close()
        print(f"Saved negative word cloud to {wc_neg_path}")
    else:
        print("Skip generating negative word cloud (no negative comments in manual label).")
        
    print("All visualizations created successfully!")

if __name__ == "__main__":
    main()
