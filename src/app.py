import os
import pandas as pd
from flask import Flask, render_template, send_from_directory

# Get absolute path to project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
template_dir = os.path.join(project_root, 'templates')
static_dir = os.path.join(project_root, 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

@app.route('/')
def index():
    manual_path = os.path.join(project_root, "data", "processed", "comments_manual.csv")
    clean_path = os.path.join(project_root, "data", "processed", "comments_clean.csv")
    
    if not os.path.exists(manual_path) or not os.path.exists(clean_path):
        return render_template('index.html', error="File data comments_manual.csv atau comments_clean.csv tidak ditemukan. Harap jalankan pipeline terlebih dahulu.")
        
    df_manual = pd.read_csv(manual_path)
    df_clean = pd.read_csv(clean_path)
    
    # Standardize manual labels
    df_manual['manual_label'] = df_manual['manual_label'].astype(str).str.strip().str.lower()
    df_labeled = df_manual[df_manual['manual_label'].isin(['positif', 'negatif', 'netral'])]
    
    if df_labeled.empty:
        return render_template('index.html', error="Belum ada label manual yang diisi di comments_manual.csv. Silakan isi terlebih dahulu untuk melihat dashboard.")
        
    # Merge predictions
    df_eval = pd.merge(df_labeled[['comment_id', 'manual_label']], df_clean, on='comment_id', how='inner')
    
    if df_eval.empty:
        return render_template('index.html', error="Tidak ditemukan komentar yang cocok antara comments_manual.csv dan comments_clean.csv.")
        
    total_comments = len(df_eval)
    
    # Calculate counts and accuracies
    ai_correct = (df_eval['ai_label'] == df_eval['manual_label']).sum()
    lex_correct = (df_eval['lexicon_label'] == df_eval['manual_label']).sum()
    
    ai_accuracy = (ai_correct / total_comments) * 100
    lex_accuracy = (lex_correct / total_comments) * 100
    
    # Prepare comments data for presentation
    comments_list = []
    for _, row in df_eval.iterrows():
        comments_list.append({
            'comment_id': row.get('comment_id', ''),
            'author': row.get('author', 'Unknown'),
            'text': row.get('text', ''),
            'clean_text': row.get('clean_text', ''),
            'manual_label': row.get('manual_label', ''),
            'ai_label': row.get('ai_label', ''),
            'lexicon_label': row.get('lexicon_label', ''),
            'ai_correct': row.get('ai_label', '') == row.get('manual_label', ''),
            'lex_correct': row.get('lexicon_label', '') == row.get('manual_label', ''),
            'like_count': int(row.get('like_count', 0))
        })
        
    # Check if visualization charts exist
    dist_exists = os.path.exists(os.path.join(project_root, "data", "processed", "sentiment_distribution.png"))
    cm_exists = os.path.exists(os.path.join(project_root, "data", "processed", "confusion_matrix.png"))
    
    return render_template(
        'index.html',
        comments=comments_list,
        total=total_comments,
        ai_correct=int(ai_correct),
        ai_accuracy=round(ai_accuracy, 2),
        lex_correct=int(lex_correct),
        lex_accuracy=round(lex_accuracy, 2),
        dist_exists=dist_exists,
        cm_exists=cm_exists
    )

@app.route('/charts/<path:filename>')
def serve_charts(filename):
    processed_dir = os.path.join(project_root, "data", "processed")
    return send_from_directory(processed_dir, filename)

if __name__ == '__main__':
    print("Membuka server Flask di http://127.0.0.1:5000/")
    app.run(debug=True, port=5000)
