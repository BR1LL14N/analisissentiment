import os
import pandas as pd
from nltk.tokenize import word_tokenize

def load_lexicon(path):
    """
    Loads InSet Lexicon (TSV file) and returns it as a dictionary {word: score}.
    Supports files with or without headers.
    """
    if not os.path.exists(path):
        print(f"Warning: Lexicon file not found at {path}")
        return {}
    
    try:
        # InSet typically has columns: word, weight (tab-separated)
        df = pd.read_csv(path, sep="\t", header=None)
        
        # Check if the first row is a header and drop it
        if df.iloc[0, 0] == "word" or str(df.iloc[0, 1]).isalpha():
            df = df.iloc[1:]
            
        # Convert weight to integer
        df[1] = pd.to_numeric(df[1], errors='coerce').fillna(0).astype(int)
        
        # Create dictionary
        lexicon_dict = dict(zip(df[0].str.lower(), df[1]))
        return lexicon_dict
    except Exception as e:
        print(f"Error reading lexicon {path}: {e}")
        return {}

def calculate_sentiment_score(tokens, pos_dict, neg_dict):
    """
    Calculates the sentiment score for a list of tokens based on positive and negative lexicons.
    """
    score = 0
    words_found = []
    
    for token in tokens:
        token = token.lower()
        word_score = 0
        found = False
        
        # Check in positive lexicon
        if token in pos_dict:
            word_score += pos_dict[token]
            found = True
            
        # Check in negative lexicon (which has negative values, so we add them)
        if token in neg_dict:
            word_score += neg_dict[token]
            found = True
            
        if found:
            score += word_score
            words_found.append(f"{token}({word_score})")
            
    # Classify sentiment label based on score
    if score > 0:
        label = "positif"
    elif score < 0:
        label = "negatif"
    else:
        label = "netral"
        
    return score, label, ", ".join(words_found)

def main():
    processed_path = os.path.join("data", "processed", "comments_clean.csv")
    pos_lex_path = os.path.join("data", "lexicon", "positive.tsv")
    neg_lex_path = os.path.join("data", "lexicon", "negative.tsv")
    
    if not os.path.exists(processed_path):
        print(f"Error: Processed comments file not found at {processed_path}. Please run preprocess script first.")
        return
        
    if not os.path.exists(pos_lex_path) or not os.path.exists(neg_lex_path):
        print("Error: Lexicon files positive.tsv or negative.tsv not found in data/lexicon/.")
        print("Please run download_lexicon.py first.")
        return
        
    print("Loading InSet Lexicons...")
    pos_dict = load_lexicon(pos_lex_path)
    neg_dict = load_lexicon(neg_lex_path)
    print(f"Loaded {len(pos_dict)} positive words and {len(neg_dict)} negative words.")
    
    print(f"Loading comments from {processed_path}...")
    df = pd.read_csv(processed_path)

    # Check if we have the clean_text column
    if 'clean_text' not in df.columns:
        print("Error: 'clean_text' column not found in dataset. Please run preprocess script first.")
        return
        
    scores = []
    labels = []
    matches = []
    
    print("Calculating lexicon-based sentiment scores...")
    for index, row in df.iterrows():
        clean_txt = str(row['clean_text'])
        tokens = word_tokenize(clean_txt)
        
        score, label, matched_words = calculate_sentiment_score(tokens, pos_dict, neg_dict)
        scores.append(score)
        labels.append(label)
        matches.append(matched_words)
        
    df['lexicon_score'] = scores
    df['lexicon_label'] = labels
    df['lexicon_matches'] = matches
    
    # Save the updated dataframe
    df.to_csv(processed_path, index=False, encoding='utf-8-sig')
    print(f"Successfully saved Lexicon sentiment labels to {processed_path}")
    
    # Print basic summary
    print("\n--- Lexicon Sentiment Distribution ---")
    print(df['lexicon_label'].value_counts())

if __name__ == "__main__":
    main()
