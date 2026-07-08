import os
import requests

def download_file(url, dest_path):
    # Check if file already exists locally
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"File {dest_path} already exists. Skipping download.")
        return True
        
    print(f"Downloading {url}...")
    try:
        response = requests.get(url, timeout=15)
        if response.status_code == 200:
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            with open(dest_path, 'wb') as f:
                f.write(response.content)
            print(f"Saved to {dest_path}")
            return True
        else:
            print(f"Failed to download {url}. Status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        return False

if __name__ == "__main__":
    lexicon_dir = os.path.join("data", "lexicon")
    
    pos_url = "https://raw.githubusercontent.com/fajri91/InSet/master/positive.tsv"
    neg_url = "https://raw.githubusercontent.com/fajri91/InSet/master/negative.tsv"
    
    pos_path = os.path.join(lexicon_dir, "positive.tsv")
    neg_path = os.path.join(lexicon_dir, "negative.tsv")
    
    pos_ok = download_file(pos_url, pos_path)
    neg_ok = download_file(neg_url, neg_path)
    
    if pos_ok and neg_ok:
        print("Done downloading/loading lexicon!")
    else:
        print("Warning: Some lexicon files could not be verified/downloaded.")

