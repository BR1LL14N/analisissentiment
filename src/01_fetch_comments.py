import os
import re
import pandas as pd
from googleapiclient.discovery import build
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def extract_video_id(url_or_id):
    """
    Extracts the YouTube Video ID from a URL or returns the input if it's already an ID.
    """
    if not url_or_id:
        return None
    url_or_id = url_or_id.strip()
    # If it's already a simple 11-character ID
    if len(url_or_id) == 11 and '/' not in url_or_id:
        return url_or_id
    # Regex to extract video id from various YouTube URL formats (watch?v=, embed/, v/, live/, shorts/, youtu.be/)
    regex = r'(?:v=|embed\/|v\/|shorts\/|live\/|youtu\.be\/|\/vi\/)([^"&?\/\s]{11})'
    match = re.search(regex, url_or_id)
    if match:
        return match.group(1)
    return None


def fetch_youtube_comments(api_key, video_id, max_results=200):
    """
    Fetches comments from a YouTube video using the YouTube Data API v3.
    """
    youtube = build('youtube', 'v3', developerKey=api_key)
    comments = []
    next_page_token = None
    
    print(f"Starting to fetch comments for video: {video_id}")
    
    try:
        while len(comments) < max_results:
            # Determine maximum comments to fetch in this batch
            batch_size = min(100, max_results - len(comments))
            
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=batch_size,
                textFormat="plainText",
                pageToken=next_page_token
            )
            response = request.execute()
            
            for item in response.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                comments.append({
                    "comment_id": item["id"],
                    "author": snippet.get("authorDisplayName", "Unknown"),
                    "text": snippet.get("textDisplay", ""),
                    "like_count": snippet.get("likeCount", 0),
                    "published_at": snippet.get("publishedAt", "")
                })
                if len(comments) >= max_results:
                    break
            
            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
                
            print(f"Fetched {len(comments)} comments so far...")
            
    except Exception as e:
        print(f"Error fetching comments: {e}")
        
    print(f"Completed! Total comments fetched: {len(comments)}")
    return pd.DataFrame(comments)

def get_last_video_id(cache_path):
    """
    Reads the cached Video ID from a file.
    Returns None if no cache file exists.
    """
    if os.path.exists(cache_path):
        with open(cache_path, 'r') as f:
            return f.read().strip()
    return None

def save_last_video_id(cache_path, video_id):
    """
    Saves the current Video ID to a cache file for future comparison.
    """
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, 'w') as f:
        f.write(video_id)

def main():
    api_key = os.getenv("YOUTUBE_API_KEY")
    video_input = os.getenv("TARGET_VIDEO_ID")
    max_comments = int(os.getenv("MAX_COMMENTS", 200))

    if not api_key:
        print("Error: YOUTUBE_API_KEY is not set in .env file.")
        return

    if not video_input:
        video_input = input("Enter YouTube Video URL or Video ID: ")

    video_id = extract_video_id(video_input)
    if not video_id:
        print(f"Error: Invalid YouTube Video URL or ID: '{video_input}'")
        return

    raw_dir = os.path.join("data", "raw")
    raw_path = os.path.join(raw_dir, "comments_raw.csv")
    cache_path = os.path.join(raw_dir, "last_video_id.txt")

    # === MEKANISME CACHE: Cek apakah Video ID berubah ===
    last_video_id = get_last_video_id(cache_path)

    if last_video_id == video_id and os.path.exists(raw_path):
        print(f"Video ID tidak berubah ({video_id}).")
        print(f"Menggunakan data komentar yang sudah ada di: {raw_path}")
        print(f"Jika ingin mengambil ulang, hapus file: {cache_path}")
        return

    if last_video_id and last_video_id != video_id:
        print(f"Video ID berubah: [{last_video_id}] → [{video_id}]")
        print("Data komentar lama akan ditimpa dengan komentar dari video baru...")
    else:
        print(f"Mengambil komentar untuk video pertama kali: {video_id}")

    # Fetch comments dari YouTube API
    df = fetch_youtube_comments(api_key, video_id, max_results=max_comments)

    if df.empty:
        print("No comments fetched. Please check the video ID or if comments are disabled.")
        return

    # Simpan komentar baru ke CSV (menimpa file lama jika ada)
    os.makedirs(raw_dir, exist_ok=True)
    df.to_csv(raw_path, index=False, encoding='utf-8-sig')
    print(f"Successfully saved {len(df)} raw comments to {raw_path}")

    # Simpan Video ID saat ini sebagai cache untuk perbandingan berikutnya
    save_last_video_id(cache_path, video_id)
    print(f"Video ID disimpan ke cache: {cache_path}")

if __name__ == "__main__":
    main()

