import os
import subprocess
import sys

def run_script(script_path):
    print(f"\n==================================================")
    print(f"RUNNING: {script_path}")
    print(f"==================================================")
    
    # Run using the python executable of current virtual environment if available,
    # otherwise fallback to system python
    python_exe = os.path.join(".venv", "Scripts", "python.exe")
    if not os.path.exists(python_exe):
        python_exe = sys.executable
        
    result = subprocess.run([python_exe, script_path], capture_output=False)
    if result.returncode != 0:
        print(f"Error: {script_path} failed with return code {result.returncode}")
        sys.exit(result.returncode)

def main():
    print("=== PIPELINE ANALISIS SENTIMEN YOUTUBE ===")
    
    # 1. Download Lexicon
    run_script(os.path.join("src", "download_lexicon.py"))
    
    # 2. Fetch comments from YouTube API
    run_script(os.path.join("src", "01_fetch_comments.py"))
    
    # 3. Preprocess comments (Cleaning, Slang normalisation, Stemming)
    run_script(os.path.join("src", "02_preprocess.py"))
    
    # 4. Analyze Sentiment with NVIDIA NIM AI
    run_script(os.path.join("src", "03_sentiment_ai.py"))
    
    # 5. Analyze Sentiment with InSet Lexicon
    run_script(os.path.join("src", "04_sentiment_lexicon.py"))
    
    # 6. Evaluate and Compare Results
    run_script(os.path.join("src", "05_evaluate.py"))
    
    # 7. Generate Visualizations
    run_script(os.path.join("src", "06_visualize.py"))
    
    print("\n==================================================")
    print("Pipeline completed successfully! Check 'data/processed/' for output files and graphs.")
    print("==================================================")

if __name__ == "__main__":
    main()
