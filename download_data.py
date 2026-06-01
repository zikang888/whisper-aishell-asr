#!/usr/bin/env python3
"""
AIShell-like Chinese Dataset Downloader
Downloads a small Chinese speech dataset for demonstration
"""

import os
import requests
from pathlib import Path

def download_with_progress(url, output_path):
    """Download file with progress display"""
    print(f"Downloading from: {url}")
    print(f"To: {output_path}")
    
    try:
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        print(f"Total size: {total_size / (1024*1024):.1f} MB")
        
        downloaded = 0
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size > 0:
                        progress = (downloaded / total_size) * 100
                        if downloaded % (10*1024*1024) == 0:  # Print every 10MB
                            print(f"Progress: {progress:.1f}% ({downloaded / (1024*1024):.1f} MB)")
        
        print(f"✓ Download complete!")
        return True
        
    except Exception as e:
        print(f"✗ Download failed: {e}")
        return False

def main():
    print("=" * 60)
    print("  AIShell Dataset Downloader")
    print("=" * 60)
    print()
    
    # Check disk space
    import shutil
    total, used, free = shutil.disk_usage("/")
    print(f"Disk space: {free // (1024**3)} GB free / {total // (1024**3)} GB total")
    print()
    
    # AIShell dataset URLs (corrected)
    urls = [
        # This is a placeholder - real AIShell is available from:
        # https://www.openslr.org/18/
        # Direct link: data_aishell.tgz (you need to manually download)
    ]
    
    print("Available download options:")
    print("1. AIShell from OpenSLR (requires manual download)")
    print("2. Use Hugging Face Common Voice Chinese")
    print("3. Use Hugging Face Multilingual LibriSpeech Chinese")
    print()
    
    choice = input("Enter your choice (1/2/3): ").strip()
    
    if choice == "1":
        print("\n" + "=" * 60)
        print("Manual Download Instructions:")
        print("=" * 60)
        print("""
1. Visit: https://www.openslr.org/resources/18/
2. Download: data_aishell.tgz (or data_aishell.tgz.1, .2, etc.)
3. Place the file in: /root/autodl-tmp/asr-aishell/
4. Extract: tar -xzf data_aishell.tgz
5. Run training: python train_aishell.py
        """)
        
    elif choice == "2":
        print("\nDownloading Common Voice Chinese...")
        # This would require registration on Hugging Face
        print("⚠️ Common Voice requires authentication")
        print("Alternative: Use option 3")
        
    elif choice == "3":
        print("\nDownloading Multilingual LibriSpeech Chinese...")
        print("This will download a subset for demonstration...")
        
        # Download using datasets library
        os.system("""
            python3 << 'EOF'
            from datasets import load_dataset
            
            print("Downloading Chinese subset from Multilingual LibriSpeech...")
            dataset = load_dataset(
                "facebook/multilingual_librispeech", 
                "chinese", 
                split="train", 
                trust_remote_code=True
            )
            
            print(f"Downloaded {len(dataset)} samples")
            print("Now run: python train_aishell.py")
            EOF
        """)
    
    print("\n" + "=" * 60)
    print("After downloading data, run:")
    print("  python train_aishell.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
