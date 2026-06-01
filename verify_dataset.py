#!/usr/bin/env python3
"""
验证AISHELL数据集加载
"""

import os
import sys
import random
from pathlib import Path
from datasets import Dataset, DatasetDict, Audio
from tqdm import tqdm

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

print("=" * 60)
print("Verifying AISHELL Dataset Loading")
print("=" * 60)

data_path = Path("/root/autodl-tmp/asr-aishell/data")
transcript_file = data_path / "transcript" / "aishell_transcript_v0.8.txt"
wav_dir = data_path / "wav"

print(f"\nData path: {data_path}")
print(f"Transcript file: {transcript_file.exists()}")
print(f"WAV directory: {wav_dir.exists()}")

if not transcript_file.exists() or not wav_dir.exists():
    print("[ERROR] Dataset not found!")
    sys.exit(1)

print("\n[INFO] Reading transcript file...")
transcripts = {}
with open(transcript_file, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        wav_id = parts[0]
        text = " ".join(parts[1:])
        transcripts[wav_id] = text

print(f"[INFO] Total transcripts: {len(transcripts)}")

print("\n[INFO] Finding WAV files...")
audio_files = list(wav_dir.rglob("*.wav"))
print(f"[INFO] Found {len(audio_files)} WAV files")

# Load sample data
print("\n[INFO] Loading sample data...")
data = []
for audio_file in audio_files[:1000]:
    wav_id = audio_file.stem
    if wav_id in transcripts:
        data.append({
            "audio": str(audio_file),
            "text": transcripts[wav_id]
        })

print(f"[INFO] Loaded {len(data)} samples")

print("\nSample data:")
for i in range(min(5, len(data))):
    print(f"  [{i+1}] Audio: {data[i]['audio']}")
    print(f"      Text: {data[i]['text']}")

# Create small dataset
random.seed(42)
random.shuffle(data)
n_train = 800
n_val = 100
n_test = 100

train_data = data[:n_train]
val_data = data[n_train:n_train+n_val]
test_data = data[n_train+n_val:]

dataset_dict = DatasetDict({
    "train": Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data),
    "test": Dataset.from_list(test_data)
})

dataset_dict = dataset_dict.cast_column("audio", Audio(sampling_rate=16000))

print(f"\n[INFO] Dataset created!")
print(f"  Train: {len(dataset_dict['train'])}")
print(f"  Validation: {len(dataset_dict['validation'])}")
print(f"  Test: {len(dataset_dict['test'])}")

print("\n[SUCCESS] AISHELL dataset loaded successfully!")

