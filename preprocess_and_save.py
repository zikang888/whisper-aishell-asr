#!/usr/bin/env python3
"""
Preprocess dataset and save to disk
"""
import os
import sys
import random
from pathlib import Path
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Audio, load_from_disk
from transformers import WhisperFeatureExtractor, WhisperTokenizer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

model_name = "openai/whisper-small"
language = "chinese"
task = "transcribe"
save_dir = Path("/root/autodl-tmp/aishell_preprocessed")
save_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("Preprocessing and Saving Dataset")
print("=" * 60)

# Load processor components
print("\n[INFO] Loading feature extractor and tokenizer...")
feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
tokenizer = WhisperTokenizer.from_pretrained(model_name, language=language, task=task)

# Load dataset
data_path = Path("/root/autodl-tmp/asr-aishell/data")
transcript_file = data_path / "transcript" / "aishell_transcript_v0.8.txt"
wav_dir = data_path / "wav"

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

# Load dataset
data = []
for audio_file in tqdm(audio_files, desc="Loading audio paths"):
    wav_id = audio_file.stem
    if wav_id in transcripts:
        data.append({
            "audio": str(audio_file),
            "text": transcripts[wav_id]
        })

print(f"[INFO] Loaded {len(data)} samples")

# Split into train/validation/test
random.seed(42)
random.shuffle(data)

n_total = len(data)
n_train = int(n_total * 0.8)
n_val = min(int(n_total * 0.1), 2000)
n_test = min(int(n_total * 0.1), 2000)

train_data = data[:n_train]
val_data = data[n_train:n_train+n_val]
test_data = data[n_train+n_val:n_train+n_val+n_test]

print(f"[INFO] Train: {len(train_data)}, Validation: {len(val_data)}, Test: {len(test_data)}")

# Create datasets
dataset_dict = DatasetDict({
    "train": Dataset.from_list(train_data),
    "validation": Dataset.from_list(val_data),
    "test": Dataset.from_list(test_data)
})

# Cast audio column
dataset_dict = dataset_dict.cast_column("audio", Audio(sampling_rate=16000))

# Define prepare function
def prepare_dataset(batch):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["text"]).input_ids
    return batch

# Process and save each split separately
for split_name, split_data in dataset_dict.items():
    print(f"\n[INFO] Processing {split_name} split...")
    processed_split = split_data.map(
        prepare_dataset,
        remove_columns=split_data.column_names,
        num_proc=1
    )
    save_path = save_dir / split_name
    processed_split.save_to_disk(save_path)
    print(f"[INFO] Saved {split_name} split to {save_path}")

print("\n" + "=" * 60)
print("Preprocessing Complete!")
print("=" * 60)

