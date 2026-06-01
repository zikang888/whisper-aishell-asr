#!/usr/bin/env python3
import os
import tarfile
from pathlib import Path
from tqdm import tqdm


def main():
    wav_dir = Path("/root/autodl-tmp/asr-aishell/data/wav")
    extracted_dir = wav_dir / "extracted"
    extracted_dir.mkdir(exist_ok=True)

    tar_files = sorted(list(wav_dir.glob("S*.tar.gz")))
    print(f"Found {len(tar_files)} tar.gz files to extract")

    for tar_file in tqdm(tar_files, desc="Extracting"):
        try:
            with tarfile.open(tar_file, "r:gz") as tar:
                tar.extractall(path=extracted_dir)
        except Exception as e:
            print(f"Error extracting {tar_file}: {e}")

    print("Extraction complete!")
    print(f"Checking extracted directory structure...")
    train_dir = extracted_dir / "train"
    if train_dir.exists():
        subdirs = sorted(list(train_dir.glob("S*")))
        print(f"Found {len(subdirs)} speaker directories in train/")
        total_wavs = 0
        for subdir in subdirs[:5]:  # Check first 5
            wavs = list(subdir.glob("*.wav"))
            total_wavs += len(wavs)
        print(f"First 5 directories have {total_wavs} wav files total")


if __name__ == "__main__":
    main()
