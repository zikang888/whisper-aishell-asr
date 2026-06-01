#!/usr/bin/env python3
"""
Simplified training script with limited dataset
"""
import os
import sys
import json
import time
import random
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

import torch
import evaluate
import numpy as np
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Audio, load_from_disk
from dataclasses import dataclass
from typing import Any, Dict, List, Union

from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    WhisperFeatureExtractor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    set_seed
)

# Load environment variables
load_dotenv("/root/autodl-tmp/asr-aishell/.env")

# Set Hugging Face mirror
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "/root/autodl-tmp/hf_cache"

print("=" * 60)
print("Whisper AISHELL Training (Simplified)")
print("=" * 60)

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_features = [
            {"input_features": feature["input_features"]} for feature in features
        ]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        batch["labels"] = labels

        return batch

def prepare_dataset(batch, processor, feature_extractor, tokenizer, model_name):
    audio = batch["audio"]
    batch["input_features"] = feature_extractor(
        audio["array"], sampling_rate=audio["sampling_rate"]
    ).input_features[0]
    batch["labels"] = tokenizer(batch["text"]).input_ids
    return batch

def compute_metrics(pred, tokenizer, metric_wer, metric_cer):
    pred_ids = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * metric_wer.compute(predictions=pred_str, references=label_str)
    cer = 100 * metric_cer.compute(predictions=pred_str, references=label_str)

    return {
        "wer": wer,
        "cer": cer,
        "word_accuracy": 100 - wer,
        "character_accuracy": 100 - cer
    }

def main():
    # Configuration
    model_name = "openai/whisper-small"
    output_dir = "/root/autodl-tmp/aishell_final_output"
    language = "chinese"
    task = "transcribe"
    max_train_steps = 3000
    eval_steps = 300
    save_steps = 600
    per_device_train_batch_size = 4
    per_device_eval_batch_size = 4
    gradient_accumulation_steps = 4
    learning_rate = 1e-4
    warmup_steps = 300
    fp16 = True

    print(f"\n[CONFIG] Model: {model_name}")
    print(f"[CONFIG] Language: {language}")
    print(f"[CONFIG] Task: {task}")
    print(f"[CONFIG] Output directory: {output_dir}")

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Set seed for reproducibility
    set_seed(42)

    # Load processor
    print("\n[INFO] Loading processor...")
    processor = WhisperProcessor.from_pretrained(model_name, language=language, task=task)
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    tokenizer = WhisperTokenizer.from_pretrained(model_name, language=language, task=task)

    # Load model
    print("\n[INFO] Loading model...")
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []

    # Load and prepare dataset
    print("\n[INFO] Loading dataset...")
    data_path = Path("/root/autodl-tmp/asr-aishell/data")
    transcript_file = data_path / "transcript" / "aishell_transcript_v0.8.txt"
    wav_dir = data_path / "wav"

    print("[INFO] Reading transcript file...")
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

    # Find all WAV files
    print("[INFO] Finding WAV files...")
    audio_files = list(wav_dir.rglob("*.wav"))
    print(f"[INFO] Found {len(audio_files)} WAV files")

    # Load dataset with limit
    print("\n[INFO] Loading dataset...")
    data = []
    for audio_file in tqdm(audio_files, desc="Loading audio files"):
        wav_id = audio_file.stem
        if wav_id in transcripts:
            data.append({
                "audio": str(audio_file),
                "text": transcripts[wav_id]
            })
            if len(data) >= 20000:  # Limit to 20K for manageable training
                break

    print(f"[INFO] Loaded {len(data)} samples")

    # Split into train/validation/test
    random.seed(42)
    random.shuffle(data)

    n_total = len(data)
    n_train = int(n_total * 0.8)
    n_val = int(n_total * 0.1)

    train_data = data[:n_train]
    val_data = data[n_train:n_train+n_val]
    test_data = data[n_train+n_val:]

    print(f"[INFO] Train: {len(train_data)}, Validation: {len(val_data)}, Test: {len(test_data)}")

    # Create datasets
    dataset_dict = DatasetDict({
        "train": Dataset.from_list(train_data),
        "validation": Dataset.from_list(val_data),
        "test": Dataset.from_list(test_data)
    })
    dataset_dict = dataset_dict.cast_column("audio", Audio(sampling_rate=16000))

    # Prepare dataset
    print("\n[INFO] Preparing dataset...")
    dataset = dataset_dict.map(
        lambda x: prepare_dataset(x, processor, feature_extractor, tokenizer, model_name),
        remove_columns=dataset_dict["train"].column_names,
        num_proc=1
    )

    # Load evaluation metrics
    metric_wer = evaluate.load("wer")
    metric_cer = evaluate.load("cer")

    # Data collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        max_steps=max_train_steps,
        gradient_checkpointing=False,
        fp16=fp16,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        logging_steps=50,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        dataloader_num_workers=2,
        remove_unused_columns=False,
        predict_with_generate=True,
        generation_max_length=225,
        report_to="none"
    )

    # Trainer
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=data_collator,
        compute_metrics=lambda pred: compute_metrics(pred, tokenizer, metric_wer, metric_cer),
        tokenizer=processor.feature_extractor
    )

    # Train!
    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)

    start_time = time.time()
    trainer.train()
    total_time = time.time() - start_time

    # Save final model
    final_model_dir = Path(output_dir) / "final"
    trainer.save_model(str(final_model_dir))
    processor.save_pretrained(str(final_model_dir))

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 60)

    test_results = trainer.evaluate(eval_dataset=dataset["test"])

    print(f"\nFinal Test Results:")
    for key, value in test_results.items():
        print(f"  {key}: {value:.4f}")

    # Save evaluation results
    with open(Path(output_dir) / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(test_results, f, ensure_ascii=False, indent=2)

    # Summary
    hours = total_time / 3600
    print(f"\n" + "=" * 60)
    print(f"TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total training time: {total_time:.2f}s ({hours:.2f}h)")
    print(f"Final model saved to: {final_model_dir}")
    print(f"Evaluation results saved to: {Path(output_dir) / 'evaluation_results.json'}")

    return 0

if __name__ == "__main__":
    sys.exit(main())

