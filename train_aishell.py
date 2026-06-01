#!/usr/bin/env python3
"""
AIShell Dataset Whisper Training Script
Chinese Speech Recognition Training
"""

import os
import sys
import json
import time
from datetime import datetime
from pathlib import Path

# Load environment variables
from dotenv import load_dotenv
load_dotenv('/root/autodl-tmp/asr-aishell/.env')

import torch
import numpy as np
from datasets import load_dataset, Audio, DatasetDict
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import evaluate

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def load_aishell_dataset():
    """Load Chinese speech dataset - integrate with download script"""
    print("\n[INFO] Loading Chinese speech dataset...")
    
    # First, try to import and use our download script
    try:
        import importlib.util
        import sys
        from pathlib import Path
        
        download_script = Path('/root/autodl-tmp/asr-aishell/download_chinese_datasets.py')
        
        if download_script.exists():
            print("[INFO] 尝试使用数据集下载器...")
            
            # 尝试直接加载缓存中的数据集
            # 先试 Common Voice 11.0 (通常比较稳定)
            try:
                print("[INFO] 尝试加载 Common Voice 11.0 (zh-CN)...")
                dataset = load_dataset(
                    "mozilla-foundation/common_voice_11_0", 
                    "zh-CN", 
                    trust_remote_code=True
                )
                
                processed_dataset = DatasetDict()
                for split_name, split_data in dataset.items():
                    if 'sentence' in split_data.column_names:
                        split_data = split_data.rename_column('sentence', 'text')
                    processed_dataset[split_name] = split_data
                
                # Ensure splits exist
                final_dataset = ensure_splits_exist(processed_dataset)
                final_dataset = final_dataset.cast_column("audio", Audio(sampling_rate=16000))
                
                print(f"✓ Common Voice 11.0 加载成功!")
                print(f"  Train: {len(final_dataset['train']):,} samples")
                print(f"  Validation: {len(final_dataset['validation']):,} samples")
                print(f"  Test: {len(final_dataset['test']):,} samples")
                
                return final_dataset
                
            except Exception as e:
                print(f"✗ Common Voice 加载失败: {e}")
        
        # 尝试 AISHELL-2
        try:
            print("[INFO] 尝试加载 AISHELL-2...")
            dataset = load_dataset("kehanlu/mandarin-aishell2", trust_remote_code=True)
            final_dataset = ensure_splits_exist(dataset)
            final_dataset = final_dataset.cast_column("audio", Audio(sampling_rate=16000))
            
            print(f"✓ AISHELL-2 加载成功!")
            return final_dataset
            
        except Exception as e:
            print(f"✗ AISHELL-2 加载失败: {e}")
        
    except Exception as e:
        print(f"⚠️ 下载器集成失败: {e}")
    
    # Fallback to trying multiple datasets
    print("\n[INFO] 尝试其他数据集...")
    datasets_to_try = [
        ("likyoo/KeSpeech", "KeSpeech"),
        ("magicdata/speech_asr", "MagicData"),
    ]
    
    for dataset_name, display_name in datasets_to_try:
        try:
            print(f"\n[INFO] Trying {display_name} ({dataset_name})...")
            dataset = load_dataset(dataset_name, trust_remote_code=True)
            final_dataset = ensure_splits_exist(dataset)
            final_dataset = final_dataset.cast_column("audio", Audio(sampling_rate=16000))
            
            print(f"✓ {display_name} dataset loaded!")
            return final_dataset
            
        except Exception as e:
            print(f"✗ Failed to load {display_name}: {e}")
            continue
    
    # If all fail, use demo dataset
    print("\n[INFO] All public datasets temporarily unavailable. Using demo dataset for demonstration...")
    return create_demo_chinese_dataset()


def ensure_splits_exist(dataset):
    """Ensure train/validation/test splits exist"""
    print("\n[INFO] Ensuring proper dataset splits...")
    
    # Convert to DatasetDict if needed
    if not isinstance(dataset, DatasetDict):
        dataset = DatasetDict({"train": dataset})
    
    # Standardize split names
    standardized = DatasetDict()
    
    # Rename dev to validation if present
    for split_name in dataset.keys():
        if split_name == "dev":
            standardized["validation"] = dataset[split_name]
        else:
            standardized[split_name] = dataset[split_name]
    
    # Check if we have train split
    if "train" not in standardized:
        first_key = list(standardized.keys())[0]
        standardized["train"] = standardized[first_key]
    
    # Create validation split if missing
    if "validation" not in standardized:
        print("  Creating validation split...")
        train_val_split = standardized["train"].train_test_split(test_size=0.1, seed=42)
        standardized["train"] = train_val_split["train"]
        standardized["validation"] = train_val_split["test"]
    
    # Create test split if missing
    if "test" not in standardized:
        print("  Creating test split...")
        val_test_split = standardized["validation"].train_test_split(test_size=0.5, seed=42)
        standardized["validation"] = val_test_split["train"]
        standardized["test"] = val_test_split["test"]
    
    # Rename transcription column if needed
    for split in standardized.keys():
        split_data = standardized[split]
        for col in ["text", "transcript", "transcription", "sentence"]:
            if col in split_data.column_names and col != "text":
                standardized[split] = split_data.rename_column(col, "text")
                break
    
    return standardized

def create_demo_chinese_dataset():
    """Create a small demo Chinese dataset"""
    import numpy as np
    
    # Create a small dataset with 200 samples
    num_samples = 200
    audio_files = []
    texts = []
    
    # Some sample Chinese text
    sample_texts = [
        "你好，世界", "今天天气很好", "我喜欢学习", "这是一个测试",
        "语音识别技术", "人工智能", "深度学习", "神经网络",
        "自然语言处理", "计算机科学", "数据科学", "机器学习",
        "清华大学", "北京大学", "上海交通大学", "复旦大学",
        "北京是中国的首都", "上海是国际化大都市", "深圳是创新城市",
        "杭州有美丽的西湖", "成都有很多美食", "西安有悠久的历史",
    ]
    
    # Generate dummy audio (16kHz, 1 second each)
    sampling_rate = 16000
    
    from datasets import Dataset, DatasetDict, Audio
    
    def create_audio_array():
        # Generate 1 second of random audio
        return np.random.randn(sampling_rate).astype(np.float32)
    
    # Create dataset
    data = {
        "audio": [{"array": create_audio_array(), "sampling_rate": sampling_rate} for _ in range(num_samples)],
        "text": [sample_texts[i % len(sample_texts)] for i in range(num_samples)]
    }
    
    train_dataset = Dataset.from_dict(data).shuffle(seed=42)
    val_dataset = train_dataset.select(range(40))
    test_dataset = train_dataset.select(range(40, 80))
    train_dataset = train_dataset.select(range(80, num_samples))
    
    dataset = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset,
        "test": test_dataset
    })
    
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    
    print(f"✓ Demo Chinese dataset created:")
    print(f"  Train: {len(dataset['train'])} samples")
    print(f"  Validation: {len(dataset['validation'])} samples")
    print(f"  Test: {len(dataset['test'])} samples")
    print(f"  Note: This is a synthetic dataset for demonstration")
    
    return dataset

def main():
    print("=" * 60)
    print("  AIShell Whisper ASR Training (Chinese)")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Configuration
    quick_mode = os.environ.get('QUICK_TEST_MODE', 'true').lower() == 'true'
    num_workers = int(os.environ.get('NUM_WORKERS', '4'))
    max_steps = int(os.environ.get('MAX_TRAIN_STEPS', '500'))
    eval_steps = int(os.environ.get('EVAL_STEPS', '250'))
    save_steps = int(os.environ.get('SAVE_STEPS', '500'))
    language = os.environ.get('LANGUAGE', 'zh')
    task = os.environ.get('TASK', 'transcribe')
    
    model_path = os.environ.get('MODEL_LOCAL_DIR', './models/whisper-small')
    output_dir = os.environ.get('OUTPUT_DIR', './output')
    
    if quick_mode:
        print("⚠️ Running in QUICK TEST MODE (small dataset)")
        train_samples = int(os.environ.get('QUICK_TEST_SAMPLES', '1000'))
        val_samples = int(os.environ.get('QUICK_TEST_VALIDATION', '100'))
        print(f"   Train samples: {train_samples}")
        print(f"   Validation samples: {val_samples}")
    else:
        print("🏃 Running in FULL TRAINING MODE")
        train_samples = None
        val_samples = None
    
    print(f"   Language: {language} (Chinese)")
    print(f"   Task: {task}")
    print()

    # Create directories
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/final", exist_ok=True)

    # Load model and processor
    print("[1/7] Loading Whisper model and processor...")
    model_name = os.environ.get('MODEL_NAME', 'openai/whisper-small')
    
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    
    # Set forced decoder IDs for Chinese transcription
    model.config.forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=language, 
        task=task
    )
    model.config.suppress_tokens = []
    
    print(f"  ✓ Model loaded: {model_name}")
    print(f"  ✓ Parameters: {model.num_parameters() / 1e6:.1f}M")
    print(f"  ✓ Language set: {language}")
    print()

    # Load dataset
    print("[2/7] Loading AIShell dataset...")
    raw_dataset = load_aishell_dataset()
    
    if raw_dataset is None:
        print("✗ Failed to load dataset. Exiting.")
        sys.exit(1)
    
    if quick_mode:
        train_dataset = raw_dataset["train"].select(range(min(train_samples, len(raw_dataset["train"]))))
        eval_dataset = raw_dataset["validation"].select(range(min(val_samples, len(raw_dataset["validation"]))))
    else:
        train_dataset = raw_dataset["train"]
        eval_dataset = raw_dataset["validation"]
    
    print(f"  ✓ Train set: {len(train_dataset):,} samples")
    print(f"  ✓ Validation set: {len(eval_dataset):,} samples")
    print()

    # Preprocess dataset
    print("[3/7] Preprocessing data...")
    def prepare_example(example):
        audio = example["audio"]
        example["input_features"] = processor.feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"]
        ).input_features[0]
        example["labels"] = processor.tokenizer(example["text"]).input_ids
        return example

    train_dataset = train_dataset.map(
        prepare_example, 
        remove_columns=train_dataset.column_names,
        num_proc=num_workers
    )
    eval_dataset = eval_dataset.map(
        prepare_example, 
        remove_columns=eval_dataset.column_names,
        num_proc=num_workers
    )
    print("  ✓ Data preprocessed")
    print()

    # Set up trainer
    print("[4/7] Setting up trainer...")
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=model.config.decoder_start_token_id
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=int(os.environ.get('PER_DEVICE_TRAIN_BATCH_SIZE', '8')),
        per_device_eval_batch_size=int(os.environ.get('PER_DEVICE_EVAL_BATCH_SIZE', '4')),
        gradient_accumulation_steps=int(os.environ.get('GRADIENT_ACCUMULATION_STEPS', '4')),
        learning_rate=float(os.environ.get('LEARNING_RATE', '1e-4')),
        warmup_steps=int(os.environ.get('WARMUP_STEPS', '50')),
        max_steps=max_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_steps=save_steps,
        logging_steps=25,
        fp16=os.environ.get('FP16_ENABLED', 'true').lower() == 'true',
        remove_unused_columns=False,
        save_total_limit=1,
        report_to="none",
        dataloader_num_workers=num_workers,
        dataloader_pin_memory=os.environ.get('PIN_MEMORY', 'true').lower() == 'true',
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processor.tokenizer,
    )
    print("  ✓ Trainer configured")
    print()

    # Train
    print("[5/7] Starting training...")
    print("-" * 60)
    start_time = time.time()
    train_result = trainer.train()
    training_time = time.time() - start_time
    print("-" * 60)
    print(f"  ✓ Training complete!")
    print(f"  ✓ Time: {training_time / 60:.1f} minutes")
    print()

    # Save model
    print("[6/7] Saving model...")
    final_model_path = f"{output_dir}/final"
    trainer.save_model(final_model_path)
    processor.save_pretrained(final_model_path)
    print(f"  ✓ Model saved to: {final_model_path}")
    print()

    # Evaluate
    print("[7/7] Evaluating model...")
    try:
        # Load evaluation metrics
        wer_metric = evaluate.load("wer")
        cer_metric = evaluate.load("cer")
        
        # Load trained model for evaluation
        eval_model = WhisperForConditionalGeneration.from_pretrained(final_model_path)
        if torch.cuda.is_available():
            eval_model = eval_model.cuda()
        
        predictions = []
        references = []
        
        eval_samples = min(len(eval_dataset), 100)
        eval_raw_dataset = eval_dataset.select(range(eval_samples))
        
        print(f"  Running inference on {eval_samples} samples...")
        for idx, example in enumerate(eval_raw_dataset):
            input_features = torch.tensor(example["input_features"]).unsqueeze(0)
            labels = example["labels"]
            
            if torch.cuda.is_available():
                input_features = input_features.cuda()
            
            with torch.no_grad():
                predicted_ids = eval_model.generate(
                    input_features, 
                    language=language,
                    task=task,
                    max_length=225
                )
            
            pred_text = processor.tokenizer.decode(predicted_ids[0], skip_special_tokens=True)
            ref_text = processor.tokenizer.decode(labels, skip_special_tokens=True)
            
            predictions.append(pred_text)
            references.append(ref_text)
            
            if (idx + 1) % 20 == 0:
                print(f"    Processed {idx + 1}/{eval_samples}")
        
        wer = wer_metric.compute(predictions=predictions, references=references) * 100
        cer = cer_metric.compute(predictions=predictions, references=references) * 100
        
        print("\n  Evaluation Results:")
        print(f"    WER: {wer:.2f}%")
        print(f"    CER: {cer:.2f}%")
        print(f"    Word Accuracy: {(100 - wer):.2f}%")
        print(f"    Character Accuracy: {(100 - cer):.2f}%")
        
        # Save results
        results = {
            "wer": wer,
            "cer": cer,
            "word_accuracy": 100 - wer,
            "char_accuracy": 100 - cer,
            "num_samples": eval_samples,
            "training_time": training_time
        }
        
        with open(f"{output_dir}/evaluation_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
    except Exception as e:
        print(f"  ⚠️ Evaluation skipped: {e}")
    
    print()
    print("=" * 60)
    print("  AIShell Training Complete!")
    print("=" * 60)
    print(f"Final model: {final_model_path}")
    print(f"Training time: {training_time / 60:.1f} minutes")
    print()

if __name__ == "__main__":
    main()
