#!/usr/bin/env python3
"""
中文语音数据集下载脚本
使用镜像加速下载多个中文语音数据集
"""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

# 加载环境变量
load_dotenv('/root/autodl-tmp/asr-aishell/.env')

# 设置HF镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HOME'] = '/root/autodl-tmp/hf_cache'

from datasets import load_dataset, DatasetDict, Audio


def download_dataset(dataset_name, display_name, subset=None):
    """下载指定的数据集"""
    print(f"\n{'='*60}")
    print(f"下载 {display_name} ({dataset_name})")
    print(f"{'='*60}")
    
    try:
        start_time = time.time()
        
        if subset:
            dataset = load_dataset(dataset_name, subset, trust_remote_code=True)
        else:
            dataset = load_dataset(dataset_name, trust_remote_code=True)
        
        download_time = time.time() - start_time
        
        print(f"\n✓ {display_name} 下载成功!")
        print(f"  下载时间: {download_time:.2f} 秒")
        print(f"\n数据集信息:")
        for split_name, split_data in dataset.items():
            print(f"  - {split_name}: {len(split_data):,} 样本")
        
        return dataset
        
    except Exception as e:
        print(f"\n✗ {display_name} 下载失败: {e}")
        return None


def prepare_common_voice():
    """准备Common Voice中文数据集"""
    print("\n准备 Common Voice 中文数据集...")
    
    # Common Voice 有多个中文版本，尝试可用的版本
    cv_versions = [
        ("mozilla-foundation/common_voice_11_0", "zh-CN", "Common Voice 11.0"),
        ("mozilla-foundation/common_voice_13_0", "zh-CN", "Common Voice 13.0"),
        ("mozilla-foundation/common_voice_16_1", "zh-CN", "Common Voice 16.1"),
    ]
    
    for dataset_name, subset, display_name in cv_versions:
        dataset = download_dataset(dataset_name, display_name, subset)
        if dataset is not None:
            # 检查是否有必要的字段
            sample = dataset[list(dataset.keys())[0]][0]
            print(f"\n数据样本字段: {list(sample.keys())}")
            
            # 标准化字段名
            processed_dataset = DatasetDict()
            for split_name, split_data in dataset.items():
                # 重命名字段
                if 'sentence' in split_data.column_names:
                    split_data = split_data.rename_column('sentence', 'text')
                if 'path' in split_data.column_names and 'audio' not in split_data.column_names:
                    split_data = split_data.cast_column('path', Audio(sampling_rate=16000))
                    split_data = split_data.rename_column('path', 'audio')
                elif 'audio' not in split_data.column_names:
                    print(f"⚠️ 警告: {split_name} 没有音频列")
                    continue
                
                processed_dataset[split_name] = split_data
            
            return processed_dataset
    
    return None


def prepare_magic_data():
    """准备 MagicData 数据集"""
    # 尝试 MagicData 相关数据集
    magic_datasets = [
        ("magicdata/speech_asr", None, "MagicData Speech ASR"),
        ("speechcolab/magicdata", None, "MagicData (speechcolab)"),
    ]
    
    for dataset_name, subset, display_name in magic_datasets:
        dataset = download_dataset(dataset_name, display_name, subset)
        if dataset is not None:
            return dataset
    
    return None


def prepare_primewords():
    """准备 Primewords 数据集"""
    prime_datasets = [
        ("speechcolab/primewords", None, "Primewords"),
    ]
    
    for dataset_name, subset, display_name in prime_datasets:
        dataset = download_dataset(dataset_name, display_name, subset)
        if dataset is not None:
            return dataset
    
    return None


def prepare_kespeech():
    """准备 KeSpeech 数据集"""
    ke_datasets = [
        ("likyoo/KeSpeech", None, "KeSpeech"),
    ]
    
    for dataset_name, subset, display_name in ke_datasets:
        dataset = download_dataset(dataset_name, display_name, subset)
        if dataset is not None:
            return dataset
    
    return None


def prepare_aishell2():
    """准备 AISHELL-2 数据集"""
    aishell2_datasets = [
        ("kehanlu/mandarin-aishell2", None, "AISHELL-2 (kehanlu)"),
    ]
    
    for dataset_name, subset, display_name in aishell2_datasets:
        dataset = download_dataset(dataset_name, display_name, subset)
        if dataset is not None:
            return dataset
    
    return None


def main():
    print("="*60)
    print("  中文语音数据集下载器")
    print("="*60)
    print(f"\n使用镜像: {os.environ.get('HF_ENDPOINT')}")
    print(f"缓存目录: {os.environ.get('HF_HOME')}")
    
    # 创建数据保存目录
    data_dir = Path('/root/autodl-tmp/asr-aishell/data')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 尝试下载多个数据集，找到可用的
    datasets_to_try = [
        ("Common Voice", prepare_common_voice),
        ("AISHELL-2", prepare_aishell2),
        ("KeSpeech", prepare_kespeech),
        ("MagicData", prepare_magic_data),
        ("Primewords", prepare_primewords),
    ]
    
    downloaded_dataset = None
    dataset_name = None
    
    for name, prepare_func in datasets_to_try:
        print(f"\n尝试下载 {name}...")
        dataset = prepare_func()
        if dataset is not None:
            downloaded_dataset = dataset
            dataset_name = name
            print(f"\n✓ 成功获取 {name} 数据集!")
            break
    
    if downloaded_dataset is None:
        print("\n⚠️ 所有公开数据集暂时不可用")
        print("\n建议方案:")
        print("1. 手动从 OpenSLR 下载 AISHELL-1 数据集")
        print("2. 访问: https://www.openslr.org/18/")
        print("3. 下载 data_aishell.tgz")
        return 1
    
    # 保存数据集信息
    print(f"\n{'='*60}")
    print(f"数据集准备完成: {dataset_name}")
    print(f"{'='*60}")
    
    # 确保有 train/validation/test 分割
    print("\n检查数据集分割...")
    splits = list(downloaded_dataset.keys())
    print(f"现有分割: {splits}")
    
    # 如果没有 validation 或 test，创建它们
    if 'train' in downloaded_dataset:
        if 'validation' not in downloaded_dataset and 'dev' not in downloaded_dataset:
            print("创建验证集...")
            train_test_split = downloaded_dataset['train'].train_test_split(test_size=0.1, seed=42)
            downloaded_dataset['validation'] = train_test_split['test']
            downloaded_dataset['train'] = train_test_split['train']
        
        if 'test' not in downloaded_dataset:
            if 'validation' in downloaded_dataset:
                val_test_split = downloaded_dataset['validation'].train_test_split(test_size=0.5, seed=42)
                downloaded_dataset['test'] = val_test_split['test']
                downloaded_dataset['validation'] = val_test_split['train']
            else:
                print("创建测试集...")
                train_test_split = downloaded_dataset['train'].train_test_split(test_size=0.1, seed=123)
                downloaded_dataset['test'] = train_test_split['test']
    
    # 确保音频采样率为 16kHz
    print("\n标准化音频采样率为 16kHz...")
    for split in downloaded_dataset.keys():
        downloaded_dataset[split] = downloaded_dataset[split].cast_column(
            'audio', Audio(sampling_rate=16000)
        )
    
    print("\n最终数据集统计:")
    for split_name, split_data in downloaded_dataset.items():
        print(f"  {split_name}: {len(split_data):,} 样本")
    
    # 保存到磁盘（可选，缓存会自动保存）
    # save_dir = data_dir / dataset_name.replace(' ', '_')
    # downloaded_dataset.save_to_disk(str(save_dir))
    # print(f"\n数据集已保存到: {save_dir}")
    
    print(f"\n{'='*60}")
    print("  数据集准备完成，现在可以开始训练!")
    print(f"{'='*60}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

