# Whisper AISHELL 中文语音识别训练项目

基于 OpenAI Whisper 模型在 AISHELL 中文数据集上进行微调的语音识别项目。

## 项目概览

本项目旨在使用 AISHELL 中文语音数据集对 Whisper 模型进行微调，以提升中文语音识别的准确性。

### 最终训练结果

| 指标 | 数值 |
|------|------|
| 词错误率 (WER) | 15.59% |
| 字符错误率 (CER) | 7.12% |
| 词准确率 | 84.40% |
| 字符准确率 | 92.88% |

## 目录结构

```
.
├── data/                      # 数据集目录（不上传）
│   ├── transcript/            # 转录文本文件
│   └── wav/                   # WAV音频文件
├── models/                    # 模型保存目录
├── results/                   # 训练结果目录
├── docs/                      # 文档目录
├── .env                       # 环境配置文件
├── .gitignore                 # Git忽略文件
├── download_chinese_datasets.py # 数据集下载脚本
├── train_simplified.py        # 简化版训练脚本
├── train_real_aishell.py      # 完整训练脚本
├── verify_dataset.py          # 数据集验证脚本
├── extract_all.py             # 数据集解压脚本
└── README.md                  # 项目说明文档
```

## 环境配置

### 使用 pip 清华镜像（国内用户推荐）

```bash
# 永久配置 pip 镜像源，加速后续所有包下载
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 或临时使用：
# pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 环境变量配置

创建 `.env` 文件：

```env
HF_ENDPOINT=https://hf-mirror.com
HF_HOME=/path/to/hf_cache
MAX_TRAIN_STEPS=5000
```

## 数据集

### AISHELL 数据集

AISHELL-1 是一个大型中文语音数据集，包含：
- 141,600 条语音数据
- 400 个说话人
- 约 178 小时的语音
- 覆盖新闻、财经、体育等多个领域

### 数据集获取

1. 下载 AISHELL-1 数据集：
   - 官方网站：http://www.aishelltech.com/aishell_1
   - 解压后放置在 `data/` 目录下

2. 目录结构要求：
   ```
   data/
   ├── transcript/
   │   └── aishell_transcript_v0.8.txt
   └── wav/
       ├── S0002.tar.gz
       ├── S0003.tar.gz
       └── ...
   ```

### 数据集下载配置

运行以下脚本下载数据集：

```bash
python download_chinese_datasets.py --dataset aishell --output_dir ./data
```

## 训练过程

### 验证训练

```bash
python train_simplified.py --verify
```

### 全量训练

```bash
python train_simplified.py
```

### 训练参数

| 参数 | 值 |
|------|-----|
| 模型 | openai/whisper-small |
| 批量大小 | 4 |
| 梯度累积 | 4 |
| 学习率 | 1e-4 |
| 训练步数 | 3000 |
| 预热步数 | 300 |
| 评估间隔 | 300步 |

## 训练遇到的问题

### 1. 内存不足 (OOM)
- **问题描述**: 在处理完整数据集时，一次性加载所有数据导致内存溢出
- **解决方案**: 
  - 减小批量大小 (batch_size)
  - 使用梯度累积 (gradient_accumulation_steps)
  - 限制训练数据集大小
  - 禁用梯度检查点

### 2. 训练参数不兼容
- **问题描述**: `evaluation_strategy` 参数在新版本 Transformers 中被重命名
- **解决方案**: 将 `evaluation_strategy` 改为 `eval_strategy`

### 3. 梯度检查点错误
- **问题描述**: 启用梯度检查点时出现图回溯错误
- **解决方案**: 禁用梯度检查点 (`gradient_checkpointing=False`)

### 4. 数据集路径错误
- **问题描述**: 压缩包命名不一致，从 S0002 开始而非 S0001
- **解决方案**: 使用 glob 模式匹配所有压缩包

## 结果分析

### WER/CER 分析

**WER (词错误率)**: 15.59%
- 表明约 15.6% 的词被错误识别
- 主要错误类型：
  - 同音词混淆（如"是"和"事"）
  - 长语音中的漏词
  - 方言口音影响

**CER (字符错误率)**: 7.12%
- 表明约 7.1% 的字符被错误识别
- CER 低于 WER 是正常现象，因为一个词可能包含多个字符

### 改进建议

1. **增加训练数据**: 使用完整的 141K+ 样本进行训练
2. **调整学习率**: 尝试更小的学习率进行微调
3. **数据增强**: 添加音频增强（噪声、语速变化等）
4. **使用更大模型**: 尝试 Whisper-base 或 Whisper-large
5. **增加训练轮数**: 延长训练时间

## 相关论文

1. **Whisper: Robust Speech Recognition via Large-Scale Weak Supervision**
   - Authors: Alec Radford et al.
   - OpenAI, 2022
   - https://arxiv.org/abs/2212.04356

2. **AISHELL-1: An Open-Source Mandarin Speech Corpus and A Speech Recognition Baseline**
   - Authors: Hui Bu et al.
   - 2017
   - http://www.aishelltech.com/aishell_1

3. **Sequence-to-Sequence Speech Recognition with Time-Depth Separable Convolutions**
   - Related Whisper architecture

## 使用文档

### 模型推理

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import librosa

# 加载模型和处理器
processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("./models/final")

# 加载音频
audio, sr = librosa.load("audio.wav", sr=16000)

# 预处理
input_features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features

# 推理
predicted_ids = model.generate(input_features)
transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

print(transcription)
```

### 评估脚本

```python
from datasets import load_dataset, Audio
from evaluate import load

# 加载测试集
test_dataset = load_dataset("audiofolder", data_dir="./data/test")

# 加载评估指标
wer = load("wer")
cer = load("cer")

# 进行评估
predictions = []
references = []

for sample in test_dataset:
    # 推理获取预测
    prediction = model.predict(sample["audio"])
    predictions.append(prediction)
    references.append(sample["text"])

# 计算指标
wer_score = wer.compute(predictions=predictions, references=references)
cer_score = cer.compute(predictions=predictions, references=references)

print(f"WER: {wer_score * 100:.2f}%")
print(f"CER: {cer_score * 100:.2f}%")
```

## 项目分割说明

为避免内存问题，建议按以下方式分割训练：

1. **数据预处理** (preprocess_and_save.py)
   - 将音频转换为特征向量
   - 保存到磁盘

2. **训练** (train_simplified.py)
   - 从磁盘加载预处理数据
   - 使用较小批次进行训练

3. **评估** (train_simplified.py)
   - 在验证集和测试集上评估

## 许可证

本项目基于 MIT 许可证。

## 致谢

- OpenAI 提供的 Whisper 模型
- AISHELL 提供的中文语音数据集
- Hugging Face 提供的 Transformers 库

## 联系方式

如有问题或建议，请提交 Issue 或 Pull Request。

---

*项目版本: v1.0*
*最后更新: 2026年6月*
