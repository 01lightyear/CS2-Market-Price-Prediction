# CS2 Market Price Prediction

> 基于 Spatiotemporal Transformer 模型的 CS2饰品市场价格预测项目

## 项目简介

本项目使用机器学习技术预测 CS2饰品的市场价格。模型通过分析多物品的时间序列数据和市场指数，预测cd到后一周内各个4小时周期收盘价的分位数。

市场指数以[csqaq.com](https://csqaq.com)上为准

原始数据包含 CS2饰品市场的 44 种物品，时间跨度从 2023 年 8 月到 2025 年 9 月，数据频率为 4 小时一次。

**数据说明**：由于数据来源限制，`data/` 目录下仅包含 2025 年 1 月 1 日之后的示例数据。完整的模型训练在 2023.8.7-2024.12.1（历史数据）和 2025.4.1-2025.9.24（近期数据）上进行。

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 运行推理

需要 `scaler_stats.json` 文件（已提供基于历史数据计算的版本）：

```bash
# 1. 设置目标时间戳（修改 inference_prepare.py 中的 TARGET_HISTORY_END）
#    这是历史序列中最后一个4小时周期的开始时间

# 2. 准备推理数据
python inference_prepare.py

# 3. 运行推理（修改 inference_run.py 中的 SAMPLE_DIR 为对应路径）
python inference_run.py
```

### 2. 训练模型

```bash
# 数据预处理
# historical 模式：使用目标区间数据进行特征标准化
# recent 模式：用于微调/推理，使用 scaler_stats.json 进行特征标准化
# 注意：计算滚动指标需要预留60天数据（即开始时间需晚于2025.3.1）
python preprocess_csdata.py

# 模型训练
python training/train.py
```

### 3. 模型微调

```bash
# 准备好数据集后运行微调
python training/finetune.py
```

## 项目结构

- `data/` - 原始市场数据 JSON 文件
- `preprocess_csdata.py` - 数据预处理脚本
- `inference_prepare.py` - 推理数据准备
- `inference_run.py` - 模型推理
- `training/` - 模型定义和训练脚本
- `scaler_stats.json` - 特征标准化统计信息
