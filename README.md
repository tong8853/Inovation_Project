# ESP32-S3 电机故障诊断系统

基于帕德博恩轴承数据集的边缘AI故障分类模型。

## 项目结构

```
.
├── feature_engineering.py    # 特征提取 (28维)
├── train_and_quantize.py     # 模型训练
├── export_model.py          # 导出C头文件
├── models/
│   ├── mlp_fault_classifier.pth  # PyTorch模型
│   └── model_data.h              # ESP32头文件
├── docs/
│   └── ESP32部署指南.md          # 部署文档
└── paderborn_data/               # 数据集(本地)
```

## 快速开始

### 1. 环境

```bash
conda create -n motor_pdm python=3.10
conda activate motor_pdm
pip install torch numpy scipy tensorflow
```

### 2. 训练

```bash
python train_and_quantize.py
```

### 3. 导出

```bash
python export_model.py
```

## 模型性能

| 指标 | 值 |
|------|-----|
| 准确率 | 99% |
| 输入维度 | 28 |
| 模型大小 | ~20KB |
| 推理时间 | 1-2ms |

## 故障类别

- 0: Normal (正常)
- 1: Inner (内圈故障)
- 2: Outer (外圈故障)
- 3: Ball (滚动体故障)

## 部署

详见 [docs/ESP32部署指南.md](docs/ESP32部署指南.md)