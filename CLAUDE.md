# CLAUDE.md - 工业电机故障诊断边缘AI项目

## 项目背景

基于ESP32-S3的电机预测性维护系统，使用帕德博恩（Paderborn）轴承数据集，通过"特征工程 + MLP"方案实现故障分类。

## 数据集

- **路径**: `./paderborn_data/`
- **格式**: 30个文件夹，每个文件夹约80个.mat文件
- **标签**:
  - K001-K006: 正常状态 (Normal)
  - KA**: 内圈故障 (Inner Race)
  - KB**: 外圈故障 (Outer Race)
  - KI**: 滚动体故障 (Ball)

## 当前进度

### 已完成
- [x] Conda环境创建 (`motor_pdm`)
- [x] 数据集下载和解压
- [x] 数据结构分析（.mat文件格式：Y字段包含7个通道）
- [x] 特征提取脚本框架

### 待完成
- [ ] 特征提取脚本 (feature_engineering.py) - 修复加载函数
- [ ] 模型训练与量化 (train_and_quantize.py)
- [ ] C头文件生成 (model_data.h)

## 技术栈

- Python 3.10 + PyTorch + TensorFlow
- 特征: 30维 (时域6 + 频域7 + 电流6 + 机械量4 + 衍生5)
- 模型: MLP (30->64->32->6)
- 量化: INT8 TFLite

## 关键文件

| 文件 | 说明 |
|------|------|
| `feature_engineering.py` | 特征提取脚本 |
| `feature_extraction.py` | 特征函数库 |
| `test_load.py` | 数据加载测试 |

## 环境激活

```bash
conda activate motor_pdm
```

## 下一步

1. 运行 `test_load.py` 验证数据加载
2. 运行 `feature_engineering.py` 生成特征
3. 编写 `train_and_quantize.py` 训练和量化模型