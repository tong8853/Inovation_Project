# ESP32-S3 模型部署指南

## 模型信息

| 项目 | 值 |
|------|-----|
| 输入维度 | 28 |
| 网络结构 | 28 → 64 → 32 → 4 |
| 参数量 | ~4000 |
| 模型大小 | ~20KB (INT8) |
| 准确率 | 99% |
| 量化格式 | INT8 (Q8.8) |

## 硬件要求

- ESP32-S3 (512KB SRAM 已足够)
- 8MB Flash

## 使用方法

### 1. 复制模型文件

将 `models/model_data.h` 复制到你的ESP32项目目录。

### 2. 包含头文件

```c
#include "model_data.h"
```

### 3. 特征采集

在ESP32上采集传感器数据，提取28维特征：

```c
float features[INPUT_SIZE];

//  vibration: 均值、标准差、RMS、峰值、峭度、偏度 (6维)
//  相电流:   RMS、峭度、偏度 (6维)
//  转速:    均值、标准差 (2维)
//  温度:    均值 (1维)
//  扭矩:    均值 (1维)
//  衍生特征: 12维
// 总计:    28维
```

### 4. 推理

```c
int8_t input[INPUT_SIZE];
int8_t output[OUTPUT_SIZE];

// 预处理：归一化
normalize_input(features, input);

// 推理
model_inference(input, output);

// 输出：output[0-3] 对应4个类别
// 0: Normal (正常)
// 1: Inner (内圈故障)
// 2: Outer (外圈故障)
// 3: Ball (滚动体故障)
```

## 完整示例

```c
#include "model_data.h"
#include <stdio.h>

void classify_fault(float* sensor_data) {
    int8_t input[INPUT_SIZE];
    int8_t output[OUTPUT_SIZE];

    normalize_input(sensor_data, input);
    model_inference(input, output);

    // 找出最大值索引
    int max_idx = 0;
    int max_val = output[0];
    for (int i = 1; i < OUTPUT_SIZE; i++) {
        if (output[i] > max_val) {
            max_val = output[i];
            max_idx = i;
        }
    }

    const char* labels[] = {"Normal", "Inner", "Outer", "Ball"};
    printf("Fault type: %s\n", labels[max_idx]);
}
```

## 注意事项

1. **输入必须标准化**：使用 `normalize_input()` 函数
2. **内存**：模型使用 ~2KB 中间缓冲区
3. **推理时间**：约 1-2ms (单核)

## 文件清单

- `models/model_data.h` - 模型头文件
- `models/mlp_fault_classifier.pth` - PyTorch模型 (备查)