"""
将训练好的MLP模型转换为ESP32-S3可用的C头文件
"""

import torch
import numpy as np
import os


def load_model():
    """加载PyTorch模型"""
    checkpoint = torch.load('models/mlp_fault_classifier.pth', map_location='cpu', weights_only=False)
    return checkpoint


def export_to_c_header(checkpoint, output_path='models/model_data.h'):
    """将模型导出为C头文件"""
    state_dict = checkpoint['model']
    mean = checkpoint['mean']
    std = checkpoint['std']

    # 提取权重 (Sequential结构: Linear->BN->ReLU->Linear->BN->ReLU->Linear)
    w1 = state_dict['net.0.weight'].numpy()  # (64, 28)
    b1 = state_dict['net.0.bias'].numpy()    # (64,)
    w2 = state_dict['net.4.weight'].numpy()  # (32, 64)
    b2 = state_dict['net.4.bias'].numpy()    # (32,)
    w3 = state_dict['net.8.weight'].numpy()   # (4, 32)
    b3 = state_dict['net.8.bias'].numpy()     # (4,)

    # 展平为C数组
    w1_flat = w1.flatten()
    b1_flat = b1.flatten()
    w2_flat = w2.flatten()
    b2_flat = b2.flatten()
    w3_flat = w3.flatten()
    b3_flat = b3.flatten()

    # 转为16位定点整数 (Q8.8格式，scale=1/256)
    scale = 256.0
    w1_q = np.clip(np.round(w1_flat * scale), -127, 127).astype(np.int8)
    b1_q = np.clip(np.round(b1_flat * scale), -127, 127).astype(np.int8)
    w2_q = np.clip(np.round(w2_flat * scale), -127, 127).astype(np.int8)
    b2_q = np.clip(np.round(b2_flat * scale), -127, 127).astype(np.int8)
    w3_q = np.clip(np.round(w3_flat * scale), -127, 127).astype(np.int8)
    b3_q = np.clip(np.round(b3_flat * scale), -127, 127).astype(np.int8)

    # 归一化参数
    mean_q = np.round(mean * scale).astype(np.int16)
    std_q = np.round(std * scale).astype(np.int16)

    # 生成C代码
    def hex_array(arr, name):
        return f'int8_t {name}[] = {{ {", ".join([str(x) for x in arr])} }};'

    header = f'''/* Auto-generated MLP Model for ESP32-S3
 * Motor Fault Classifier - INT8 Quantized
 * Input: 28 features -> 64 -> 32 -> 4 output
 * Accuracy: ~99%
 */

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <stdint.h>

// Model dimensions
#define INPUT_SIZE  {28}
#define HIDDEN1_SIZE {64}
#define HIDDEN2_SIZE {32}
#define OUTPUT_SIZE {4}

// Quantization scale (Q8.8 format)
#define QUANT_SCALE 256

// Normalization parameters (int16, scale=256)
static const int16_t mean[] = {{ {", ".join([str(x) for x in mean_q])} }};
static const int16_t std[] = {{ {", ".join([str(x) for x in std_q])} }};

// Layer 1: Linear(28->64) + ReLU
#define W1_SIZE {len(w1_q)}
#define B1_SIZE {len(b1_q)}
{hex_array(w1_q, "w1")}
{hex_array(b1_q, "b1")}

// Layer 2: Linear(64->32) + ReLU
#define W2_SIZE {len(w2_q)}
#define B2_SIZE {len(b2_q)}
{hex_array(w2_q, "w2")}
{hex_array(b2_q, "b2")}

// Layer 3: Linear(32->4)
#define W3_SIZE {len(w3_q)}
#define B3_SIZE {len(b3_q)}
{hex_array(w3_q, "w3")}
{hex_array(b3_q, "b3")}

// Model inference function
static inline void model_inference(const int8_t* input, int8_t* output) {{
    // Layer 1: 28 -> 64
    int32_t hidden1[HIDDEN1_SIZE] = {{0}};
    for (int i = 0; i < HIDDEN1_SIZE; i++) {{
        int32_t sum = 0;
        for (int j = 0; j < INPUT_SIZE; j++) {{
            sum += (int32_t)input[j] * (int32_t)w1[i * INPUT_SIZE + j];
        }}
        hidden1[i] = (sum >> 8) + b1[i];
        if (hidden1[i] < 0) hidden1[i] = 0;  // ReLU
    }}

    // Layer 2: 64 -> 32
    int32_t hidden2[HIDDEN2_SIZE] = {{0}};
    for (int i = 0; i < HIDDEN2_SIZE; i++) {{
        int32_t sum = 0;
        for (int j = 0; j < HIDDEN1_SIZE; j++) {{
            sum += (int32_t)hidden1[j] * (int32_t)w2[i * HIDDEN1_SIZE + j];
        }}
        hidden2[i] = (sum >> 8) + b2[i];
        if (hidden2[i] < 0) hidden2[i] = 0;  // ReLU
    }}

    // Layer 3: 32 -> 4 (output)
    for (int i = 0; i < OUTPUT_SIZE; i++) {{
        int32_t sum = 0;
        for (int j = 0; j < HIDDEN2_SIZE; j++) {{
            sum += (int32_t)hidden2[j] * (int32_t)w3[i * HIDDEN2_SIZE + j];
        }}
        output[i] = (int8_t)((sum >> 8) + b3[i]);
    }}
}}

// Preprocess: normalize input
static inline void normalize_input(const float* raw_input, int8_t* quantized_input) {{
    for (int i = 0; i < INPUT_SIZE; i++) {{
        float normalized = (raw_input[i] - (float)mean[i] / {scale}f) / ((float)std[i] / {scale}f);
        quantized_input[i] = (int8_t)(normalized * {scale}f);
    }}
}}

#endif // MODEL_DATA_H
'''

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(header)

    print(f"C header saved to {output_path}")
    print(f"Model size: {os.path.getsize(output_path)} bytes")

    return output_path


if __name__ == '__main__':
    print("Loading model...")
    checkpoint = load_model()
    print(f"Accuracy: {checkpoint['accuracy']:.2%}")

    print("\nExporting to C header...")
    export_to_c_header(checkpoint)
    print("Done!")