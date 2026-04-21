"""
帕德博恩轴承数据集 MLP训练与INT8量化
用于ESP32-S3边缘AI部署
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import src.feature_engineering as fe


class FaultClassifier(nn.Module):
    """MLP分类器: 28->64->32->4"""
    def __init__(self, input_dim=28, hidden1=64, hidden2=32, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.BatchNorm1d(hidden1),
            nn.Dropout(0.2),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden2),
            nn.Dropout(0.2),

            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_model(X, y, epochs=100, batch_size=64, lr=0.001):
    """训练模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 数据划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 标准化
    X_train_norm, mean, std = fe.normalize_features(X_train)
    X_test_norm = (X_test - mean) / std

    # 转换为Tensor
    X_train_t = torch.FloatTensor(X_train_norm)
    y_train_t = torch.LongTensor(y_train)
    X_test_t = torch.FloatTensor(X_test_norm)
    y_test_t = torch.LongTensor(y_test)

    # DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # 模型
    model = FaultClassifier(input_dim=X.shape[1]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    # 训练
    print(f"\nTraining: {epochs} epochs, batch={batch_size}")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        scheduler.step(avg_loss)

        if (epoch + 1) % 20 == 0:
            # 验证
            model.eval()
            with torch.no_grad():
                outputs = model(X_test_t.to(device))
                _, predicted = torch.max(outputs, 1)
                acc = (predicted == y_test_t.to(device)).float().mean().item()
            print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Test Acc: {acc:.4f}")

    # 最终评估
    model.eval()
    with torch.no_grad():
        outputs = model(X_test_t.to(device))
        _, predicted = torch.max(outputs, 1)
        test_acc = (predicted == y_test_t.to(device)).float().mean().item()

        print(f"\nTest Accuracy: {test_acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, predicted.cpu().numpy(),
                           target_names=['Normal', 'Inner', 'Outer', 'Ball']))

    # 保存模型和归一化参数
    os.makedirs('models', exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'mean': mean,
        'std': std,
        'accuracy': test_acc
    }, 'models/mlp_fault_classifier.pth')

    print("Model saved to models/mlp_fault_classifier.pth")
    return model, mean, std


def quantize_model():
    """将模型转换为TensorFlow Lite INT8格式"""
    try:
        import tensorflow as tf
        from tensorflow import lite as tflite
    except ImportError:
        print("TensorFlow not installed, skipping TFLite conversion")
        return

    print("\nConverting to TensorFlow Lite...")

    # 加载PyTorch模型参数 - 添加weights_only=False
    checkpoint = torch.load('models/mlp_fault_classifier.pth', map_location='cpu', weights_only=False)
    state_dict = checkpoint['model']

    # 转换为Keras格式
    print("Converting PyTorch -> Keras...")

    # 定义Keras模型
    keras_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(4)
    ])

    # 复制权重
    keras_model.layers[0].kernel.assign(torch.transpose(state_dict['net.0.weight'], 0, 1).numpy())
    keras_model.layers[0].bias.assign(state_dict['net.0.bias'].numpy())
    keras_model.layers[3].kernel.assign(torch.transpose(state_dict['net.3.weight'], 0, 1).numpy())
    keras_model.layers[3].bias.assign(state_dict['net.3.bias'].numpy())
    keras_model.layers[7].kernel.assign(torch.transpose(state_dict['net.6.weight'], 0, 1).numpy())
    keras_model.layers[7].bias.assign(state_dict['net.6.bias'].numpy())

    # 转换为TFLite
    converter = tflite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    os.makedirs('models', exist_ok=True)
    with open('models/mlp_int8.tflite', 'wb') as f:
        f.write(tflite_model)

    print(f"TFLite model saved: {len(tflite_model)} bytes")

    return tflite_model


def convert_to_c_header():
    """将TFLite模型转换为C头文件"""
    import struct

    tflite_path = 'models/mlp_int8.tflite'
    if not os.path.exists(tflite_path):
        print("TFLite model not found")
        return

    with open(tflite_path, 'rb') as f:
        model_data = f.read()

    # 生成C头文件
    hex_data = ','.join([f'0x{b:02x}' for b in model_data])

    header = f'''/* Auto-generated model header */
/* MLP Fault Classifier - INT8 Quantized */

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <stdint.h>

// Model configuration
#define MODEL_INPUT_SIZE {28}
#define MODEL_HIDDEN1_SIZE {64}
#define MODEL_HIDDEN2_SIZE {32}
#define MODEL_OUTPUT_SIZE {4}
#define MODEL_VERSION "1.0"

// Quantization parameters
#define MODEL_INPUT_SCALE 0.007812f
#define MODEL_INPUT_ZERO_POINT 0
#define MODEL_OUTPUT_SCALE 0.003906f
#define MODEL_OUTPUT_ZERO_POINT 0

// Model data (TFLite FlatBuffer)
static const uint8_t model_data[] = {{
{hex_data}
}};

#define MODEL_DATA_SIZE {len(model_data)}

#endif // MODEL_DATA_H
'''

    with open('models/model_data.h', 'w', encoding='utf-8') as f:
        f.write(header)

    print(f"C header saved: models/model_data.h ({len(model_data)} bytes)")


if __name__ == '__main__':
    print("="*50)
    print("Motor Fault Classifier Training")
    print("="*50)

    # 加载特征
    print("\nLoading features...")
    X, y = fe.process_dataset('paderborn_data')
    X_norm, _, _ = fe.normalize_features(X)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {len(np.unique(y))}")

    # 训练
    print("\n" + "="*50)
    print("Training MLP...")
    print("="*50)
    train_model(X_norm, y, epochs=100)

    # 量化转换
    print("\n" + "="*50)
    print("Quantization & Export")
    print("="*50)

    try:
        quantize_model()
        convert_to_c_header()
    except ImportError:
        print("TensorFlow not installed. Install with: pip install tensorflow")

    print("\nDone!")