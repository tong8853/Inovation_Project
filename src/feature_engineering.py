"""
帕德博恩轴承数据集特征提取
用于ESP32-S3边缘AI电机故障诊断
"""

import os
import numpy as np
import scipy.io
from scipy import stats
from scipy.fft import fft, fftfreq
from typing import Dict, List, Tuple
from tqdm import tqdm


def load_mat_file(filepath: str) -> Dict[str, np.ndarray]:
    """加载.mat文件，返回信号通道数据"""
    import os

    # 用文件名作为key
    filename = os.path.splitext(os.path.basename(filepath))[0]
    data = scipy.io.loadmat(filepath)

    # 检查数据key
    if filename not in data:
        raise ValueError(f"File {filepath} missing data field: {filename}")

    file_data = data[filename]
    if 'Y' not in file_data.dtype.names:
        raise ValueError(f"File {filepath} missing Y field in {filename}")

    y_data = file_data['Y'][0, 0]
    n_channels = y_data.shape[1]

    result = {}
    for i in range(n_channels):
        ch = y_data[0, i]
        name = ch['Name'][0]  # 字符串
        data_arr = ch['Data']
        # Data shape是(1, N)，需要flatten
        signal = data_arr.flatten()
        result[name] = signal

    return result


def time_domain_features(signal: np.ndarray) -> np.ndarray:
    """提取时域特征 (6维)
    均值、标准差、RMS、峰值、峭度、偏度
    """
    signal = signal[~np.isnan(signal)]
    if len(signal) == 0:
        return np.zeros(6)

    mean = np.mean(signal)
    std = np.std(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak = np.max(np.abs(signal))
    kurtosis = stats.kurtosis(signal)
    skewness = stats.skew(signal)

    return np.array([mean, std, rms, peak, kurtosis, skewness])


def freq_domain_features(signal: np.ndarray, fs: float = 4000) -> np.ndarray:
    """提取频域特征 (7维)
    主频率、频谱重心、频谱带宽、各频带能量比
    """
    signal = signal[~np.isnan(signal)]
    if len(signal) < 4:
        return np.zeros(7)

    n = len(signal)
    # 去除直流分量
    signal = signal - np.mean(signal)

    # FFT
    yf = np.abs(fft(signal)[:n//2])
    xf = fftfreq(n, 1/fs)[:n//2]

    if np.sum(yf) == 0:
        return np.zeros(7)

    # 主频率
    peak_freq = xf[np.argmax(yf)]

    # 频谱重心
    centroid = np.sum(xf * yf) / (np.sum(yf) + 1e-10)

    # 频谱带宽
    bandwidth = np.sqrt(np.sum(((xf - centroid) ** 2) * yf) / (np.sum(yf) + 1e-10))

    # 频带能量 (低/中/高)
    freqs_bands = [
        (0, fs/8),      # 低频
        (fs/8, fs/4),   # 中频
        (fs/4, fs/2)    # 高频
    ]
    band_energies = []
    for f_low, f_high in freqs_bands:
        mask = (xf >= f_low) & (xf < f_high)
        band_energies.append(np.sum(yf[mask] ** 2))

    total_energy = np.sum(yf ** 2) + 1e-10
    band_energy_ratio = np.array(band_energies) / total_energy

    # 前两个主频率的幅值比
    sorted_idx = np.argsort(yf)[::-1]
    if len(sorted_idx) >= 2:
        second_peak_ratio = yf[sorted_idx[1]] / (yf[sorted_idx[0]] + 1e-10)
    else:
        second_peak_ratio = 0

    return np.array([
        peak_freq / fs,           # 归一化主频率
        centroid / fs,          # 归一化重心
        bandwidth / fs,         # 归一化带宽
        band_energy_ratio[0],  # 低频能量比
        band_energy_ratio[1], # 中频能量比
        band_energy_ratio[2], # 高频能量比
        second_peak_ratio     # 第二主峰比
    ])


def extract_features(channels: Dict[str, np.ndarray]) -> np.ndarray:
    """从所有通道提取30维特征

    特征构成:
    - 时域(6*2=12): vibration时域6 + torque时域6
    - 频域(7*2=14): vibration频域7 + torque频域7
    - 机械量(4): speed均值+标准差 + temp + force均值
    """
    features = []

    # 1. 振动信号时域特征 (6维)
    if 'vibration_1' in channels:
        vib_signal = channels['vibration_1']
        features.extend(time_domain_features(vib_signal))
    else:
        features.extend(np.zeros(6))

    # 2. 振动信号频域特征 (7维)
    if 'vibration_1' in channels:
        vib_signal = channels['vibration_1']
        features.extend(freq_domain_features(vib_signal, fs=25600))
    else:
        features.extend(np.zeros(7))

    # 3. 相电流特征 (6维) - 使用两相电流的RMS和峭度
    current_features = []
    for ch_name in ['phase_current_1', 'phase_current_2']:
        if ch_name in channels:
            sig = channels[ch_name]
            current_features.extend([
                np.sqrt(np.mean(sig ** 2)),  # RMS
                stats.kurtosis(sig),          # 峭度
                stats.skew(sig)               # 偏度
            ])
        else:
            current_features.extend([0, 0, 0])
    features.extend(current_features)  # 6维

    # 4. 机械量特征 (4维)
    # 转速
    if 'speed' in channels:
        speed = channels['speed']
        features.extend([np.mean(speed), np.std(speed)])
    else:
        features.extend([0, 0])

    # 温度
    if 'temp_2_bearing_module' in channels:
        temp = channels['temp_2_bearing_module']
        features.append(np.mean(temp))
    else:
        features.append(0)

    # 扭矩均值
    if 'torque' in channels:
        torque = channels['torque']
        features.append(np.mean(torque))
    else:
        features.append(0)

    # 5. 衍生特征 (5维)
    # 振动 RMS / 扭矩RMS 比值
    vib_rms = np.sqrt(np.mean(channels.get('vibration_1', np.array([0])) ** 2))
    tor_rms = np.sqrt(np.mean(channels.get('torque', np.array([0])) ** 2))
    features.append(vib_rms / (tor_rms + 1e-10))

    # 振动峭度 / 电流峭度
    vib_kurt = stats.kurtosis(channels.get('vibration_1', np.array([0])))
    cur_kurt = stats.kurtosis(channels.get('phase_current_1', np.array([0])))
    features.append(vib_kurt / (abs(cur_kurt) + 1e-10))

    # 转速波动系数
    speed_std = np.std(channels.get('speed', np.array([0])))
    speed_mean = np.mean(channels.get('speed', np.array([1]))) + 1e-10
    features.append(speed_std / speed_mean)

    # 频率重心与主频率的偏离
    vib_signal = channels.get('vibration_1', np.array([0]))
    n = len(vib_signal)
    if n > 4:
        yf = np.abs(fft(vib_signal - np.mean(vib_signal))[:n//2])
        xf = fftfreq(n, 1/25600)[:n//2]
        if np.sum(yf) > 0:
            centroid = np.sum(xf * yf) / np.sum(yf)
            peak_freq = xf[np.argmax(yf)]
            features.append(abs(peak_freq - centroid) / (centroid + 1e-10))
        else:
            features.append(0)
    else:
        features.append(0)

    # 振动峰值与均值比
    if 'vibration_1' in channels:
        vib = channels['vibration_1']
        features.append(np.max(np.abs(vib)) / (np.mean(np.abs(vib)) + 1e-10))
    else:
        features.append(0)

    return np.array(features, dtype=np.float32)


def get_label_from_folder(folder_name: str) -> int:
    """从文件夹名获取标签

    K001-K006: 正常 (0)
    KA*: 内圈故障 (1)
    KB*: 外圈故障 (2)
    KI*: 滚动体故障 (3)
    假设还有更多分类则继续扩展
    """
    if folder_name.startswith('K') and folder_name[1:].isdigit():
        return 0  # 正常

    prefix = folder_name[:2]
    if prefix == 'KA':
        return 1  # 内圈故障
    elif prefix == 'KB':
        return 2  # 外圈故障
    elif prefix == 'KI':
        return 3  # 滚动体故障

    return 0  # 默认正常


def process_dataset(data_dir: str, sample_limit: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """处理整个数据集

    Returns:
        X: 特征矩阵 (N, 30)
        y: 标签 (N,)
    """
    all_features = []
    all_labels = []

    folders = sorted([f for f in os.listdir(data_dir)
                   if os.path.isdir(os.path.join(data_dir, f))])

    print(f"Found {len(folders)} folders")

    total_files = 0
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        mat_files = sorted([f for f in os.listdir(folder_path)
                        if f.endswith('.mat')])

        label = get_label_from_folder(folder)

        print(f"Processing {folder}: {len(mat_files)} files, label={label}")

        for mat_file in mat_files:
            if sample_limit and total_files >= sample_limit:
                break

            filepath = os.path.join(folder_path, mat_file)
            try:
                channels = load_mat_file(filepath)
                features = extract_features(channels)

                # 检查特征有效性
                if not np.any(np.isnan(features)) and not np.any(np.isinf(features)):
                    all_features.append(features)
                    all_labels.append(label)
                    total_files += 1
            except Exception as e:
                print(f"Error {mat_file}: {e}")

        if sample_limit and total_files >= sample_limit:
            break

    X = np.array(all_features)
    y = np.array(all_labels)

    print(f"\nDataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Labels distribution: {np.bincount(y)}")

    return X, y


def normalize_features(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """标准化特征 (Z-score)"""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std == 0] = 1  # 避免除零

    X_norm = (X - mean) / std

    return X_norm, mean, std


if __name__ == '__main__':
    # 测试数据加载
    X, y = process_dataset('paderborn_data')

    # 标准化
    X_norm, mean, std = normalize_features(X)

    print(f"\nNormalized features shape: {X_norm.shape}")
    print(f"Mean range: [{mean.min():.2f}, {mean.max():.2f}]")
    print(f"Std range: [{std.min():.2f}, {std.max():.2f}]")