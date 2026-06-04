"""
推理脚本

使用训练好的模型进行推理

使用方法:
    python inference.py --checkpoint checkpoints/best_model.pth --input ../data/test_rdm.npz
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from models import build_model
from config import Config

def load_model(checkpoint_path, model_name='lightunet', device='cuda'):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: checkpoint路径
        model_name: 模型名称（如果为None，则从checkpoint自动检测）
        device: 设备
    
    Returns:
        model: 加载好的模型
    """
    # 加载checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 自动检测模型类型（从checkpoint的state_dict中判断）
    state_dict = checkpoint['model_state_dict']
    detected_model = None
    
    # 检测是否包含DDMA层
    has_ddma = any('ddma_attention' in key for key in state_dict.keys())
    
    if has_ddma:
        detected_model = 'lightunethollow_ddma'
    else:
        # 检测是否包含中空卷积层
        has_hollow = any('down1.conv.conv1.conv.weight' in key for key in state_dict.keys())
        if has_hollow:
            detected_model = 'lightunethollow'
        else:
            detected_model = 'lightunet'
    
    # 如果检测到的模型与指定的不一致，给出警告并使用检测到的模型
    if detected_model != model_name:
        print(f"⚠️  警告: 指定模型为 '{model_name}'，但checkpoint是 '{detected_model}' 训练的")
        print(f"   自动使用 '{detected_model}' 模型加载")
        model_name = detected_model
    
        # 根据模型名称过滤参数（避免传入不支持的参数）
    model_params = {
        'in_channels': Config.MODEL_PARAMS.get('in_channels', 1),
        'base_channels': Config.MODEL_PARAMS.get('base_channels', 16),
        'num_classes': Config.MODEL_PARAMS.get('num_classes', 1),
        'dropout': Config.MODEL_PARAMS.get('dropout', 0.1),
    }
    
    # 如果是DDMA模型，添加DDMA参数
    if 'ddma' in model_name.lower():
        model_params['ddma_channels'] = Config.MODEL_PARAMS.get('ddma_channels', 6)
        model_params['ddma_reduction'] = Config.MODEL_PARAMS.get('ddma_reduction', 2)
    
    # 构建模型
    model = build_model(model_name, **model_params)
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ 已加载模型: {checkpoint_path}")
    print(f"  模型类型: {model_name}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Val Loss: {checkpoint['val_loss']:.4f}")
    
    return model

def preprocess_rdm(rdm, stats=None):
    """
    预处理RDM数据
    
    Args:
        rdm: numpy array, shape (384, 192)
        stats: 数据集统计信息（用于归一化）
    
    Returns:
        rdm_tensor: torch.Tensor, shape (1, 1, 384, 192)
    """
    rdm = rdm.astype(np.float32)
    
    # 归一化 - 必须与训练时一致！
    # 训练时用 rdm / 65535.0（雷达数据是 uint16，范围 0-65535）
    rdm = rdm / 65535.0
    
    # 添加batch和channel维度
    rdm_tensor = torch.from_numpy(rdm[np.newaxis, np.newaxis, ...])
    
    return rdm_tensor

@torch.no_grad()
def predict(model, rdm, device='cuda'):
    """
    预测
    
    Args:
        model: 模型
        rdm: 输入RDM, torch.Tensor (1, 1, 384, 192)
        device: 设备
    
    Returns:
        heatmap: 检测热图, numpy array (384, 192)
    """
    rdm = rdm.to(device)
    output = model(rdm)
    # 模型输出 logits，需要手动加 sigmoid 转换为概率
    output = torch.sigmoid(output)
    heatmap = output.cpu().numpy()[0, 0]  # (384, 192)
    return heatmap

def visualize_result(rdm, heatmap_gt, heatmap_pred, save_path=None):
    """
    可视化结果
    
    Args:
        rdm: 输入RDM (384, 192)
        heatmap_gt: 真实热图 (384, 192) or None
        heatmap_pred: 预测热图 (384, 192)
        save_path: 保存路径
    """
    if heatmap_gt is not None:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # RDM
        axes[0].imshow(rdm, aspect='auto', cmap='jet', origin='lower')
        axes[0].set_title('输入RDM')
        axes[0].set_xlabel('Range bins')
        axes[0].set_ylabel('Doppler bins')
        
        # 真实热图
        axes[1].imshow(heatmap_gt, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
        axes[1].set_title('真实检测热图')
        axes[1].set_xlabel('Range bins')
        axes[1].set_ylabel('Doppler bins')
        
        # 预测热图
        axes[2].imshow(heatmap_pred, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
        axes[2].set_title('预测检测热图')
        axes[2].set_xlabel('Range bins')
        axes[2].set_ylabel('Doppler bins')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # RDM
        axes[0].imshow(rdm, aspect='auto', cmap='jet', origin='lower')
        axes[0].set_title('输入RDM')
        axes[0].set_xlabel('Range bins')
        axes[0].set_ylabel('Doppler bins')
        
        # 预测热图
        axes[1].imshow(heatmap_pred, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
        axes[1].set_title('预测检测热图')
        axes[1].set_xlabel('Range bins')
        axes[1].set_ylabel('Doppler bins')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ 已保存可视化: {save_path}")
    else:
        plt.show()
    
    plt.close()

def extract_detections(heatmap, threshold=0.5):
    """
    从热图中提取检测点
    
    Args:
        heatmap: 检测热图 (384, 192)
        threshold: 阈值
    
    Returns:
        detections: list of (doppler_idx, range_idx, confidence)
    """
    detections = []
    
    # 二值化
    binary = heatmap > threshold
    
    # 找峰值（简单版：取局部最大值）
    from scipy.ndimage import maximum_filter
    
    local_max = maximum_filter(heatmap, size=3)
    peaks = (heatmap == local_max) & binary
    
    doppler_idxs, range_idxs = np.where(peaks)
    
    for d, r in zip(doppler_idxs, range_idxs):
        confidence = heatmap[d, r]
        detections.append((int(d), int(r), float(confidence)))
    
    return detections

def main(args):
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    model = load_model(args.checkpoint, args.model, device)
    
    # 加载输入数据
    input_path = Path(args.input)
    
    if input_path.suffix == '.npz':
        # 从训练数据加载
        data = np.load(input_path)
        rdm = data['rdm']
        heatmap_gt = data['heatmap'] if 'heatmap' in data else None
        
        print(f"\n✓ 已加载: {input_path}")
        print(f"  RDM形状: {rdm.shape}")
        if heatmap_gt is not None:
            print(f"  真实检测点数: {data['num_detections']}")
    
    else:
        raise ValueError(f"不支持的文件格式: {input_path.suffix}")
    
    # 预处理
    rdm_tensor = preprocess_rdm(rdm)
    
    # 推理
    print("\n进行推理...")
    heatmap_pred = predict(model, rdm_tensor, device)
    
    # 提取检测点
    detections = extract_detections(heatmap_pred, threshold=args.threshold)
    print(f"\n预测检测点数: {len(detections)}")
    
    if len(detections) > 0:
        print(f"前5个检测点:")
        for i, (d, r, conf) in enumerate(detections[:5]):
            print(f"  {i+1}. Doppler={d}, Range={r}, Confidence={conf:.3f}")
    
    # 可视化
    if args.visualize:
        output_path = args.output if args.output else 'inference_result.png'
        visualize_result(rdm, heatmap_gt, heatmap_pred, output_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='雷达检测推理')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径')
    parser.add_argument('--input', type=str, required=True,
                        help='输入RDM文件(.npz)')
    parser.add_argument('--model', type=str, default='lightunet',
                        help='模型名称')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='检测阈值')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'], help='设备')
    parser.add_argument('--visualize', action='store_true',
                        help='是否可视化')
    parser.add_argument('--output', type=str, default=None,
                        help='可视化输出路径')
    
    args = parser.parse_args()
    main(args)

