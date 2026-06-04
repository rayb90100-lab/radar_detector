"""
对比神经网络预测 vs C++算法标签

用法：
    python compare_results.py
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm

def calculate_metrics(pred_heatmap, gt_heatmap, pred_threshold=0.5, gt_threshold=0.1):
    """计算热图级别的指标
    
    注意：统一使用0.1阈值，确保公平对比
    """
    pred_binary = (pred_heatmap > pred_threshold).astype(float)
    gt_binary = (gt_heatmap > gt_threshold).astype(float)
    
    # Intersection and Union
    intersection = np.logical_and(pred_binary, gt_binary).sum()
    union = np.logical_or(pred_binary, gt_binary).sum()
    
    # IoU
    iou = intersection / (union + 1e-8)
    
    # Precision & Recall
    tp = intersection
    fp = (pred_binary > gt_binary).sum()
    fn = (gt_binary > pred_binary).sum()
    
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    # Pixel Accuracy
    correct = (pred_binary == gt_binary).sum()
    total = pred_binary.size
    pixel_acc = correct / total
    
    return {
        'iou': iou,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'pixel_acc': pixel_acc
    }

def compare_scene(inputs_dir, outputs_dir, pred_threshold=0.1, gt_threshold=0.1):
    """对比单个场景（使用统一阈值）"""
    inputs_path = Path(inputs_dir)
    outputs_path = Path(outputs_dir)
    
    # 查找所有npz文件
    npz_files = sorted(inputs_path.glob('frame_*.npz'))
    
    if not npz_files:
        print(f"  ⚠️  未找到标签文件")
        return None
    
    metrics_list = []
    
    for npz_file in tqdm(npz_files, desc=f"  对比", ncols=80, unit='帧'):
        # 加载标签
        data = np.load(npz_file)
        gt_heatmap = data['heatmap']
        
        # 如果标签全是0，跳过
        if gt_heatmap.max() == 0:
            continue
        
        # 加载预测
        npy_file = outputs_path / f"{npz_file.stem}.npy"
        if not npy_file.exists():
            continue
        
        pred_heatmap = np.load(npy_file)
        
        # 计算指标
        metrics = calculate_metrics(pred_heatmap, gt_heatmap, pred_threshold, gt_threshold)
        metrics_list.append(metrics)
    
    if not metrics_list:
        return None
    
    # 平均指标
    avg_metrics = {
        'iou': np.mean([m['iou'] for m in metrics_list]),
        'precision': np.mean([m['precision'] for m in metrics_list]),
        'recall': np.mean([m['recall'] for m in metrics_list]),
        'f1': np.mean([m['f1'] for m in metrics_list]),
        'pixel_acc': np.mean([m['pixel_acc'] for m in metrics_list]),
        'num_frames': len(metrics_list)
    }
    
    return avg_metrics

def main():
    inputs_base = Path('../data/reasoning/inputs')
    outputs_base = Path('../data/reasoning/outputs')
    
    print("=" * 60)
    print("神经网络 vs C++算法对比")
    print("=" * 60)
    
    # 查找所有场景
    scenes = [d for d in inputs_base.iterdir() if d.is_dir()]
    
    if not scenes:
        print("❌ 未找到场景")
        return
    
    print(f"找到 {len(scenes)} 个场景\n")
    
    all_metrics = []
    
    for scene_dir in scenes:
        print(f"[场景] {scene_dir.name}")
        
        inputs_scene = inputs_base / scene_dir.name
        outputs_scene = outputs_base / scene_dir.name
        
        if not outputs_scene.exists():
            print(f"  ⚠️  未找到推理结果，跳过\n")
            continue
        
        metrics = compare_scene(inputs_scene, outputs_scene, pred_threshold=0.1, gt_threshold=0.1)
        
        if metrics:
            all_metrics.append(metrics)
            print(f"  有效帧数: {metrics['num_frames']}")
            print(f"  IoU:       {metrics['iou']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1-Score:  {metrics['f1']:.4f}")
        else:
            print(f"  ⚠️  无有效数据")
        print()
    
    # 总体统计
    if all_metrics:
        print("=" * 60)
        print("总体性能")
        print("=" * 60)
        total_frames = sum(m['num_frames'] for m in all_metrics)
        avg_iou = np.mean([m['iou'] for m in all_metrics])
        avg_precision = np.mean([m['precision'] for m in all_metrics])
        avg_recall = np.mean([m['recall'] for m in all_metrics])
        avg_f1 = np.mean([m['f1'] for m in all_metrics])
        
        print(f"总有效帧数: {total_frames}")
        print(f"平均 IoU:       {avg_iou:.4f}")
        print(f"平均 Precision: {avg_precision:.4f}")
        print(f"平均 Recall:    {avg_recall:.4f}")
        print(f"平均 F1-Score:  {avg_f1:.4f}")
        print("=" * 60)

if __name__ == '__main__':
    main()

