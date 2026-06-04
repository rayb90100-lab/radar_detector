"""
评估P-R曲线和最佳阈值

在不同阈值下计算Precision-Recall，绘制P-R曲线，找到最佳F1点
"""

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset

from models import build_model
from dataset import RadarDetectionDataset
from config import Config

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def calculate_metrics_at_threshold(model, dataloader, device, threshold):
    """
    在特定阈值下计算指标
    
    Returns:
        dict: 包含precision, recall, f1, iou等指标
    """
    model.eval()
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0
    
    with torch.no_grad():
        # 添加进度条显示
        pbar = tqdm(dataloader, desc=f'  阈值={threshold:.2f}', leave=False)
        for rdm, heatmap_gt, info in pbar:
            rdm = rdm.to(device)
            heatmap_gt = heatmap_gt.to(device)
            
            # 预测
            heatmap_pred = model(rdm)
            heatmap_pred = torch.sigmoid(heatmap_pred)  # 转换为概率
            
            # 二值化
            pred_binary = (heatmap_pred > threshold).float()
            gt_binary = (heatmap_gt > 0.5).float()
            
            # 统计TP, FP, FN, TN (全局像素级)
            tp = ((pred_binary == 1) & (gt_binary == 1)).sum().item()
            fp = ((pred_binary == 1) & (gt_binary == 0)).sum().item()
            fn = ((pred_binary == 0) & (gt_binary == 1)).sum().item()
            tn = ((pred_binary == 0) & (gt_binary == 0)).sum().item()
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn
    
    # 计算指标
    precision = total_tp / (total_tp + total_fp + 1e-8)
    recall = total_tp / (total_tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    intersection = total_tp
    union = total_tp + total_fp + total_fn
    iou = intersection / (union + 1e-8)
    
    accuracy = (total_tp + total_tn) / (total_tp + total_fp + total_fn + total_tn + 1e-8)
    
    return {
        'threshold': threshold,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou': iou,
        'accuracy': accuracy,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
        'tn': total_tn,
    }


def evaluate_pr_curve(model, dataloader, device, thresholds):
    """
    评估P-R曲线
    
    Args:
        thresholds: 阈值列表，例如 [0.1, 0.2, ..., 0.9]
    
    Returns:
        list: 每个阈值的指标字典
    """
    results = []
    
    print(f"\n评估 {len(thresholds)} 个阈值点...")
    print("(每个阈值点需要遍历整个验证集，请耐心等待...)\n")
    
    for i, threshold in enumerate(thresholds, 1):
        print(f"[{i}/{len(thresholds)}] 计算阈值={threshold:.2f}...")
        metrics = calculate_metrics_at_threshold(model, dataloader, device, threshold)
        results.append(metrics)
        
        # 打印结果
        print(f"    ✓ P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}\n")
    
    return results


def plot_pr_curve(results, save_path=None):
    """
    绘制P-R曲线和相关图表
    """
    # 提取数据
    thresholds = [r['threshold'] for r in results]
    precisions = [r['precision'] for r in results]
    recalls = [r['recall'] for r in results]
    f1_scores = [r['f1'] for r in results]
    ious = [r['iou'] for r in results]
    
    # 找最佳F1点
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    best_precision = precisions[best_idx]
    best_recall = recalls[best_idx]
    
    # 计算AP (Average Precision) - 使用梯形法则
    # 按recall排序
    sorted_indices = np.argsort(recalls)
    sorted_recalls = [recalls[i] for i in sorted_indices]
    sorted_precisions = [precisions[i] for i in sorted_indices]
    ap = np.trapz(sorted_precisions, sorted_recalls)
    
    # 创建图表
    fig = plt.figure(figsize=(16, 10))
    
    # 1. P-R曲线
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(recalls, precisions, 'b-o', linewidth=2, markersize=6, label='P-R曲线')
    ax1.plot(best_recall, best_precision, 'r*', markersize=20, 
             label=f'最佳F1点 (阈值={best_threshold:.2f})')
    ax1.set_xlabel('Recall (召回率)', fontsize=12)
    ax1.set_ylabel('Precision (精确率)', fontsize=12)
    ax1.set_title(f'Precision-Recall 曲线\nAP={ap:.3f}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    ax1.set_xlim([0, 1.05])
    ax1.set_ylim([0, 1.05])
    
    # 2. Precision vs Threshold
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(thresholds, precisions, 'g-o', linewidth=2, markersize=6)
    ax2.axvline(best_threshold, color='r', linestyle='--', linewidth=2, 
                label=f'最佳阈值={best_threshold:.2f}')
    ax2.axhline(best_precision, color='r', linestyle=':', alpha=0.5)
    ax2.set_xlabel('阈值', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title('Precision vs 阈值', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=10)
    ax2.set_xlim([0, 1.05])
    ax2.set_ylim([0, 1.05])
    
    # 3. Recall vs Threshold
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(thresholds, recalls, 'orange', linewidth=2, marker='o', markersize=6)
    ax3.axvline(best_threshold, color='r', linestyle='--', linewidth=2,
                label=f'最佳阈值={best_threshold:.2f}')
    ax3.axhline(best_recall, color='r', linestyle=':', alpha=0.5)
    ax3.set_xlabel('阈值', fontsize=12)
    ax3.set_ylabel('Recall', fontsize=12)
    ax3.set_title('Recall vs 阈值', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=10)
    ax3.set_xlim([0, 1.05])
    ax3.set_ylim([0, 1.05])
    
    # 4. F1-Score vs Threshold
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(thresholds, f1_scores, 'purple', linewidth=2, marker='o', markersize=6)
    ax4.plot(best_threshold, best_f1, 'r*', markersize=20,
             label=f'最大F1={best_f1:.3f}')
    ax4.axvline(best_threshold, color='r', linestyle='--', linewidth=2)
    ax4.set_xlabel('阈值', fontsize=12)
    ax4.set_ylabel('F1-Score', fontsize=12)
    ax4.set_title('F1-Score vs 阈值 (找最佳平衡点)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=10)
    ax4.set_xlim([0, 1.05])
    ax4.set_ylim([0, 1.05])
    
    # 5. IoU vs Threshold
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(thresholds, ious, 'brown', linewidth=2, marker='o', markersize=6)
    ax5.axvline(best_threshold, color='r', linestyle='--', linewidth=2,
                label=f'最佳阈值={best_threshold:.2f}')
    ax5.set_xlabel('阈值', fontsize=12)
    ax5.set_ylabel('IoU', fontsize=12)
    ax5.set_title('IoU vs 阈值', fontsize=14, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    ax5.legend(fontsize=10)
    ax5.set_xlim([0, 1.05])
    ax5.set_ylim([0, 1.05])
    
    # 6. 指标对比表格
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    # 找几个关键阈值点
    key_indices = {
        '阈值=0.3': min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.3)),
        '阈值=0.5': min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.5)),
        '阈值=0.7': min(range(len(thresholds)), key=lambda i: abs(thresholds[i] - 0.7)),
        f'最佳(阈值={best_threshold:.2f})': best_idx,
    }
    
    table_data = []
    for label, idx in key_indices.items():
        r = results[idx]
        table_data.append([
            label,
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f}",
            f"{r['iou']:.3f}"
        ])
    
    table = ax6.table(cellText=table_data,
                      colLabels=['阈值', 'Precision', 'Recall', 'F1', 'IoU'],
                      cellLoc='center',
                      loc='center',
                      colWidths=[0.25, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # 高亮最佳行
    for i in range(len(table_data)):
        if '最佳' in table_data[i][0]:
            for j in range(5):
                table[(i+1, j)].set_facecolor('#ffcccc')
    
    ax6.set_title('关键阈值点对比', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ P-R曲线已保存: {save_path}")
    
    plt.show()
    
    return best_threshold, best_f1, ap


def main():
    parser = argparse.ArgumentParser(description='评估P-R曲线和最佳阈值')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='模型checkpoint路径')
    parser.add_argument('--model', type=str, default=Config.MODEL_NAME,
                        help='模型名称')
    parser.add_argument('--num-points', type=int, default=20,
                        help='P-R曲线采样点数 (默认20)')
    parser.add_argument('--output', type=str, default='outputs/pr_curve.png',
                        help='输出图片路径')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'], help='设备')
    
    args = parser.parse_args()
    
    # 创建输出目录
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("P-R曲线评估")
    print("=" * 70)
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    print(f"\n加载模型: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # 自动检测模型类型
    state_dict = checkpoint['model_state_dict']
    has_ddma = any('ddma_attention' in key for key in state_dict.keys())
    
    if has_ddma:
        model_name = 'lightunethollow_ddma'
    else:
        has_hollow = any('down1.conv.conv1.conv.weight' in key for key in state_dict.keys())
        model_name = 'lightunethollow' if has_hollow else 'lightunet'
    
    print(f"检测到模型类型: {model_name}")
    
    # 构建模型
    model_params = {
        'in_channels': Config.MODEL_PARAMS.get('in_channels', 1),
        'base_channels': Config.MODEL_PARAMS.get('base_channels', 16),
        'num_classes': Config.MODEL_PARAMS.get('num_classes', 1),
        'dropout': Config.MODEL_PARAMS.get('dropout', 0.1),
    }
    
    if 'ddma' in model_name.lower():
        model_params['ddma_channels'] = Config.MODEL_PARAMS.get('ddma_channels', 6)
        model_params['ddma_reduction'] = Config.MODEL_PARAMS.get('ddma_reduction', 2)
    
    model = build_model(model_name, **model_params)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✓ 模型加载成功 (Epoch {checkpoint['epoch']})")
    
    # 加载验证集
    print("\n加载验证集...")
    all_data_dirs = Config.TRAIN_DATA_DIRS + Config.VAL_DATA_DIRS
    full_dataset = RadarDetectionDataset(all_data_dirs, data_fraction=Config.DATA_FRACTION, seed=Config.SEED)
    
    # 划分验证集
    total_size = len(full_dataset)
    train_size = int(0.8 * total_size)
    
    torch.manual_seed(Config.SEED)
    indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(Config.SEED)).tolist()
    val_indices = indices[train_size:]
    
    val_subset = Subset(full_dataset, val_indices)
    val_loader = DataLoader(val_subset, batch_size=16, shuffle=False,
                           num_workers=0, pin_memory=False)
    
    print(f"验证集样本数: {len(val_indices)}")
    
    # 生成阈值列表
    thresholds = np.linspace(0.1, 0.95, args.num_points).tolist()
    print(f"\n采样点数: {len(thresholds)}")
    print(f"阈值范围: [{thresholds[0]:.2f}, {thresholds[-1]:.2f}]")
    
    # 评估P-R曲线
    results = evaluate_pr_curve(model, val_loader, device, thresholds)
    
    # 绘制曲线
    print("\n绘制P-R曲线...")
    best_threshold, best_f1, ap = plot_pr_curve(results, save_path=args.output)
    
    # 打印总结
    print("\n" + "=" * 70)
    print("评估总结")
    print("=" * 70)
    print(f"Average Precision (AP): {ap:.4f}")
    print(f"最佳阈值: {best_threshold:.2f}")
    print(f"最佳F1-Score: {best_f1:.4f}")
    
    # 在最佳阈值下的详细指标
    best_result = results[np.argmax([r['f1'] for r in results])]
    print(f"\n在最佳阈值 {best_threshold:.2f} 下:")
    print(f"  Precision: {best_result['precision']:.4f}")
    print(f"  Recall:    {best_result['recall']:.4f}")
    print(f"  F1-Score:  {best_result['f1']:.4f}")
    print(f"  IoU:       {best_result['iou']:.4f}")
    print("=" * 70)
    
    # 保存数值结果
    results_file = Path(args.output).parent / 'pr_curve_results.txt'
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("Threshold,Precision,Recall,F1,IoU\n")
        for r in results:
            f.write(f"{r['threshold']:.3f},{r['precision']:.4f},{r['recall']:.4f},"
                   f"{r['f1']:.4f},{r['iou']:.4f}\n")
    print(f"\n✓ 数值结果已保存: {results_file}")


if __name__ == '__main__':
    main()

