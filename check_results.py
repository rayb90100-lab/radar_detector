"""
查看训练结果

功能：
1. 显示checkpoint信息
2. 绘制loss曲线
3. 计算准确率指标
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from tensorboard.backend.event_processing import event_accumulator
from torch.utils.data import Subset
import random

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_tensorboard_logs(log_dir='logs'):
    """从TensorBoard日志中加载loss数据"""
    log_dir = Path(log_dir)
    
    train_losses = []
    val_losses = []
    epochs = []
    
    # 查找event文件
    event_files = list(log_dir.glob('events.out.tfevents.*'))
    if not event_files:
        print("警告: 未找到TensorBoard日志文件")
        return None, None, None
    
    # 读取最新的event文件
    event_file = sorted(event_files)[-1]
    print(f"读取日志: {event_file.name}")
    
    try:
        ea = event_accumulator.EventAccumulator(str(event_file))
        ea.Reload()
        
        # 提取训练loss
        if 'Train/Loss' in ea.Tags()['scalars']:
            train_events = ea.Scalars('Train/Loss')
            train_losses = [(e.step, e.value) for e in train_events]
        
        # 提取验证loss
        if 'Val/Loss' in ea.Tags()['scalars']:
            val_events = ea.Scalars('Val/Loss')
            val_losses = [(e.step, e.value) for e in val_events]
            epochs = [e.step for e in val_events]
        
        print(f"✓ 加载 {len(train_losses)} 个训练点, {len(val_losses)} 个验证点")
        
        return train_losses, val_losses, epochs
        
    except Exception as e:
        print(f"读取日志出错: {e}")
        return None, None, None

def plot_loss_curves(train_losses, val_losses, epochs, save_path='loss_curves.png'):
    """绘制loss曲线"""
    if train_losses is None or val_losses is None:
        print("无法绘制曲线：缺少数据")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    train_steps, train_vals = zip(*train_losses) if train_losses else ([], [])
    val_steps, val_vals = zip(*val_losses) if val_losses else ([], [])
    
    # 计算每个epoch对应的step（用于将val loss映射到正确的横坐标）
    if train_losses and val_losses and len(epochs) > 0:
        # 精确找到每个epoch结束时的step
        # train_steps中包含了所有训练batch的step: epoch * num_batches + batch_idx
        # 我们需要为每个epoch找到最后一个batch的step
        
        train_steps_list = list(train_steps)
        max_train_step = max(train_steps_list)
        num_val_epochs = len(epochs)
        
        # 方法：计算每个epoch的平均batch数，然后映射
        # 每个epoch结束时，step应该约等于 (epoch + 1) * batches_per_epoch - 1
        # 但为了简化，我们将val loss放在每个epoch的结束位置
        if num_val_epochs > 1:
            # 根据train loss的step范围，估算每个epoch的step数
            # 最后一个epoch的编号
            last_epoch = max(epochs)
            steps_per_epoch = max_train_step / (last_epoch + 1) if last_epoch >= 0 else 1
            
            # 将每个epoch映射到该epoch结束时的step（即下一个epoch开始前）
            val_steps_mapped = [(epoch + 1) * steps_per_epoch for epoch in epochs]
        else:
            val_steps_mapped = val_steps
    else:
        val_steps_mapped = val_steps
    
    # 左图：完整训练过程（纵轴从0开始）
    if train_losses:
        ax1.plot(train_steps, train_vals, label='Train Loss (每个batch)', 
                alpha=0.4, linewidth=0.5, color='steelblue')
    
    if val_losses:
        ax1.plot(val_steps_mapped, val_vals, label='Val Loss (每个epoch)', 
                linewidth=2.5, marker='o', markersize=5, color='orange')
    
    ax1.set_xlabel('Training Step', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('训练过程Loss曲线\n(蓝色=训练batch, 橙色=验证epoch)', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    # 纵轴自适应（显示有效变化范围）
    # matplotlib会自动根据数据范围调整
    
    # 右图：每个epoch的验证loss（更清晰）
    if val_losses and epochs:
        ax2.plot(epochs, val_vals, 'o-', linewidth=2, markersize=7, color='steelblue')
        
        # 标注最佳epoch
        best_idx = np.argmin(val_vals)
        best_epoch = epochs[best_idx]
        best_loss = val_vals[best_idx]
        ax2.plot(best_epoch, best_loss, 'r*', markersize=20, 
                label=f'最佳: Epoch {best_epoch}, Loss {best_loss:.4f}', zorder=5)
        
        # 标注当前趋势
        if len(val_vals) >= 5:
            # 计算最后5个epoch的平均loss vs 最佳loss
            recent_avg = np.mean(val_vals[-5:])
            if recent_avg > best_loss * 1.05:
                trend_text = '⚠️ 可能过拟合'
                ax2.text(0.98, 0.98, trend_text, transform=ax2.transAxes,
                        fontsize=11, va='top', ha='right',
                        bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('Validation Loss', fontsize=11)
        ax2.set_title('验证Loss变化\n(数值越低越好)', fontsize=12)
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # 添加说明文字
        ax2.text(0.02, 0.02, f'验证Loss范围: [{min(val_vals):.4f}, {max(val_vals):.4f}]\n'
                              f'最佳改善: {(max(val_vals)-best_loss)/max(val_vals)*100:.1f}%',
                transform=ax2.transAxes, fontsize=9, va='bottom',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ 已保存loss曲线: {save_path}")
    plt.close()

def calculate_metrics(model, dataloader, device='cuda', threshold=0.5, max_batches=None):
    """
    计算准确率指标
    
    指标：
    - IoU (Intersection over Union)
    - Precision (精确率)
    - Recall (召回率)
    - F1-Score
    - Pixel Accuracy (像素准确率)
    
    Args:
        max_batches: 最多计算多少个batch（用于快速评估）
    """
    model.eval()
    
    total_iou = 0
    total_precision = 0
    total_recall = 0
    total_f1 = 0
    total_pixel_acc = 0
    num_samples = 0
    
    # 计算实际要执行的batch数（避开最后一个batch的Windows bug）
    total_batches = len(dataloader)
    if max_batches is None:
        # 不执行最后一个batch（避免Windows DataLoader bug）
        effective_batches = total_batches - 1
    else:
        effective_batches = min(max_batches, total_batches - 1)
    
    print(f"  (跳过最后一个batch以避免Windows兼容性问题，实际评估: {effective_batches}/{total_batches} batches)")
    
    with torch.no_grad():
        for batch_idx, (rdm, heatmap_gt, info) in enumerate(tqdm(dataloader, desc='计算指标', total=effective_batches)):
            # 限制batch数量（永远不执行最后一个）
            if batch_idx >= effective_batches:
                break
                
            rdm = rdm.to(device)
            heatmap_gt = heatmap_gt.to(device)
            
            # 预测
            heatmap_pred = model(rdm)
            
            # 二值化
            pred_binary = (heatmap_pred > threshold).float()
            gt_binary = (heatmap_gt > threshold).float()
            
            # 计算指标（逐样本）
            for i in range(rdm.size(0)):
                pred = pred_binary[i, 0].cpu().numpy()
                gt = gt_binary[i, 0].cpu().numpy()
                
                # Intersection and Union
                intersection = np.logical_and(pred, gt).sum()
                union = np.logical_or(pred, gt).sum()
                
                # IoU
                iou = intersection / (union + 1e-8)
                total_iou += iou
                
                # Precision & Recall
                tp = intersection
                fp = (pred > gt).sum()
                fn = (gt > pred).sum()
                
                precision = tp / (tp + fp + 1e-8)
                recall = tp / (tp + fn + 1e-8)
                f1 = 2 * precision * recall / (precision + recall + 1e-8)
                
                total_precision += precision
                total_recall += recall
                total_f1 += f1
                
                # Pixel Accuracy
                correct = (pred == gt).sum()
                total = pred.size
                pixel_acc = correct / total
                total_pixel_acc += pixel_acc
                
                num_samples += 1
    
    # 平均指标
    metrics = {
        'IoU': total_iou / num_samples,
        'Precision': total_precision / num_samples,
        'Recall': total_recall / num_samples,
        'F1-Score': total_f1 / num_samples,
        'Pixel Accuracy': total_pixel_acc / num_samples
    }
    
    return metrics

def main():
    checkpoint_dir = Path('checkpoints')
    
    print("=" * 70)
    print("训练结果分析")
    print("=" * 70)
    print()
    
    # 1. 查看checkpoint信息
    print("【1】Checkpoint信息")
    print("-" * 70)
    
    best_epoch = None
    best_loss = None
    
    if (checkpoint_dir / 'best_model.pth').exists():
        ckpt = torch.load('checkpoints/best_model.pth', map_location='cpu', weights_only=False)
        best_epoch = ckpt['epoch']
        best_loss = ckpt['val_loss']
        print(f"最佳模型: Epoch {best_epoch}, Val Loss {best_loss:.6f}")
    
    if (checkpoint_dir / 'final_model.pth').exists():
        ckpt = torch.load('checkpoints/final_model.pth', map_location='cpu', weights_only=False)
        print(f"最终模型: Epoch {ckpt['epoch']}, Val Loss {ckpt['val_loss']:.6f}")
    
    print()
    
    # 2. 绘制loss曲线
    print("【2】Loss曲线")
    print("-" * 70)
    train_losses, val_losses, epochs = load_tensorboard_logs('logs')
    
    if train_losses and val_losses:
        plot_loss_curves(train_losses, val_losses, epochs)
        
        # 统计信息
        _, val_vals = zip(*val_losses)
        print(f"验证Loss范围: [{min(val_vals):.6f}, {max(val_vals):.6f}]")
        print(f"最佳Epoch: {epochs[np.argmin(val_vals)]}")
    
    print()
    
    # 3. 计算准确率
    print("【3】模型准确率")
    print("-" * 70)
    
    try:
        from models import build_model
        from dataset import RadarDetectionDataset
        from config import Config
        from torch.utils.data import DataLoader, Subset
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 加载最佳模型
        if (checkpoint_dir / 'best_model.pth').exists():
            # 根据模型名称过滤参数（避免传入不支持的参数）
            model_params = {
                'in_channels': Config.MODEL_PARAMS.get('in_channels', 1),
                'base_channels': Config.MODEL_PARAMS.get('base_channels', 16),
                'num_classes': Config.MODEL_PARAMS.get('num_classes', 1),
                'dropout': Config.MODEL_PARAMS.get('dropout', 0.1),
            }
            
            # 如果是DDMA模型，添加DDMA参数
            if 'ddma' in Config.MODEL_NAME.lower():
                model_params['ddma_channels'] = Config.MODEL_PARAMS.get('ddma_channels', 6)
                model_params['ddma_reduction'] = Config.MODEL_PARAMS.get('ddma_reduction', 2)
            
            model = build_model(Config.MODEL_NAME, **model_params)
            ckpt = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            model = model.to(device)
            print(f"✓ 已加载最佳模型 (Epoch {ckpt['epoch']})")
            
            # 加载完整数据集并手动划分（与训练时相同的方式）
            print("\n加载数据（使用训练时的划分）...")
            print(f"数据使用量: {Config.DATA_FRACTION*100:.0f}% (与训练时一致)")
            all_data_dirs = Config.TRAIN_DATA_DIRS + Config.VAL_DATA_DIRS
            
            full_dataset = RadarDetectionDataset(all_data_dirs, data_fraction=Config.DATA_FRACTION, seed=Config.SEED)
            
            # 使用与训练时相同的划分方式（与 random_split 一致）
            total_size = len(full_dataset)
            train_size = int(0.8 * total_size)
            
            # 使用 torch.randperm 生成随机索引（与 random_split 内部实现一致）
            torch.manual_seed(Config.SEED)
            indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(Config.SEED)).tolist()
            
            train_indices = indices[:train_size]
            val_indices = indices[train_size:]
            
            print(f"数据集划分:")
            print(f"  总样本数: {total_size}")
            print(f"  训练集: {len(train_indices)} (80%)")
            print(f"  验证集: {len(val_indices)} (20%)")
            
            # 验证集指标（使用训练时的实际数据量）
            print(f"\n验证集指标 (全部 {len(val_indices)} 样本):")
            val_subset = Subset(full_dataset, val_indices)
            val_loader = DataLoader(val_subset, batch_size=8, shuffle=False,
                                   num_workers=0, pin_memory=False)
            
            print("开始计算验证集指标...")
            val_metrics = calculate_metrics(model, val_loader, device)
            for k, v in val_metrics.items():
                print(f"  {k:20s}: {v:.4f}")
                
    except Exception as e:
        print(f"计算准确率时出错: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    print("=" * 70)
    print("分析完成")
    print("=" * 70)

if __name__ == '__main__':
    main()

