"""
训练脚本

使用方法:
    python train.py
    python train.py --model lightunet --epochs 100
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"  # 指定使用卡
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import Config
from dataset import build_dataloader, build_split_dataloaders
from models import build_model, list_models

def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

class DiceLoss(nn.Module):
    """Dice Loss - 适合分割任务"""
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = pred.view(-1)
        target = target.view(-1)
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice

class FocalLoss(nn.Module):
    """Focal Loss - 处理正负样本不平衡"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        bce = nn.functional.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()

class CombinedLoss(nn.Module):
    """组合损失: BCE + Dice"""
    def __init__(self, bce_weight=1.0, dice_weight=0.5, pos_weight=10.0):
        super().__init__()
        self.bce = nn.BCELoss(reduction='none')  # 改为'none'以便手动加权
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.pos_weight = pos_weight
    
    def forward(self, pred, target):
        bce_loss = self.bce(pred, target)
        bce_loss = bce_loss * (target * (self.pos_weight - 1) + 1)  # 正样本权重加权
        dice_loss = self.dice(pred, target)
        return self.bce_weight * bce_loss.mean() + self.dice_weight * dice_loss

def build_loss(loss_type='bce', loss_weights=None, device='cuda'):
    """构建损失函数"""
    if loss_type == 'bce':
        return nn.BCELoss()
    elif loss_type == 'bce_logits':
        # 使用 PyTorch 内置的 BCEWithLogitsLoss（更稳定，适合模型输出 logits）
        pos_weight = loss_weights.get('pos_weight', 1.0) if loss_weights else 1.0
        pos_weight_tensor = torch.tensor([pos_weight]).to(device)
        print(f"✓ 使用 BCEWithLogitsLoss (pos_weight={pos_weight})")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    elif loss_type == 'dice':
        return DiceLoss()
    elif loss_type == 'focal':
        return FocalLoss()
    elif loss_type == 'combined':
        if loss_weights:
            return CombinedLoss(
                bce_weight=loss_weights.get('bce', 1.0),
                dice_weight=loss_weights.get('dice', 0.5),
                pos_weight=loss_weights.get('pos_weight', 10.0)
            )
        return CombinedLoss()
    else:
        raise ValueError(f"不支持的损失函数: {loss_type}")

def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = len(dataloader)
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    for batch_idx, (rdm, heatmap, info) in enumerate(pbar):
        rdm = rdm.to(device)
        heatmap = heatmap.to(device)
        
        # 前向传播
        output = model(rdm)
        loss = criterion(output, heatmap)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        avg_loss = total_loss / (batch_idx + 1)
        
        pbar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        # TensorBoard记录
        if writer and batch_idx % Config.LOG_INTERVAL == 0:
            global_step = epoch * num_batches + batch_idx
            writer.add_scalar('Train/Loss', loss.item(), global_step)
    
    return total_loss / num_batches

def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for rdm, heatmap, info in tqdm(dataloader, desc='Validation'):
            rdm = rdm.to(device)
            heatmap = heatmap.to(device)
            
            output = model(rdm)
            loss = criterion(output, heatmap)
            
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return avg_loss

def save_checkpoint(model, optimizer, epoch, val_loss, path):
    """保存checkpoint"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
    }, path)
    print(f"✓ 已保存checkpoint: {path}")

def load_checkpoint(model, optimizer, path):
    """加载checkpoint"""
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    val_loss = checkpoint['val_loss']
    print(f"✓ 已加载checkpoint: {path} (epoch={epoch}, val_loss={val_loss:.4f})")
    return epoch, val_loss

def main(args):
    # 设置随机种子
    set_seed(Config.SEED)
    
    # 创建目录
    Config.create_dirs()
    
    # 显示配置
    Config.display()
    
    # 设备
    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 构建数据加载器（场景内随机划分）
    print("\n加载数据...")
    print(f"[DEBUG] DATA_FRACTION = {Config.DATA_FRACTION}")  # 调试信息
    all_data_dirs = Config.TRAIN_DATA_DIRS + Config.VAL_DATA_DIRS
    
    train_loader, val_loader, dataset_stats = build_split_dataloaders(
        all_data_dirs,
        train_ratio=0.8,
        batch_size=Config.BATCH_SIZE,
        num_workers=Config.NUM_WORKERS,
        seed=Config.SEED,
        data_fraction=Config.DATA_FRACTION
    )
    
    print(f"训练集: {len(train_loader.dataset)} 样本, {len(train_loader)} 批次")
    print(f"验证集: {len(val_loader.dataset)} 样本, {len(val_loader)} 批次")
    
    # 构建模型
    print(f"\n构建模型: {args.model}")
    
    # 根据模型名称过滤参数（避免传入不支持的参数）
    model_params = {
        'in_channels': Config.MODEL_PARAMS.get('in_channels', 1),
        'base_channels': Config.MODEL_PARAMS.get('base_channels', 16),
        'num_classes': Config.MODEL_PARAMS.get('num_classes', 1),
        'dropout': Config.MODEL_PARAMS.get('dropout', 0.1),
    }
    
    # 如果是DDMA模型，添加DDMA参数
    if 'ddma' in args.model.lower():
        model_params['ddma_channels'] = Config.MODEL_PARAMS.get('ddma_channels', 6)
        model_params['ddma_reduction'] = Config.MODEL_PARAMS.get('ddma_reduction', 2)
    
    model = build_model(args.model, **model_params)
    model = model.to(device)
    model.print_model_info()
    
    # 损失函数
    criterion = build_loss(Config.LOSS_TYPE, Config.LOSS_WEIGHTS, device)
    
    # 优化器
    if Config.OPTIMIZER == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    elif Config.OPTIMIZER == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    else:
        optimizer = optim.SGD(model.parameters(), lr=Config.LEARNING_RATE, momentum=0.9, weight_decay=Config.WEIGHT_DECAY)
    
    # 学习率调度器
    if Config.LR_SCHEDULER == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.NUM_EPOCHS)
    elif Config.LR_SCHEDULER == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=Config.LR_STEP_SIZE, gamma=Config.LR_GAMMA)
    else:
        scheduler = None
    
    # TensorBoard
    writer = SummaryWriter(Config.LOG_DIR)
    
    # 恢复训练
    start_epoch = 0
    best_val_loss = float('inf')
    patience_counter = 0
    
    if Config.RESUME:
        start_epoch, best_val_loss = load_checkpoint(model, optimizer, Config.RESUME)
        start_epoch += 1
    
    # 训练循环
    print(f"\n开始训练...")
    print("=" * 60)
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start_time = time.time()
        
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch, writer)
        
        # 验证
        val_loss = validate(model, val_loader, criterion, device)
        
        # 学习率调度
        if scheduler:
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
        else:
            current_lr = Config.LEARNING_RATE
        
        # 记录
        epoch_time = time.time() - epoch_start_time
        print(f"\nEpoch {epoch}/{args.epochs-1}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  LR:         {current_lr:.6f}")
        print(f"  Time:       {epoch_time:.1f}s")
        
        writer.add_scalar('Val/Loss', val_loss, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_path = os.path.join(Config.CHECKPOINT_DIR, 'best_model.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, save_path)
            patience_counter = 0
            print(f"  ✓ 新的最佳模型! (Val Loss: {val_loss:.4f})")
        else:
            patience_counter += 1
        
        # 定期保存
        if (epoch + 1) % Config.SAVE_INTERVAL == 0:
            save_path = os.path.join(Config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
            save_checkpoint(model, optimizer, epoch, val_loss, save_path)
        
        # 早停
        if Config.EARLY_STOPPING and patience_counter >= Config.PATIENCE:
            print(f"\n早停: 验证loss已经{Config.PATIENCE}个epoch没有改善")
            break
    
    # 保存最终模型
    final_path = os.path.join(Config.CHECKPOINT_DIR, 'final_model.pth')
    save_checkpoint(model, optimizer, epoch, val_loss, final_path)
    
    writer.close()
    print("\n训练完成!")
    print(f"最佳验证Loss: {best_val_loss:.4f}")
    print(f"模型保存在: {Config.CHECKPOINT_DIR}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练雷达检测模型')
    parser.add_argument('--model', type=str, default=Config.MODEL_NAME,
                        choices=list_models(), help='模型名称')
    parser.add_argument('--epochs', type=int, default=Config.NUM_EPOCHS,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=Config.BATCH_SIZE,
                        help='批大小')
    parser.add_argument('--lr', type=float, default=Config.LEARNING_RATE,
                        help='学习率')
    parser.add_argument('--device', type=str, default=Config.DEVICE,
                        choices=['cuda', 'cpu'], help='设备')
    
    args = parser.parse_args()
    
    # 更新配置
    Config.MODEL_NAME = args.model
    Config.NUM_EPOCHS = args.epochs
    Config.BATCH_SIZE = args.batch_size
    Config.LEARNING_RATE = args.lr
    Config.DEVICE = args.device
    
    main(args)

