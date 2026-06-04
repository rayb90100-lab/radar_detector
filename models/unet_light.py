"""
轻量级U-Net模型

专门为雷达RDM检测设计的轻量级U-Net
参数量: ~800K
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseDetector

class ConvBlock(nn.Module):
    """卷积块: Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        if self.dropout:
            x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        return x

class DownBlock(nn.Module):
    """下采样块: MaxPool -> ConvBlock"""
    
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = ConvBlock(in_channels, out_channels, dropout=dropout)
    
    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x

class UpBlock(nn.Module):
    """上采样块: Upsample -> Concat -> ConvBlock"""
    
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        # concat后通道数翻倍：out_channels + out_channels = 2 * out_channels
        self.conv = ConvBlock(out_channels * 2, out_channels, dropout=dropout)
    
    def forward(self, x1, x2):
        # x1: 来自下层的特征
        # x2: 来自编码器的跳跃连接
        x1 = self.up(x1)
        
        # 处理尺寸不匹配（如果有的话）
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 拼接
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x

class LightUNet(BaseDetector):
    """
    轻量级U-Net
    
    结构:
    - 编码器: 4层下采样 [1, 16, 32, 64, 128]
    - 瓶颈层: 128 channels
    - 解码器: 4层上采样 [128, 64, 32, 16] 
    - 输出: 1 channel (检测概率)
    
    Args:
        in_channels: 输入通道数，默认1 (单通道RDM)
        base_channels: 基础通道数，默认16
        num_classes: 输出通道数，默认1 (单通道热图)
    """
    
    def __init__(self, in_channels=1, base_channels=16, num_classes=1, dropout=0.1):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_classes = num_classes
        
        # 编码器（深层使用dropout）
        self.inc = ConvBlock(in_channels, base_channels, dropout=0)  # 浅层不用dropout
        self.down1 = DownBlock(base_channels, base_channels * 2, dropout=0)
        self.down2 = DownBlock(base_channels * 2, base_channels * 4, dropout=dropout*0.5)
        self.down3 = DownBlock(base_channels * 4, base_channels * 8, dropout=dropout)
        
        # 瓶颈层（最深层）- 使用更强的dropout防止过拟合
        self.down4 = DownBlock(base_channels * 8, base_channels * 8, dropout=dropout*1.5)
        
        # 解码器（逐渐减少dropout）
        self.up1 = UpBlock(base_channels * 8, base_channels * 8, dropout=dropout)
        self.up2 = UpBlock(base_channels * 8, base_channels * 4, dropout=dropout*0.5)
        self.up3 = UpBlock(base_channels * 4, base_channels * 2, dropout=0)
        self.up4 = UpBlock(base_channels * 2, base_channels, dropout=0)
        
        # 输出层
        self.outc = nn.Conv2d(base_channels, num_classes, 1)
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (B, 1, 384, 192) - 输入RDM
        
        Returns:
            (B, 1, 384, 192) - 检测热图
        """
        # 编码器（下采样）
        x1 = self.inc(x)      # (B, 16, 384, 192)
        x2 = self.down1(x1)   # (B, 32, 192, 96)
        x3 = self.down2(x2)   # (B, 64, 96, 48)
        x4 = self.down3(x3)   # (B, 128, 48, 24)
        x5 = self.down4(x4)   # (B, 128, 24, 12)
        
        # 解码器（上采样 + 跳跃连接）
        x = self.up1(x5, x4)  # (B, 128, 48, 24)
        x = self.up2(x, x3)   # (B, 64, 96, 48)
        x = self.up3(x, x2)   # (B, 32, 192, 96)
        x = self.up4(x, x1)   # (B, 16, 384, 192)
        
        # 输出层 - 输出 logits（不经过 sigmoid）
        # 训练时使用 BCEWithLogitsLoss（更稳定）
        # 推理时手动加 sigmoid
        out = self.outc(x)    # (B, 1, 384, 192)
        
        return out

# 测试代码
if __name__ == '__main__':
    # 创建模型
    model = LightUNet()
    model.print_model_info()
    
    # 测试前向传播
    x = torch.randn(2, 1, 384, 192)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"输出范围: [{y.min():.3f}, {y.max():.3f}]")

