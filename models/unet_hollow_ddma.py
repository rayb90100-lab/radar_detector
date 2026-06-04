"""
中空卷积 + DDMA通道注意力 U-Net模型

在 LightUNetHollow 的基础上，在输入层添加 DDMA通道注意力模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseDetector
from .unet_hollow import HollowDownBlock, ConvBlock, DownBlock, UpBlock


class DDMAChannelAttention(nn.Module):
    """
    基于DDMA体制的通道自注意力模块
    
    原理：
    - DDMA（Doppler Division Multiple Access）体制下，RDM由6个虚拟通道组成
    - 将384×192的RDM reshape为6个64×192的通道
    - 使用1×1卷积学习每个通道、每个位置的权重谱图
    - 通过Sigmoid独立激活（允许多通道同时重要，不强制6选1）
    - 加权后reshape回原始形状，输入输出形状不变
    
    数据流:
        (B, 1, 384, 192) 
        → reshape → (B, 6, 64, 192)
        → 1×1 Conv → (B, 6, 64, 192) 权重谱图
        → Sigmoid → 加权 
        → reshape → (B, 1, 384, 192)
    
    Args:
        num_channels: DDMA虚拟通道数，默认6
        reduction: 压缩比，用于降低参数量，默认2
    """
    
    def __init__(self, num_channels=6, reduction=2):
        super().__init__()
        
        self.num_channels = num_channels
        self.reduction = reduction
        
        # 1×1卷积学习通道权重（逐像素、逐通道）
        self.channel_weight = nn.Sequential(
            # 压缩：6 → 3（降低参数量，增加非线性）
            nn.Conv2d(num_channels, num_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            # 还原：3 → 6
            nn.Conv2d(num_channels // reduction, num_channels, 1, bias=False),
            # 独立激活（每个通道独立判断重要性）
            nn.Sigmoid()
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: (B, 1, 384, 192) - 输入RDM
        
        Returns:
            (B, 1, 384, 192) - 通道加权后的RDM
        """
        B, C, H, W = x.shape
        assert C == 1 and H == 384 and W == 192, \
            f"输入必须是 (B, 1, 384, 192)，实际是 {x.shape}"
        
        # 计算每个通道的高度
        channel_height = H // self.num_channels
        
        # Step 1: Reshape为6个DDMA通道
        # (B, 1, 384, 192) → (B, 6, 64, 192)
        x_reshaped = x.view(B, self.num_channels, channel_height, W)
        
        # Step 2: 学习权重谱图（1×1卷积，保留空间信息）
        # (B, 6, 64, 192) → (B, 6, 64, 192)
        weight = self.channel_weight(x_reshaped)
        
        # Step 3: 加权（逐元素乘法）
        x_weighted = x_reshaped * weight
        
        # Step 4: Reshape回原始形状
        # (B, 6, 64, 192) → (B, 1, 384, 192)
        x_out = x_weighted.view(B, C, H, W)
        
        return x_out
    
    def extra_repr(self):
        return f'num_channels={self.num_channels}, reduction={self.reduction}'


class LightUNetHollowDDMA(BaseDetector):
    """
    中空卷积 + DDMA通道注意力 轻量级U-Net
    
    在 LightUNetHollow 的基础上，在输入层添加 DDMA通道注意力模块。
    
    结构:
    - 输入层: DDMAChannelAttention（学习6个DDMA通道的重要性）
    - 编码器: 
        - inc: 标准ConvBlock
        - down1: HollowDownBlock（中空卷积）
        - down2, down3, down4: 标准DownBlock
    - 瓶颈层: 128 channels
    - 解码器: 标准UpBlock
    - 输出: 1 channel (检测概率)
    
    Args:
        in_channels: 输入通道数，默认1
        base_channels: 基础通道数，默认16
        num_classes: 输出通道数，默认1
        dropout: dropout率，默认0.1
        hollow_kernel_size: 中空卷积核尺寸，默认5
        hollow_guard_size: 保护窗尺寸，默认3
        ddma_channels: DDMA虚拟通道数，默认6
        ddma_reduction: DDMA注意力压缩比，默认2
    """
    
    def __init__(self, in_channels=1, base_channels=16, num_classes=1, dropout=0.1,
                 hollow_kernel_size=5, hollow_guard_size=3, 
                 ddma_channels=6, ddma_reduction=2):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_classes = num_classes
        self.hollow_kernel_size = hollow_kernel_size
        self.hollow_guard_size = hollow_guard_size
        self.ddma_channels = ddma_channels
        self.ddma_reduction = ddma_reduction
        
        # ===== 输入层：DDMA通道注意力 =====
        self.ddma_attention = DDMAChannelAttention(
            num_channels=ddma_channels,
            reduction=ddma_reduction
        )
        
        # ===== 编码器（与 LightUNetHollow 相同）=====
        self.inc = ConvBlock(in_channels, base_channels, dropout=0)
        
        # down1: 使用中空卷积
        self.down1 = HollowDownBlock(
            base_channels, base_channels * 2,
            kernel_size=hollow_kernel_size,
            guard_size=hollow_guard_size,
            dropout=0
        )
        
        # down2, down3, down4: 标准DownBlock
        self.down2 = DownBlock(base_channels * 2, base_channels * 4, dropout=dropout*0.5)
        self.down3 = DownBlock(base_channels * 4, base_channels * 8, dropout=dropout)
        
        # 瓶颈层
        self.down4 = DownBlock(base_channels * 8, base_channels * 8, dropout=dropout*1.5)
        
        # ===== 解码器（与 LightUNetHollow 相同）=====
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
        # 输入层：DDMA通道注意力
        x = self.ddma_attention(x)  # (B, 1, 384, 192) → (B, 1, 384, 192)
        
        # 编码器（下采样）
        x1 = self.inc(x)      # (B, 16, 384, 192)
        x2 = self.down1(x1)   # (B, 32, 192, 96) - 使用中空卷积
        x3 = self.down2(x2)   # (B, 64, 96, 48)
        x4 = self.down3(x3)   # (B, 128, 48, 24)
        x5 = self.down4(x4)   # (B, 128, 24, 12)
        
        # 解码器（上采样 + 跳跃连接）
        x = self.up1(x5, x4)  # (B, 128, 48, 24)
        x = self.up2(x, x3)   # (B, 64, 96, 48)
        x = self.up3(x, x2)   # (B, 32, 192, 96)
        x = self.up4(x, x1)   # (B, 16, 384, 192)
        
        # 输出层
        out = self.outc(x)    # (B, 1, 384, 192)
        
        return out
    
    def get_model_info(self):
        """获取模型信息（重写以包含中空卷积和DDMA参数）"""
        info = super().get_model_info()
        info['hollow_kernel_size'] = self.hollow_kernel_size
        info['hollow_guard_size'] = self.hollow_guard_size
        info['ddma_channels'] = self.ddma_channels
        info['ddma_reduction'] = self.ddma_reduction
        return info


# 测试代码
if __name__ == '__main__':
    print("=" * 60)
    print("测试 DDMAChannelAttention")
    print("=" * 60)
    
    # 测试DDMA通道注意力
    ddma_attention = DDMAChannelAttention(num_channels=6, reduction=2)
    print(f"DDMA通道注意力模块:")
    print(f"  通道数: {ddma_attention.num_channels}")
    print(f"  压缩比: {ddma_attention.reduction}")
    print(f"  参数量: {sum(p.numel() for p in ddma_attention.parameters()):,}")
    
    # 测试前向传播
    x = torch.randn(2, 1, 384, 192)
    y = ddma_attention(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"形状保持: {x.shape == y.shape}")
    
    print("\n" + "=" * 60)
    print("测试 LightUNetHollowDDMA")
    print("=" * 60)
    
    # 创建模型
    model = LightUNetHollowDDMA()
    model.print_model_info()
    
    # 测试前向传播
    x = torch.randn(2, 1, 384, 192)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"输出范围: [{y.min():.3f}, {y.max():.3f}]")
    
    # 对比参数量
    from .unet_light import LightUNet
    from .unet_hollow import LightUNetHollow
    
    light_model = LightUNet()
    hollow_model = LightUNetHollow()
    
    print("\n" + "=" * 60)
    print("模型对比")
    print("=" * 60)
    print(f"LightUNet 参数量:          {light_model.get_num_params():,}")
    print(f"LightUNetHollow 参数量:    {hollow_model.get_num_params():,}")
    print(f"LightUNetHollowDDMA 参数量: {model.get_num_params():,}")
    print(f"\n相比 LightUNet:")
    print(f"  Hollow 增加:     {(hollow_model.get_num_params() - light_model.get_num_params()):,}")
    print(f"  Hollow+DDMA 增加: {(model.get_num_params() - light_model.get_num_params()):,}")
    print(f"\n相比 LightUNetHollow:")
    print(f"  DDMA 增加:       {(model.get_num_params() - hollow_model.get_num_params()):,}")

