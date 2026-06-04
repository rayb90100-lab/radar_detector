"""
中空卷积U-Net模型

基于LightUNet，在up4层引入中空卷积核
用于抑制强目标周围的虚警（模拟CFAR的保护窗机制）

中空卷积核结构 (5×5示例):
    ■ ■ ■ ■ ■
    ■ · · · ■
    ■ · ■ · ■    中心有权重，保护窗权重为0，外圈参考窗有权重
    ■ · · · ■
    ■ ■ ■ ■ ■
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseDetector


class HollowConv2d(nn.Module):
    """
    中空卷积层
    
    实现CFAR风格的中空卷积核：
    - 外圈（参考窗）：有权重，用于估计背景
    - 中间环（保护窗）：权重强制为0，隔离强目标能量
    - 中心（待检测单元）：有权重
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核尺寸（必须为奇数，默认5）
        guard_size: 保护窗尺寸（必须为奇数且小于kernel_size，默认3）
        padding: 填充大小（默认自动计算保持尺寸不变）
        bias: 是否使用偏置
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=5, guard_size=3, 
                 padding=None, bias=True):
        super().__init__()
        
        assert kernel_size % 2 == 1, "kernel_size 必须为奇数"
        assert guard_size % 2 == 1, "guard_size 必须为奇数"
        assert guard_size < kernel_size, "guard_size 必须小于 kernel_size"
        
        self.kernel_size = kernel_size
        self.guard_size = guard_size
        self.padding = padding if padding is not None else kernel_size // 2
        
        # 创建标准卷积层
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, bias=bias
        )
        
        # 创建中空mask并注册为buffer（不参与梯度计算，但会随模型保存/加载）
        mask = self._create_hollow_mask(kernel_size, guard_size)
        self.register_buffer('mask', mask)
    
    def _create_hollow_mask(self, kernel_size, guard_size):
        """
        创建中空mask
        
        结构示例 (kernel_size=5, guard_size=3):
            1 1 1 1 1
            1 0 0 0 1
            1 0 1 0 1    <- 中心为1
            1 0 0 0 1
            1 1 1 1 1
        """
        mask = torch.ones(kernel_size, kernel_size)
        
        # 计算保护窗的起始和结束位置
        center = kernel_size // 2
        guard_half = guard_size // 2
        
        # 将保护窗区域设为0
        start = center - guard_half
        end = center + guard_half + 1
        mask[start:end, start:end] = 0
        
        # 中心设为1（待检测单元）
        mask[center, center] = 1
        
        # 扩展维度以匹配卷积核权重形状 [out_ch, in_ch, H, W]
        mask = mask.view(1, 1, kernel_size, kernel_size)
        
        return mask
    
    def forward(self, x):
        # 应用mask到卷积核权重（保护窗权重置零）
        masked_weight = self.conv.weight * self.mask
        
        # 使用masked权重进行卷积
        return F.conv2d(
            x, masked_weight, self.conv.bias,
            stride=1, padding=self.padding
        )
    
    def extra_repr(self):
        return (f'kernel_size={self.kernel_size}, guard_size={self.guard_size}, '
                f'padding={self.padding}')


class HollowConvBlock(nn.Module):
    """
    中空卷积块: HollowConv -> BN -> ReLU -> HollowConv -> BN -> ReLU
    
    用于替换标准ConvBlock，在保持结构的同时引入中空卷积
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=5, guard_size=3, 
                 dropout=0.1):
        super().__init__()
        self.conv1 = HollowConv2d(in_channels, out_channels, 
                                   kernel_size=kernel_size, guard_size=guard_size)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = HollowConv2d(out_channels, out_channels,
                                   kernel_size=kernel_size, guard_size=guard_size)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
    
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        if self.dropout:
            x = self.dropout(x)
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class HollowDownBlock(nn.Module):
    """
    中空卷积下采样块: MaxPool -> HollowConvBlock
    
    用于替换标准DownBlock，在编码器中使用中空卷积
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=5, guard_size=3,
                 dropout=0.1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = HollowConvBlock(
            in_channels, out_channels,
            kernel_size=kernel_size, guard_size=guard_size,
            dropout=dropout
        )
    
    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class HollowUpBlock(nn.Module):
    """
    中空卷积上采样块: Upsample -> Concat -> HollowConvBlock
    
    用于替换标准UpBlock
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=5, guard_size=3,
                 dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        # concat后通道数翻倍
        self.conv = HollowConvBlock(
            out_channels * 2, out_channels,
            kernel_size=kernel_size, guard_size=guard_size,
            dropout=dropout
        )
    
    def forward(self, x1, x2):
        # x1: 来自下层的特征
        # x2: 来自编码器的跳跃连接
        x1 = self.up(x1)
        
        # 处理尺寸不匹配
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # 拼接
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


# ============ 从 unet_light.py 复用的标准模块 ============

class ConvBlock(nn.Module):
    """标准卷积块: Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    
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
    """标准上采样块: Upsample -> Concat -> ConvBlock"""
    
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, 2, stride=2)
        self.conv = ConvBlock(out_channels * 2, out_channels, dropout=dropout)
    
    def forward(self, x1, x2):
        x1 = self.up(x1)
        
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        return x


# ============ 主模型类 ============

class LightUNetHollow(BaseDetector):
    """
    中空卷积轻量级U-Net
    
    基于LightUNet，在down1层使用中空卷积核，用于抑制强目标周围的虚警。
    
    结构:
    - 编码器: 
        - inc: 标准ConvBlock
        - down1: HollowDownBlock（中空卷积）
        - down2, down3, down4: 标准DownBlock
    - 瓶颈层: 128 channels
    - 解码器: 与LightUNet相同，标准UpBlock
    - 输出: 1 channel (检测概率)
    
    Args:
        in_channels: 输入通道数，默认1
        base_channels: 基础通道数，默认16
        num_classes: 输出通道数，默认1
        dropout: dropout率，默认0.1
        hollow_kernel_size: 中空卷积核尺寸，默认5
        hollow_guard_size: 保护窗尺寸，默认3
    """
    
    def __init__(self, in_channels=1, base_channels=16, num_classes=1, dropout=0.1,
                 hollow_kernel_size=5, hollow_guard_size=3):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_classes = num_classes
        self.hollow_kernel_size = hollow_kernel_size
        self.hollow_guard_size = hollow_guard_size
        
        # ===== 编码器 =====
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
        
        # ===== 解码器（与LightUNet相同）=====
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
        """获取模型信息（重写以包含中空卷积参数）"""
        info = super().get_model_info()
        info['hollow_kernel_size'] = self.hollow_kernel_size
        info['hollow_guard_size'] = self.hollow_guard_size
        return info


# 测试代码
if __name__ == '__main__':
    print("=" * 60)
    print("测试 HollowConv2d")
    print("=" * 60)
    
    # 测试中空卷积层
    hollow_conv = HollowConv2d(16, 32, kernel_size=5, guard_size=3)
    print(f"中空卷积核 mask:\n{hollow_conv.mask.squeeze()}")
    
    # 测试前向传播
    x = torch.randn(2, 16, 64, 64)
    y = hollow_conv(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    
    print("\n" + "=" * 60)
    print("测试 LightUNetHollow")
    print("=" * 60)
    
    # 创建模型
    model = LightUNetHollow()
    model.print_model_info()
    
    # 测试前向传播
    x = torch.randn(2, 1, 384, 192)
    y = model(x)
    print(f"\n输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"输出范围: [{y.min():.3f}, {y.max():.3f}]")
    
    # 对比参数量
    from .unet_light import LightUNet
    light_model = LightUNet()
    print(f"\nLightUNet 参数量: {light_model.get_num_params():,}")
    print(f"LightUNetHollow 参数量: {model.get_num_params():,}")
    print(f"参数增加: {(model.get_num_params() - light_model.get_num_params()):,}")

