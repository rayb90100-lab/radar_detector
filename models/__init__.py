"""
雷达检测模型库

支持的模型：
- LightUNet: 轻量级U-Net
- LightUNetHollow: 中空卷积轻量级U-Net（用于抑制强目标周围虚警）
- LightUNetHollowDDMA: 中空卷积 + DDMA通道注意力U-Net
"""

from .registry import ModelRegistry
from .unet_light import LightUNet
from .unet_hollow import LightUNetHollow
from .unet_hollow_ddma import LightUNetHollowDDMA

# 注册所有可用模型
ModelRegistry.register('lightunet', LightUNet)
ModelRegistry.register('lightunethollow', LightUNetHollow)
ModelRegistry.register('lightunethollow_ddma', LightUNetHollowDDMA)

def build_model(model_name='lightunet', **kwargs):
    """
    构建模型
    
    Args:
        model_name: 模型名称
            - 'lightunet': 标准轻量级U-Net
            - 'lightunethollow': 中空卷积U-Net
            - 'lightunethollow_ddma': 中空卷积 + DDMA通道注意力U-Net
        **kwargs: 模型特定参数
    
    Returns:
        model: PyTorch模型实例
    """
    return ModelRegistry.build(model_name, **kwargs)

def list_models():
    """列出所有可用模型"""
    return ModelRegistry.list_models()

__all__ = ['build_model', 'list_models', 'LightUNet', 'LightUNetHollow', 'LightUNetHollowDDMA']

