"""
检测模型基类

所有模型都应继承此基类
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseDetector(nn.Module, ABC):
    """
    检测模型基类
    
    所有雷达检测模型的抽象基类
    """
    
    def __init__(self):
        super().__init__()
        self.input_shape = (384, 192)   # RDM输入尺寸
        self.output_shape = (384, 192)  # 输出热图尺寸
    
    @abstractmethod
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入RDM, shape (B, 1, 384, 192)
        
        Returns:
            output: 检测热图, shape (B, 1, 384, 192)
        """
        pass
    
    def get_num_params(self):
        """获取模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self):
        """获取模型信息"""
        return {
            'name': self.__class__.__name__,
            'num_params': self.get_num_params(),
            'input_shape': self.input_shape,
            'output_shape': self.output_shape
        }
    
    def print_model_info(self):
        """打印模型信息"""
        info = self.get_model_info()
        print("=" * 50)
        print(f"模型: {info['name']}")
        print(f"参数量: {info['num_params']:,}")
        print(f"输入尺寸: {info['input_shape']}")
        print(f"输出尺寸: {info['output_shape']}")
        print("=" * 50)

