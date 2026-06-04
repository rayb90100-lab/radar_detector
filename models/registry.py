"""
模型注册器

用于管理和切换不同的检测模型
"""

class ModelRegistry:
    """模型注册中心"""
    
    _models = {}
    
    @classmethod
    def register(cls, name, model_class):
        """
        注册模型
        
        Args:
            name: 模型名称（小写）
            model_class: 模型类
        """
        name = name.lower()
        
        # 静默注册（避免多进程重复打印）
        if name in cls._models:
            # 模型已存在，静默覆盖
            pass
        cls._models[name] = model_class
    
    @classmethod
    def build(cls, name, **kwargs):
        """
        构建模型实例
        
        Args:
            name: 模型名称
            **kwargs: 模型参数
        
        Returns:
            model实例
        """
        name = name.lower()
        if name not in cls._models:
            available = ', '.join(cls._models.keys())
            raise ValueError(f"模型 '{name}' 未注册。可用模型: {available}")
        
        model_class = cls._models[name]
        return model_class(**kwargs)
    
    @classmethod
    def list_models(cls):
        """列出所有已注册的模型"""
        return list(cls._models.keys())
    
    @classmethod
    def get_model_class(cls, name):
        """获取模型类（不实例化）"""
        name = name.lower()
        if name not in cls._models:
            raise ValueError(f"模型 '{name}' 未注册")
        return cls._models[name]

