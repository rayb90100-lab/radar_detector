"""
训练配置

所有超参数和路径配置
"""

import os
from pathlib import Path

class Config:
    """训练配置"""
    
    # ========== 数据配置 ==========
    # 自动扫描训练数据目录
    TRAINING_ROOT = '../data/training'
    
    # 自动发现所有场景（训练+验证比例）
    TRAIN_VAL_SPLIT_RATIO = 0.85  # 85%训练，15%验证
    
    # 数据使用量控制（快速实验用）
    DATA_FRACTION = 1.0  # 使用50%数据。设为1.0则用全部
    
    @staticmethod
    def _auto_discover_scenes(training_root='../data/training', split_ratio=0.85):
        """自动发现所有训练场景"""
        training_root = Path(training_root)
        if not training_root.exists():
            print(f"警告: 训练数据根目录不存在: {training_root}")
            return [], []
        
        # 查找所有包含.npz文件的子目录
        all_scenes = []
        for scene_dir in sorted(training_root.iterdir()):
            if scene_dir.is_dir():
                # 检查是否有.npz文件
                npz_files = list(scene_dir.glob('*.npz'))
                if npz_files:
                    all_scenes.append(str(scene_dir))
        
        if not all_scenes:
            print(f"警告: 未找到任何场景数据")
            return [], []
        
        # 按比例划分训练集和验证集
        import random
        random.seed(42)  # 固定随机种子保证可复现
        random.shuffle(all_scenes)
        
        split_idx = int(len(all_scenes) * split_ratio)
        train_scenes = all_scenes[:split_idx]
        val_scenes = all_scenes[split_idx:]
        
        return train_scenes, val_scenes
    
    # 训练数据目录（自动发现）
    TRAIN_DATA_DIRS, VAL_DATA_DIRS = _auto_discover_scenes.__func__('../data/training', 0.85)
    
    # 测试数据目录（可手动指定，或留空）
    TEST_DATA_DIRS = []
    
    # ========== 模型配置 ==========
    MODEL_NAME = 'lightunethollow_ddma'  # 模型名称（支持切换）
    MODEL_PARAMS = {
        'in_channels': 1,
        'base_channels': 32,  # 折中方案：32通道，平衡速度和容量
        'num_classes': 1,
        'dropout': 0.1,  # Dropout比例，防止过拟合
        # DDMA通道注意力参数
        'ddma_channels': 6,  # DDMA虚拟通道数
        'ddma_reduction': 2  # 注意力压缩比（6→3→6）
    }
    
    # ========== 训练配置 ==========
    BATCH_SIZE = 16  # 改回16，batch 32在这个配置下反而慢
    NUM_EPOCHS = 80
    LEARNING_RATE = 1e-4  # 降低学习率，稀疏任务更稳定
    WEIGHT_DECAY = 1e-4
    
    # 学习率调度
    LR_SCHEDULER = 'cosine'  # 'cosine', 'step', 'plateau'
    LR_STEP_SIZE = 10
    LR_GAMMA = 0.5
    
    # 早停（中空卷积需要更多训练，暂时关闭）
    EARLY_STOPPING = False
    PATIENCE = 10  # 验证loss不下降的epoch数
    
    # ========== 损失函数配置 ==========
    LOSS_TYPE = 'bce_logits'  # 使用 PyTorch 内置的 BCEWithLogitsLoss（更稳定）
    LOSS_WEIGHTS = {
        'pos_weight': 1.5  # 根据正负样本比例 1:38 设置
    }
    
    # ========== 优化器配置 ==========
    OPTIMIZER = 'adam'  # 'adam', 'adamw', 'sgd'
    
    # ========== 数据加载配置 ==========
    NUM_WORKERS = 8  # 从4提升到8，加快数据加载
    PIN_MEMORY = True
    
    # ========== 输出配置 ==========
    OUTPUT_DIR = './outputs'
    CHECKPOINT_DIR = './checkpoints'
    LOG_DIR = './logs'
    
    # ========== 日志配置 ==========
    LOG_INTERVAL = 10  # 每N个batch打印一次
    VAL_INTERVAL = 1   # 每N个epoch验证一次
    SAVE_INTERVAL = 5  # 每N个epoch保存一次模型
    
    # ========== 设备配置 ==========
    DEVICE = 'cuda'  # 'cuda', 'cpu'
    
    # ========== 随机种子 ==========
    SEED = 42
    
    # ========== 其他 ==========
    RESUME = None  # 恢复训练的checkpoint路径
    
    @classmethod
    def display(cls):
        """显示配置"""
        print("=" * 60)
        print("训练配置")
        print("=" * 60)
        print(f"模型: {cls.MODEL_NAME}")
        print(f"批大小: {cls.BATCH_SIZE}")
        print(f"训练轮数: {cls.NUM_EPOCHS}")
        print(f"学习率: {cls.LEARNING_RATE}")
        print(f"设备: {cls.DEVICE}")
        print(f"数据根目录: {cls.TRAINING_ROOT}")
        print(f"训练场景数: {len(cls.TRAIN_DATA_DIRS)}")
        print(f"验证场景数: {len(cls.VAL_DATA_DIRS)}")
        print(f"数据使用量: {cls.DATA_FRACTION*100:.0f}%")
        print(f"输出目录: {cls.OUTPUT_DIR}")
        print("=" * 60)
    
    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        os.makedirs(cls.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(cls.LOG_DIR, exist_ok=True)

# 便捷访问
cfg = Config()

