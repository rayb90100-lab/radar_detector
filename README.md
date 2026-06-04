# 雷达检测神经网络

基于深度学习的雷达 RDM（Range-Doppler Map）目标检测系统，支持多种 U-Net 模型架构与一键切换。

---

## 📁 项目结构

```
radar_detector/
├── models/
│   ├── __init__.py            # 模型统一接口与注册
│   ├── base_model.py          # 模型基类 BaseDetector
│   ├── registry.py            # 模型注册器（支持切换）
│   ├── unet_light.py          # 轻量级 U-Net (LightUNet)
│   ├── unet_hollow.py         # 中空卷积 U-Net (LightUNetHollow)
│   └── unet_hollow_ddma.py    # 中空卷积 + DDMA 注意力 (LightUNetHollowDDMA)
├── config.py                  # 训练/模型配置
├── dataset.py                 # 数据加载器
├── train.py                   # 训练脚本
├── inference.py               # 单帧推理
├── batch_inference.py         # 批量推理
├── evaluate_pr_curve.py       # PR 曲线评估
├── check_results.py           # 查看训练结果与指标
├── compare_results.py         # 与 C++ 算法结果对比
├── quick_check_threshold.py   # 快速阈值检查
├── visualize_comparison.py    # 推理结果可视化对比
├── visualize_label_comparison.py  # 标签可视化对比
├── requirements.txt
└── README.md
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 或手动安装
pip install torch torchvision numpy matplotlib tensorboard scipy tqdm Pillow
```

### 2. 训练模型

```bash
cd radar_detector

# 使用默认配置训练（默认模型 lightunethollow_ddma）
python train.py

# 自定义参数
python train.py --model lightunet --epochs 80 --batch-size 16 --lr 1e-4
```

### 3. 推理

```bash
# 单帧推理
python inference.py --checkpoint checkpoints/best_model.pth \
                    --input ../data/training/scene_01/frame_000001.npz \
                    --visualize --output result.png

# 批量推理
python batch_inference.py --checkpoint checkpoints/best_model.pth \
                          --input ../data/reasoning/inputs \
                          --output ../data/reasoning/outputs
```

---

## 🎯 支持的模型

通过注册器统一管理，可在 `config.py` 中一键切换：

| 模型名称 | 说明 | 适用场景 |
|---------|------|----------|
| **lightunet** | 轻量级 U-Net（约 800K 参数） | 平衡速度与精度的基础模型 |
| **lightunethollow** | 中空卷积 U-Net，在 up4 层引入 CFAR 风格的中空卷积核（中心+参考窗有权重、保护窗为 0） | 抑制强目标周围的虚警 |
| **lightunethollow_ddma** | 中空卷积 + DDMA 通道注意力（在输入层按 DDMA 体制的 6 个虚拟通道做自注意力，**默认模型**） | 多通道雷达、需更强特征建模 |

### 切换模型

修改 `config.py` 中的 `MODEL_NAME`：

```python
MODEL_NAME = 'lightunethollow_ddma'  # 可选: lightunet / lightunethollow / lightunethollow_ddma
```

或在训练时指定：

```bash
python train.py --model lightunet
```

---

## 🔧 添加新模型

### 步骤 1: 实现模型类

在 `models/` 目录下创建新模型文件，例如 `my_model.py`：

```python
from .base_model import BaseDetector

class MyModel(BaseDetector):
    def __init__(self, **kwargs):
        super().__init__()
        # 定义网络层
        ...

    def forward(self, x):
        # 前向传播
        ...
        return output
```

### 步骤 2: 注册模型

在 `models/__init__.py` 中注册：

```python
from .my_model import MyModel
ModelRegistry.register('mymodel', MyModel)
```

### 步骤 3: 使用新模型

```bash
python train.py --model mymodel
```

---

## ⚙️ 配置说明

主要配置在 `config.py` 中。

### 数据配置

数据集采用**自动发现**：扫描 `TRAINING_ROOT`（默认 `../data/training`）下所有含 `.npz` 的场景目录，按 `TRAIN_VAL_SPLIT_RATIO`（默认 0.85）随机划分训练/验证集（固定随机种子 42）。

```python
TRAINING_ROOT = '../data/training'
TRAIN_VAL_SPLIT_RATIO = 0.85
DATA_FRACTION = 1.0   # 数据使用比例，1.0 为全部
```

### 模型配置

```python
MODEL_NAME = 'lightunethollow_ddma'
MODEL_PARAMS = {
    'in_channels': 1,
    'base_channels': 32,
    'num_classes': 1,
    'dropout': 0.1,
    'ddma_channels': 6,    # DDMA 虚拟通道数
    'ddma_reduction': 2,   # 注意力压缩比
}
```

### 训练配置

```python
BATCH_SIZE = 16
NUM_EPOCHS = 80
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
LR_SCHEDULER = 'cosine'        # 'cosine' / 'step' / 'plateau'
LOSS_TYPE = 'bce_logits'       # BCEWithLogitsLoss
LOSS_WEIGHTS = {'pos_weight': 1.5}   # 正负样本不均衡的正样本权重
```

---

## 📊 训练监控

使用 TensorBoard 查看训练过程：

```bash
tensorboard --logdir logs
```

浏览器打开 `http://localhost:6006`。

---

## 🎨 可视化

### 推理结果可视化

```bash
python inference.py --checkpoint checkpoints/best_model.pth \
                    --input test_sample.npz \
                    --visualize --output result.png
```

生成三栏对比图：输入 RDM、真实检测热图、预测检测热图。

### 与 C++ 算法对比

```bash
python visualize_comparison.py
```

---

## 📈 性能评估

### PR 曲线

```bash
python evaluate_pr_curve.py --checkpoint checkpoints/best_model.pth \
                            --model lightunethollow_ddma \
                            --output outputs/pr_curve.png
```

### 数值指标对比

```bash
python compare_results.py
```

输出每个场景与总体的 IoU、Precision、Recall、F1。

---

## 💡 训练技巧

- **学习率调度**：`LR_SCHEDULER` 支持 `cosine` / `step` / `plateau`。
- **类别不均衡**：通过 `LOSS_WEIGHTS['pos_weight']` 调整正样本权重（默认 1.5，对应约 1:38 的正负比）。
- **显存不足**：减小 `BATCH_SIZE`，或减小模型 `base_channels`。
- **推理速度慢**：使用 GPU（`--device cuda`）。

---

## 🐛 故障排除

### CUDA Out of Memory

```bash
python train.py --batch-size 8
```

### 训练不收敛

- 降低学习率：`--lr 5e-5`
- 检查数据归一化
- 调整 `pos_weight`

---

## 📝 TODO

- [ ] 添加数据增强
- [ ] 支持 ONNX 导出
- [ ] 实时推理 Demo

---

## 📄 许可

内部项目使用。

---

**版本**：v1.0.0
**最后更新**：2026-06-04
