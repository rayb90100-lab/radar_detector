# 快速入门 - 10分钟上手

## ✅ 前置条件

1. 已完成数据提取（`rdm_label_extractor`）
2. 安装PyTorch

```bash
pip install torch torchvision tqdm tensorboard
```

---

## 🚀 3步开始训练

### 步骤1: 检查数据

确保训练数据已准备好：

```bash
ls ../data/training/
# 应该看到多个场景目录，每个目录包含 frame_*.npz 文件
```

### 步骤2: 配置训练参数（可选）

数据集自动发现：会扫描 `TRAINING_ROOT`（默认 `../data/training`）下所有含 `.npz` 的场景，
按 `TRAIN_VAL_SPLIT_RATIO`（默认 0.85）自动划分训练/验证集，一般无需手动列目录。

如需调整，编辑 `config.py`：

```python
TRAINING_ROOT = '../data/training'
TRAIN_VAL_SPLIT_RATIO = 0.85   # 85% 训练，15% 验证
DATA_FRACTION = 1.0            # 数据使用比例，1.0 为全部
```

### 步骤3: 开始训练

```bash
cd radar_detector
python train.py
```

**就这么简单！** 🎉

---

## 📊 监控训练

### 实时查看

打开另一个终端：

```bash
cd radar_detector
tensorboard --logdir logs
```

浏览器访问: `http://localhost:6006`

---

## 🎯 使用训练好的模型

### 推理单个样本

```bash
python inference.py \
    --checkpoint checkpoints/best_model.pth \
    --input ../data/training/scene_01/frame_000001.npz \
    --visualize
```

### 查看结果

生成的图片会显示：
- 输入RDM
- 真实检测
- 预测检测

---

## ⚙️ 常用命令参数

### 训练

```bash
# 快速测试（小epoch）
python train.py --epochs 5

# 大batch（需要好GPU）
python train.py --batch-size 32

# 小batch（节省内存）
python train.py --batch-size 4

# 低学习率
python train.py --lr 0.0001

# CPU训练（慢）
python train.py --device cpu
```

### 推理

```bash
# 不可视化（只看检测点）
python inference.py --checkpoint checkpoints/best_model.pth --input data.npz

# 可视化并保存
python inference.py --checkpoint checkpoints/best_model.pth --input data.npz --visualize --output result.png

# 调整检测阈值
python inference.py --checkpoint checkpoints/best_model.pth --input data.npz --threshold 0.7
```

---

## 🔥 高级：切换模型

### 当前支持

- `lightunet` - 轻量级 U-Net
- `lightunethollow` - 中空卷积 U-Net（抑制强目标周围虚警）
- `lightunethollow_ddma` - 中空卷积 + DDMA 通道注意力（默认）

修改 `config.py`:

```python
MODEL_NAME = 'lightunethollow_ddma'  # 或 lightunet / lightunethollow
```

---

## 💡 预期效果

### 训练输出示例

```
Epoch 0/49
  Train Loss: 0.0234
  Val Loss:   0.0198
  ✓ 新的最佳模型!

Epoch 1/49
  Train Loss: 0.0156
  Val Loss:   0.0142
  ✓ 新的最佳模型!
```

### 推理输出示例

```
✓ 已加载模型: checkpoints/best_model.pth
  Epoch: 49
  Val Loss: 0.0089

✓ 已加载: test_sample.npz
  RDM形状: (384, 192)
  真实检测点数: 87

进行推理...
预测检测点数: 92

前5个检测点:
  1. Doppler=192, Range=45, Confidence=0.987
  2. Doppler=180, Range=67, Confidence=0.945
  ...
```

---

## ❓ 常见问题

### Q: 训练很慢？
A: 
- 使用GPU: `--device cuda`
- 减小batch: `--batch-size 4`
- 减少数据: 只用1-2个场景测试

### Q: 内存不足？
A: 
- 减小batch: `--batch-size 2`
- 减少workers: 在 `config.py` 设置 `NUM_WORKERS=0`

### Q: 效果不好？
A:
- 训练更多epoch: `--epochs 100`
- 增加训练数据: 在 `TRAIN_DATA_DIRS` 添加更多场景
- 尝试组合损失: `config.py` 设置 `LOSS_TYPE='combined'`

---

## 🎓 下一步

1. 阅读完整 [README.md](README.md)
2. 了解如何添加新模型
3. 实现数据增强
4. 导出ONNX用于部署

---

**现在开始训练吧！** 🚀

