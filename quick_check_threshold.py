"""
快速检查统一阈值后的效果
"""
import numpy as np
from pathlib import Path

pred_path = Path('../data/reasoning/outputs/20250828_142701/frame_000067.npy')
label_path = Path('../data/reasoning/inputs/20250828_142701/frame_000067.npz')

if pred_path.exists() and label_path.exists():
    pred = np.load(str(pred_path))
    data = np.load(str(label_path))
    label = data['heatmap']
    
    print("=" * 70)
    print("统一阈值后的对比效果")
    print("=" * 70)
    
    # 使用统一阈值0.1
    THRESHOLD = 0.1
    
    pred_binary = (pred > THRESHOLD).astype(float)
    label_binary = (label > THRESHOLD).astype(float)
    
    # 计算指标
    match = np.logical_and(pred_binary, label_binary)
    fp = np.logical_and(~label_binary.astype(bool), pred_binary)
    fn = np.logical_and(label_binary, ~pred_binary.astype(bool))
    
    tp = match.sum()
    total_fp = fp.sum()
    total_fn = fn.sum()
    
    precision = tp / (tp + total_fp + 1e-8)
    recall = tp / (tp + total_fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    print(f"\n【使用统一阈值 {THRESHOLD}】")
    print(f"  标签像素数: {label_binary.sum():.0f}")
    print(f"  预测像素数: {pred_binary.sum():.0f}")
    print(f"  匹配像素数: {tp:.0f} (绿色)")
    print(f"  误检像素数: {total_fp:.0f} (蓝色)")
    print(f"  漏检像素数: {total_fn:.0f} (红色)")
    print()
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1-Score:  {f1:.3f}")
    
    # 对比之前的不一致阈值
    print("\n" + "=" * 70)
    print("【对比：之前使用不一致阈值】")
    print("=" * 70)
    
    label_binary_old = (label > 0.5).astype(float)
    pred_binary_old = (pred > 0.1).astype(float)
    
    match_old = np.logical_and(pred_binary_old, label_binary_old)
    fp_old = np.logical_and(~label_binary_old.astype(bool), pred_binary_old)
    fn_old = np.logical_and(label_binary_old, ~pred_binary_old.astype(bool))
    
    tp_old = match_old.sum()
    total_fp_old = fp_old.sum()
    total_fn_old = fn_old.sum()
    
    precision_old = tp_old / (tp_old + total_fp_old + 1e-8)
    recall_old = tp_old / (tp_old + total_fn_old + 1e-8)
    f1_old = 2 * precision_old * recall_old / (precision_old + recall_old + 1e-8)
    
    print(f"  标签像素数: {label_binary_old.sum():.0f} (阈值0.5)")
    print(f"  预测像素数: {pred_binary_old.sum():.0f} (阈值0.1)")
    print(f"  匹配像素数: {tp_old:.0f}")
    print(f"  误检像素数: {total_fp_old:.0f} ← 不公平地高估")
    print(f"  漏检像素数: {total_fn_old:.0f}")
    print()
    print(f"  Precision: {precision_old:.3f} ← 之前显示的")
    print(f"  Recall:    {recall_old:.3f}")
    print(f"  F1-Score:  {f1_old:.3f}")
    
    # 改善程度
    print("\n" + "=" * 70)
    print("【改善效果】")
    print("=" * 70)
    print(f"  Precision: {precision_old:.3f} → {precision:.3f} (提升 {(precision-precision_old)/precision_old*100:+.1f}%)")
    print(f"  Recall:    {recall_old:.3f} → {recall:.3f} (提升 {(recall-recall_old)/recall_old*100:+.1f}%)")
    print(f"  F1-Score:  {f1_old:.3f} → {f1:.3f} (提升 {(f1-f1_old)/f1_old*100:+.1f}%)")
    print()
    print("✅ 统一阈值后，指标更加公平和准确！")
    
else:
    print(f"文件不存在")

