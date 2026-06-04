"""
原始点标签 vs 高斯软标签 对比可视化

用法:
    python visualize_label_comparison.py --scene 20250828_145502【高速】
    python visualize_label_comparison.py --scene 20250828_142701 --frame 6617
    python visualize_label_comparison.py --scene 20250828_145502【高速】 --save  # 保存图片
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# RDM 参数
RDM_DOPPLER_BINS = 384
RDM_RANGE_BINS = 192


def find_detlist_csv(results_dir):
    """查找 detList CSV 文件"""
    search_dirs = [
        results_dir / 'Debuginfo' / 'tracking',
        results_dir / 'tracking',
    ]
    
    for search_dir in search_dirs:
        if search_dir.exists():
            for f in search_dir.iterdir():
                if f.is_file() and 'detList' in f.name and f.suffix.lower() == '.csv':
                    return f
    return None


def load_detections_from_csv(detection_csv):
    """
    从 CSV 加载原始检测点
    
    返回: {frame_id: [(doppler_idx, range_idx), ...]}
    """
    if not detection_csv or not detection_csv.exists():
        print(f"  ⚠️ 检测点文件不存在: {detection_csv}")
        return {}
    
    try:
        df = pd.read_csv(detection_csv, encoding='gbk', on_bad_lines='skip', engine='python')
        df.columns = df.columns.str.strip()
        
        # 识别列名
        frame_col = None
        range_col = None
        doppler_col = None
        waveform_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if col_lower == 'frameid':
                frame_col = col
            elif col_lower == 'range_idx':
                range_col = col
            elif col_lower == 'doppler_idx':
                doppler_col = col
            elif col_lower == 'waveformid':
                waveform_col = col
        
        if not (frame_col and range_col and doppler_col):
            print(f"  ❌ 无法识别必要的CSV列")
            return {}
        
        # 向前填充帧ID
        if df[frame_col].isna().sum() > 0:
            df[frame_col] = df[frame_col].ffill()
        
        # 只取 LRR (WaveFormID=0)
        if waveform_col:
            df = df[df[waveform_col] == 0]
        
        # 提取检测点
        detections_by_frame = {}
        for _, row in df.iterrows():
            try:
                if pd.isna(row[frame_col]) or pd.isna(row[range_col]) or pd.isna(row[doppler_col]):
                    continue
                
                frame_id = int(row[frame_col])
                range_idx = int(row[range_col])
                doppler_idx = int(row[doppler_col])
                
                if 0 <= range_idx < RDM_RANGE_BINS and 0 <= doppler_idx < RDM_DOPPLER_BINS:
                    if frame_id not in detections_by_frame:
                        detections_by_frame[frame_id] = []
                    detections_by_frame[frame_id].append((doppler_idx, range_idx))
            except (ValueError, TypeError):
                continue
        
        print(f"  ✓ 加载检测点: {sum(len(v) for v in detections_by_frame.values())} 个, 覆盖 {len(detections_by_frame)} 帧")
        return detections_by_frame
        
    except Exception as e:
        print(f"  ❌ 加载检测点失败: {e}")
        return {}


def create_hard_label(detections, expand_size=1):
    """
    从检测点创建硬标签（点标签）
    
    Args:
        detections: [(doppler_idx, range_idx), ...]
        expand_size: 扩展大小（1表示单点，3表示3x3方块让点更可见）
    
    Returns:
        hard_label: (384, 192) 硬标签
    """
    hard_label = np.zeros((RDM_DOPPLER_BINS, RDM_RANGE_BINS), dtype=np.float32)
    
    for doppler_idx, range_idx in detections:
        # 稍微扩展一点让点更可见
        for d in range(-expand_size//2, expand_size//2 + 1):
            for r in range(-expand_size//2, expand_size//2 + 1):
                di = doppler_idx + d
                ri = range_idx + r
                if 0 <= di < RDM_DOPPLER_BINS and 0 <= ri < RDM_RANGE_BINS:
                    hard_label[di, ri] = 1.0
    
    return hard_label


def visualize_comparison(hard_label, soft_label, title_prefix="", save_path=None):
    """
    可视化对比：硬标签 vs 软标签
    
    风格参考用户提供的图片（右上角两张热力图）
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 左图：原始点标签（硬标签）
    ax1 = axes[0]
    im1 = ax1.imshow(hard_label, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
    ax1.set_title('原始点标签（硬标签）', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # 右图：高斯软标签
    ax2 = axes[1]
    im2 = ax2.imshow(soft_label, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
    ax2.set_title('高斯软标签', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # 添加统计信息
    hard_points = (hard_label > 0.5).sum()
    soft_points = (soft_label > 0.5).sum()
    soft_expanded = (soft_label > 0.01).sum()
    
    fig.suptitle(f'{title_prefix}\n硬标签点数: {hard_points} | 软标签核心(>0.5): {soft_points} | 软标签扩散(>0.01): {soft_expanded}', 
                 fontsize=12, y=0.98)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"  ✓ 已保存: {save_path}")
        plt.close()
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='原始点标签 vs 高斯软标签 对比可视化')
    parser.add_argument('--scene', required=True, help='场景名称（data/training下的子目录名）')
    parser.add_argument('--frame', type=int, default=None, help='指定帧ID（不指定则随机选择一帧）')
    parser.add_argument('--num-samples', type=int, default=1, help='显示/保存的样本数量')
    parser.add_argument('--save', action='store_true', help='保存图片而不是显示')
    parser.add_argument('--output-dir', default='./outputs/label_comparison', help='保存图片的目录')
    parser.add_argument('--expand', type=int, default=3, help='硬标签点扩展大小（让点更可见）')
    
    args = parser.parse_args()
    
    # 路径设置
    training_dir = Path('../data/training') / args.scene
    results_dir = Path('../data/results') / args.scene
    
    print("=" * 60)
    print("原始点标签 vs 高斯软标签 对比")
    print("=" * 60)
    print(f"场景: {args.scene}")
    
    # 检查目录
    if not training_dir.exists():
        print(f"❌ 训练数据目录不存在: {training_dir}")
        return
    
    if not results_dir.exists():
        print(f"❌ 结果目录不存在: {results_dir}")
        return
    
    # 加载原始检测点
    detlist_csv = find_detlist_csv(results_dir)
    if detlist_csv is None:
        print(f"❌ 未找到 detList CSV 文件")
        return
    
    print(f"  📁 检测点文件: {detlist_csv.name}")
    detections_by_frame = load_detections_from_csv(detlist_csv)
    
    if not detections_by_frame:
        print("❌ 未加载到任何检测点")
        return
    
    # 获取训练数据文件列表
    npz_files = sorted(training_dir.glob('frame_*.npz'))
    print(f"  📁 训练数据: {len(npz_files)} 帧")
    
    # 筛选有效帧（同时有检测点和训练数据）
    valid_files = []
    for npz_file in npz_files:
        data = np.load(npz_file)
        frame_id = int(data['frame_id']) if 'frame_id' in data else int(npz_file.stem.split('_')[1])
        if frame_id in detections_by_frame and len(detections_by_frame[frame_id]) > 0:
            valid_files.append((npz_file, frame_id))
    
    print(f"  ✓ 有效帧（有检测点）: {len(valid_files)} 帧")
    
    if not valid_files:
        print("❌ 没有找到同时有检测点和训练数据的帧")
        return
    
    # 选择要显示的帧
    if args.frame is not None:
        # 指定帧
        selected = [(f, fid) for f, fid in valid_files if fid == args.frame]
        if not selected:
            print(f"❌ 未找到帧 {args.frame}")
            return
    else:
        # 随机选择
        import random
        random.seed(42)
        selected = random.sample(valid_files, min(args.num_samples, len(valid_files)))
    
    # 创建输出目录
    if args.save:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成对比图
    print(f"\n生成对比图...")
    for npz_file, frame_id in selected:
        # 加载软标签
        data = np.load(npz_file)
        soft_label = data['heatmap']
        
        # 从原始检测点生成硬标签
        detections = detections_by_frame[frame_id]
        hard_label = create_hard_label(detections, expand_size=args.expand)
        
        title_prefix = f"场景: {args.scene} | 帧: {frame_id} | 检测点数: {len(detections)}"
        
        if args.save:
            save_path = output_dir / f"{args.scene}_frame_{frame_id:06d}_comparison.png"
            visualize_comparison(hard_label, soft_label, title_prefix, save_path)
        else:
            visualize_comparison(hard_label, soft_label, title_prefix)
    
    print("\n✅ 完成")


if __name__ == '__main__':
    main()

