"""
批量推理脚本

用法：
    python batch_inference.py --input ../data/reasoning/inputs --output ../data/reasoning/outputs
"""

import argparse
import os
import sys
from pathlib import Path
from tqdm import tqdm
import torch
import numpy as np
import warnings
warnings.filterwarnings('ignore')  # 忽略matplotlib中文字体警告

from inference import load_model, preprocess_rdm, predict, visualize_result, extract_detections
from config import Config

def main():
    parser = argparse.ArgumentParser(description='批量推理')
    parser.add_argument('--input', default='../data/reasoning/inputs', help='输入目录（包含多个场景）')
    parser.add_argument('--output', default='../data/reasoning/outputs', help='输出目录')
    parser.add_argument('--checkpoint', default='checkpoints/best_model.pth', help='模型checkpoint')
    parser.add_argument('--model', default='lightunethollow', help='模型类型: lightunet 或 lightunethollow')
    parser.add_argument('--threshold', type=float, default=0.5, help='检测阈值')
    parser.add_argument('--sample', type=int, default=None, help='每个场景采样多少帧（None=全部）')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    print("=" * 60)
    print("批量推理")
    print("=" * 60)
    
    # 查找所有场景
    scenes = [d for d in input_dir.iterdir() if d.is_dir()]
    
    if not scenes:
        print(f"❌ 未找到场景目录")
        return
    
    print(f"找到 {len(scenes)} 个场景")
    
    # 处理每个场景
    for scene_idx, scene_dir in enumerate(scenes, 1):
        print(f"\n[{scene_idx}/{len(scenes)}] {scene_dir.name}")
        
        # 查找所有.npz文件
        npz_files = sorted(scene_dir.glob('frame_*.npz'))
        
        if not npz_files:
            print(f"  ⚠️  未找到.npz文件，跳过")
            continue
        
        # 采样
        if args.sample and len(npz_files) > args.sample:
            import random
            npz_files = random.sample(npz_files, args.sample)
            npz_files = sorted(npz_files)
        
        # 创建输出目录
        scene_output_dir = output_dir / scene_dir.name
        scene_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载模型（只加载一次，静默模式）
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 静默加载模型
        import sys
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        model = load_model(args.checkpoint, args.model, device)
        sys.stdout = old_stdout
        
        # 推理每一帧
        success = 0
        failed = 0
        
        pbar = tqdm(total=len(npz_files), desc=f"  {scene_dir.name}", unit='帧', 
                    bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]',
                    leave=True, position=0, file=sys.stdout)
        
        for npz_file in npz_files:
            output_file = scene_output_dir / f"{npz_file.stem}.npy"
            
            # 跳过已存在的
            if output_file.exists():
                success += 1
                pbar.update(1)
                continue
            
            try:
                # 加载数据
                data = np.load(npz_file)
                rdm = data['rdm']
                
                # 预处理
                rdm_tensor = preprocess_rdm(rdm)
                
                # 推理
                heatmap_pred = predict(model, rdm_tensor, device)
                
                # 只保存预测热图
                np.save(str(output_file), heatmap_pred)
                
                success += 1
                pbar.update(1)
                
            except Exception as e:
                failed += 1
                pbar.update(1)
        
        pbar.close()
        print(f"  完成: {success}/{len(npz_files)}")
    
    print("\n" + "=" * 60)
    print("✅ 批量推理完成")
    print("=" * 60)

if __name__ == '__main__':
    main()

