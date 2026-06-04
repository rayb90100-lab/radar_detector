"""
实时可视化对比：C++标签 vs 神经网络预测

用法：
    python visualize_comparison.py
    
交互：
    - 空格:  播放/暂停
    - a:     上一帧
    - s:     下一帧
    - z:     上一个场景
    - x:     下一个场景
    - q:     退出
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time

class VisualizationController:
    """可视化控制器"""
    
    def __init__(self, inputs_base, outputs_base):
        self.inputs_base = Path(inputs_base)
        self.outputs_base = Path(outputs_base)
        
        # 查找所有场景
        self.scenes = sorted([d for d in self.inputs_base.iterdir() if d.is_dir()])
        self.scene_idx = 0
        self.frame_idx = 0
        self.frames = []  # 当前场景的帧列表
        
        # 状态
        self.auto_play = False
        self.should_quit = False
        
        # 加载第一个场景
        if self.scenes:
            self._load_scene(0)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 创建图形
        self.fig = None
        self.im_rdm = None
        self.im_gt = None
        self.im_pred = None
        self.im_diff = None
        self.ax_rdm = None
        self.ax_gt = None
        self.ax_pred = None
        self.ax_diff = None
        
        # 阈值
        self.threshold = 0.5
        
        # 按键状态
        self.last_key = None
    
    def _load_scene(self, scene_idx):
        """加载指定场景"""
        if 0 <= scene_idx < len(self.scenes):
            self.scene_idx = scene_idx
            scene_dir = self.scenes[scene_idx]
            inputs_path = self.inputs_base / scene_dir.name
            outputs_path = self.outputs_base / scene_dir.name
            
            # 查找有效帧（同时存在标签和预测的帧）
            self.frames = []
            npz_files = sorted(inputs_path.glob('frame_*.npz'))
            
            for npz_file in npz_files:
                npy_file = outputs_path / f"{npz_file.stem}.npy"
                if npy_file.exists():
                    # 检查标签是否有效
                    data = np.load(npz_file)
                    if data['heatmap'].max() > 0:
                        self.frames.append({
                            'npz': npz_file,
                            'npy': npy_file
                        })
            
            self.frame_idx = 0
            return True
        return False
    
    def _load_frame(self, frame_idx):
        """加载指定帧的数据"""
        if 0 <= frame_idx < len(self.frames):
            self.frame_idx = frame_idx
            frame = self.frames[frame_idx]
            
            data = np.load(frame['npz'])
            rdm = data['rdm']
            gt_heatmap = data['heatmap']
            pred_heatmap = np.load(frame['npy'])
            
            return rdm, gt_heatmap, pred_heatmap, frame['npz'].stem
        return None, None, None, None
    
    def _compute_metrics(self, gt_heatmap, pred_heatmap):
        """计算指标"""
        gt_binary = (gt_heatmap > self.threshold).astype(float)
        pred_binary = (pred_heatmap > self.threshold).astype(float)
        
        # 差异图
        diff_img = np.zeros((*gt_binary.shape, 3))
        match = np.logical_and(gt_binary, pred_binary)
        diff_img[match, 1] = 1.0  # 绿色：匹配
        fn = np.logical_and(gt_binary, ~pred_binary.astype(bool))
        diff_img[fn, 0] = 1.0  # 红色：漏检
        fp = np.logical_and(~gt_binary.astype(bool), pred_binary)
        diff_img[fp, 2] = 1.0  # 蓝色：误检
        
        # 指标
        tp = match.sum()
        total_fp = fp.sum()
        total_fn = fn.sum()
        precision = tp / (tp + total_fp + 1e-8)
        recall = tp / (tp + total_fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        
        return diff_img, precision, recall, f1
    
    def _on_key(self, event):
        """按键事件处理"""
        self.last_key = event.key
    
    def _create_figure(self):
        """创建图形"""
        plt.ion()
        self.fig = plt.figure(figsize=(16, 6))
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)
        
        gs = GridSpec(2, 3, figure=self.fig, hspace=0.3, wspace=0.3)
        
        self.ax_rdm = self.fig.add_subplot(gs[:, 0])
        self.ax_gt = self.fig.add_subplot(gs[0, 1])
        self.ax_pred = self.fig.add_subplot(gs[0, 2])
        self.ax_diff = self.fig.add_subplot(gs[1, 1:])
        
        for ax in [self.ax_rdm, self.ax_gt, self.ax_pred, self.ax_diff]:
            ax.axis('off')
    
    def _update_display(self, rdm, gt_heatmap, pred_heatmap, frame_name):
        """更新显示"""
        diff_img, precision, recall, f1 = self._compute_metrics(gt_heatmap, pred_heatmap)
        
        if self.im_rdm is None:
            # 第一次：创建图像对象
            self.im_rdm = self.ax_rdm.imshow(rdm, aspect='auto', cmap='jet', origin='lower')
            self.ax_rdm.set_title('RDM (输入)', fontsize=12, fontweight='bold')
            
            self.im_gt = self.ax_gt.imshow(gt_heatmap, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
            self.ax_gt.set_title('C++算法标签', fontsize=12, fontweight='bold')
            
            self.im_pred = self.ax_pred.imshow(pred_heatmap, aspect='auto', cmap='hot', origin='lower', vmin=0, vmax=1)
            self.ax_pred.set_title('神经网络预测', fontsize=12, fontweight='bold')
            
            self.im_diff = self.ax_diff.imshow(diff_img, aspect='auto', origin='lower')
        else:
            # 更新数据
            self.im_rdm.set_data(rdm)
            self.im_rdm.set_clim(vmin=rdm.min(), vmax=rdm.max())
            self.im_gt.set_data(gt_heatmap)
            self.im_pred.set_data(pred_heatmap)
            self.im_diff.set_data(diff_img)
        
        # 更新标题
        self.ax_diff.set_title(f'差异图 | Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}', 
                               fontsize=12, fontweight='bold')
        
        mode_str = "[▶ 播放中]" if self.auto_play else "[⏸ 暂停]"
        scene_name = self.scenes[self.scene_idx].name
        self.fig.suptitle(
            f'{mode_str} 场景: {self.scene_idx+1}/{len(self.scenes)} {scene_name} | '
            f'帧: {self.frame_idx+1}/{len(self.frames)} | {frame_name}\n'
            f'[空格]播放/暂停 [a/s]上/下一帧 [z/x]上/下一场景 [q]退出',
            fontsize=12, fontweight='bold'
        )
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
        return precision, recall, f1
    
    def run(self):
        """运行可视化"""
        if not self.scenes:
            print("❌ 未找到场景")
            return
        
        if not self.frames:
            print("❌ 当前场景无有效帧")
            return
        
        print("=" * 80)
        print("实时可视化对比: C++标签 vs 神经网络预测")
        print("=" * 80)
        print("操作说明:")
        print("  空格:  播放/暂停")
        print("  a:     上一帧")
        print("  s:     下一帧")
        print("  z:     上一个场景")
        print("  x:     下一个场景")
        print("  q:     退出")
        print("=" * 80)
        print(f"找到 {len(self.scenes)} 个场景\n")
        
        self._create_figure()
        
        frame_interval = 1.0 / 20.0  # 20帧/秒
        
        while not self.should_quit:
            # 加载并显示当前帧
            rdm, gt_heatmap, pred_heatmap, frame_name = self._load_frame(self.frame_idx)
            
            if rdm is None:
                # 没有有效帧，尝试下一个场景
                if self.scene_idx < len(self.scenes) - 1:
                    self._load_scene(self.scene_idx + 1)
                    continue
                else:
                    break
            
            precision, recall, f1 = self._update_display(rdm, gt_heatmap, pred_heatmap, frame_name)
            
            # 打印状态
            scene_name = self.scenes[self.scene_idx].name
            mode_str = "▶ 播放" if self.auto_play else "⏸ 暂停"
            print(f"\r[{mode_str}] 场景 {self.scene_idx+1}/{len(self.scenes)} | "
                  f"帧 {self.frame_idx+1}/{len(self.frames)} | "
                  f"P: {precision:.3f} R: {recall:.3f} F1: {f1:.3f}", end='', flush=True)
            
            # 等待并处理按键
            self.last_key = None
            
            if self.auto_play:
                # 自动播放模式
                plt.pause(frame_interval)
                
                # 检查按键
                if self.last_key == ' ':
                    self.auto_play = False
                    print(f"\n→ 暂停")
                elif self.last_key == 'q':
                    self.should_quit = True
                elif self.last_key == 'z':
                    if self.scene_idx > 0:
                        self._load_scene(self.scene_idx - 1)
                        print(f"\n→ 上一场景: {self.scenes[self.scene_idx].name}")
                elif self.last_key == 'x':
                    if self.scene_idx < len(self.scenes) - 1:
                        self._load_scene(self.scene_idx + 1)
                        print(f"\n→ 下一场景: {self.scenes[self.scene_idx].name}")
                else:
                    # 自动前进
                    if self.frame_idx < len(self.frames) - 1:
                        self.frame_idx += 1
                    elif self.scene_idx < len(self.scenes) - 1:
                        self._load_scene(self.scene_idx + 1)
                        print(f"\n→ 自动切换到下一场景: {self.scenes[self.scene_idx].name}")
                    else:
                        self.auto_play = False
                        print(f"\n→ 已到最后")
            else:
                # 暂停模式：等待按键
                while self.last_key is None:
                    plt.pause(0.05)
                    if not plt.fignum_exists(self.fig.number):
                        self.should_quit = True
                        break
                
                if self.last_key == ' ':
                    self.auto_play = True
                    print(f"\n→ 开始播放")
                elif self.last_key == 'a':
                    if self.frame_idx > 0:
                        self.frame_idx -= 1
                elif self.last_key == 's':
                    if self.frame_idx < len(self.frames) - 1:
                        self.frame_idx += 1
                elif self.last_key == 'z':
                    if self.scene_idx > 0:
                        self._load_scene(self.scene_idx - 1)
                        print(f"\n→ 上一场景: {self.scenes[self.scene_idx].name}")
                elif self.last_key == 'x':
                    if self.scene_idx < len(self.scenes) - 1:
                        self._load_scene(self.scene_idx + 1)
                        print(f"\n→ 下一场景: {self.scenes[self.scene_idx].name}")
                elif self.last_key == 'q':
                    self.should_quit = True
            
            # 检查窗口是否关闭
            if not plt.fignum_exists(self.fig.number):
                self.should_quit = True
        
        print("\n\n👋 退出可视化")
        if self.fig is not None:
            plt.close(self.fig)

def main():
    inputs_base = Path('../data/reasoning/inputs')
    outputs_base = Path('../data/reasoning/outputs')
    
    controller = VisualizationController(inputs_base, outputs_base)
    controller.run()
    
    print("✅ 可视化完成")

if __name__ == '__main__':
    main()
