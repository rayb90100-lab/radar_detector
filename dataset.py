#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雷达跟踪数据集加载器
支持时序数据加载和数据增强
"""

import numpy as np
import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging


class RadarTrackingDataset(Dataset):
    """
    雷达跟踪数据集
    
    数据格式:
        - detections/frame_XXXXXX.npy: (N, 10) 点云特征
        - tracks.json: 航迹标签
        - associations.json: 关联标签
        - metadata.json: 元数据
    """
    
    def __init__(
        self,
        data_root: str,
        seq_length: int = 16,
        mode: str = 'train',
        augment: bool = True,
        max_points: int = 256,
        max_tracks: int = 200,
        train_val_split: float = 0.8,
        split_seed: int = 42,
        **kwargs  # 接受额外参数
    ):
        """
        Args:
            data_root: 数据根目录
            seq_length: 时序窗口长度（帧）
            mode: 'train', 'val', 'test'
            augment: 是否数据增强
            max_points: 每帧最大点数
            max_tracks: 最大航迹数
            train_val_split: 训练集比例（0-1）
            split_seed: 划分随机种子
        """
        super().__init__()
        
        self.data_root = Path(data_root)
        self.seq_length = seq_length
        self.mode = mode
        self.augment = augment and (mode == 'train')
        self.max_points = max_points
        self.max_tracks = max_tracks
        self.train_val_split = train_val_split
        self.split_seed = split_seed
        
        # 归一化参数（根据雷达数据的典型范围）
        self.normalization = {
            # 位置: 雷达范围通常是200m内
            'position_scale': 100.0,  # x, y 除以100
            # 速度: 通常在 -50 到 50 m/s
            'velocity_scale': 20.0,   # vx, vy 除以20
            # 加速度: 通常在 -10 到 10 m/s^2
            'accel_scale': 5.0,       # ax, ay 除以5
            # RCS: 通常在 -20 到 40 dBsm
            'rcs_scale': 30.0,        # 除以30
            # 几何属性
            'length_scale': 10.0,     # 长度除以10
            'width_scale': 5.0,       # 宽度除以5
            # 角度已经是弧度，范围[-π, π]
        }
        
        # 扫描所有场景并按mode过滤
        self.scenes = self._scan_and_split_scenes()
        
        # 构建序列索引
        self.sequences = self._build_sequences()
        
        logging.info(f"Loaded {len(self.scenes)} scenes, {len(self.sequences)} sequences for {mode}")
    
    def _scan_and_split_scenes(self) -> List[Path]:
        """
        扫描所有有效场景并按train/val划分
        
        重要：确保同一场景只出现在train或val中，不会同时出现！
        """
        import random
        
        all_scenes = []
        
        for scene_dir in sorted(self.data_root.iterdir()):
            if not scene_dir.is_dir():
                continue
            
            # 检查必要文件
            if (scene_dir / "detections").exists() and \
               (scene_dir / "tracks.json").exists() and \
               (scene_dir / "metadata.json").exists():
                all_scenes.append(scene_dir)
        
        if len(all_scenes) == 0:
            return []
        
        # 按场景名排序（确保可重复）
        all_scenes = sorted(all_scenes, key=lambda x: x.name)
        
        # 划分train/val（按场景）
        random.seed(self.split_seed)
        indices = list(range(len(all_scenes)))
        random.shuffle(indices)
        
        split_idx = int(len(all_scenes) * self.train_val_split)
        
        if self.mode == 'train':
            selected_indices = indices[:split_idx]
        elif self.mode == 'val':
            selected_indices = indices[split_idx:]
        else:  # test
            selected_indices = indices  # 使用所有场景
        
        scenes = [all_scenes[i] for i in sorted(selected_indices)]
        
        logging.info(f"{self.mode.upper()}: 使用 {len(scenes)}/{len(all_scenes)} 个场景")
        
        return scenes
    
    def _build_sequences(self) -> List[Dict]:
        """
        构建时序序列索引
        
        每个序列包含seq_length帧连续数据
        """
        sequences = []
        
        for scene_dir in self.scenes:
            # 读取元数据
            with open(scene_dir / "metadata.json", 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            frame_ids = sorted(metadata['frame_ids'])
            
            # 滑动窗口构建序列
            for i in range(len(frame_ids) - self.seq_length + 1):
                seq_frames = frame_ids[i:i + self.seq_length]
                
                sequences.append({
                    'scene_dir': scene_dir,
                    'scene_name': scene_dir.name,
                    'frame_ids': seq_frames
                })
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        返回一个时序序列的数据（DETR格式）
        
        Returns:
            {
                # 输入数据（固定形状）
                'detections': (T, N, 10) 点云序列,
                'det_mask': (T, N) 点云有效性mask,
                
                # 真值数据（DETR格式：list of dicts）
                'targets': [  # list of T frames
                    {  # frame 0
                        'labels': (K0,) 类别标签,
                        'states': (K0, 6) 状态向量,
                        'covariances': (K0, 6, 6) 协方差矩阵,
                        'track_ids': (K0,) 航迹ID,
                        'kinematic': (K0,) 运动状态,
                        'status': (K0,) 航迹状态,
                        'geometry': (K0, 4) 几何属性
                    },
                    ...  # frames 1 to T-1
                ],
                
                # 元数据
                'scene_name': str,
                'frame_ids': List[int]
            }
        """
        seq_info = self.sequences[idx]
        scene_dir = seq_info['scene_dir']
        frame_ids = seq_info['frame_ids']
        
        # 加载数据
        points_seq, points_mask = self._load_points_sequence(scene_dir, frame_ids)
        tracks_data = self._load_tracks_data(scene_dir, frame_ids)
        
        # 数据增强
        if self.augment:
            points_seq, tracks_data = self._augment(points_seq, tracks_data)
        
        # ===== 归一化处理 =====
        points_seq = self._normalize_points(points_seq)
        tracks_data['states'] = self._normalize_states(tracks_data['states'])
        tracks_data['covariances'] = self._normalize_covariances(tracks_data['covariances'])
        tracks_data['geometry'] = self._normalize_geometry(tracks_data['geometry'])
        
        # ===== 转换为DETR格式 =====
        # 输入：固定形状的点云
        detections = torch.from_numpy(points_seq).float()  # (T, N, 10)
        det_mask = torch.from_numpy(points_mask).bool()    # (T, N)
        
        # 真值：每帧独立的list of dicts格式
        targets = []
        T = len(frame_ids)
        
        for t in range(T):
            # 获取当前帧的有效目标
            valid_mask = tracks_data['mask'][t]  # (M,)
            valid_indices = np.where(valid_mask)[0]
            
            if len(valid_indices) > 0:
                # 提取有效目标的数据
                frame_target = {
                    'labels': torch.from_numpy(tracks_data['kinematic'][t, valid_indices]).long(),
                    'states': torch.from_numpy(tracks_data['states'][t, valid_indices]).float(),
                    'covariances': torch.from_numpy(tracks_data['covariances'][t, valid_indices]).float(),
                    'track_ids': torch.from_numpy(tracks_data['track_ids'][t, valid_indices]).long(),
                    'kinematic': torch.from_numpy(tracks_data['kinematic'][t, valid_indices]).long(),
                    'status': torch.from_numpy(tracks_data['status'][t, valid_indices]).long(),
                    'geometry': torch.from_numpy(tracks_data['geometry'][t, valid_indices]).float()
                }
            else:
                # 当前帧没有目标，返回空tensor
                frame_target = {
                    'labels': torch.empty(0, dtype=torch.long),
                    'states': torch.empty(0, 6, dtype=torch.float32),
                    'covariances': torch.empty(0, 6, 6, dtype=torch.float32),
                    'track_ids': torch.empty(0, dtype=torch.long),
                    'kinematic': torch.empty(0, dtype=torch.long),
                    'status': torch.empty(0, dtype=torch.long),
                    'geometry': torch.empty(0, 4, dtype=torch.float32)
                }
            
            targets.append(frame_target)
        
        data = {
            'detections': detections,
            'det_mask': det_mask,
            'targets': targets,
            'scene_name': seq_info['scene_name'],
            'frame_ids': frame_ids
        }
        
        return data
    
    def _load_points_sequence(self, scene_dir: Path, frame_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载点云序列
        
        Returns:
            points: (T, max_points, 10)
            mask: (T, max_points) bool
        """
        T = len(frame_ids)
        points_seq = np.zeros((T, self.max_points, 10), dtype=np.float32)
        mask = np.zeros((T, self.max_points), dtype=bool)
        
        det_dir = scene_dir / "detections"
        
        for t, frame_id in enumerate(frame_ids):
            frame_file = det_dir / f"frame_{frame_id:06d}.npy"
            
            if frame_file.exists():
                points = np.load(frame_file)  # (N, 10)
                N = min(len(points), self.max_points)
                
                points_seq[t, :N] = points[:N]
                mask[t, :N] = True
        
        return points_seq, mask
    
    def _load_tracks_data(self, scene_dir: Path, frame_ids: List[int]) -> Dict[str, np.ndarray]:
        """
        加载航迹数据
        
        Returns:
            {
                'states': (T, max_tracks, 6),
                'mask': (T, max_tracks),
                'track_ids': (T, max_tracks),
                'covariances': (T, max_tracks, 6, 6),
                'kinematic': (T, max_tracks),
                'status': (T, max_tracks),
                'geometry': (T, max_tracks, 4)
            }
        """
        T = len(frame_ids)
        M = self.max_tracks
        
        # 初始化
        states = np.zeros((T, M, 6), dtype=np.float32)
        mask = np.zeros((T, M), dtype=bool)
        track_ids = np.zeros((T, M), dtype=np.int32)
        covariances = np.zeros((T, M, 6, 6), dtype=np.float32)
        kinematic = np.zeros((T, M), dtype=np.int32)
        status = np.zeros((T, M), dtype=np.int32)
        geometry = np.zeros((T, M, 4), dtype=np.float32)
        
        # 加载tracks.json
        with open(scene_dir / "tracks.json", 'r', encoding='utf-8') as f:
            tracks_json = json.load(f)
        
        # 按帧组织数据
        frame_to_tracks = {}
        for track_id_str, track_frames in tracks_json.items():
            track_id = int(track_id_str)
            
            for frame_data in track_frames:
                frame_id = frame_data['frame_id']
                
                if frame_id not in frame_to_tracks:
                    frame_to_tracks[frame_id] = []
                
                frame_to_tracks[frame_id].append({
                    'track_id': track_id,
                    'state_6d': np.array(frame_data['state_6d'], dtype=np.float32),
                    'covariance_6x6': np.array(frame_data['covariance_6x6'], dtype=np.float32),
                    'kinematic_state': self._encode_kinematic(frame_data['kinematic_state']),
                    'track_status': self._encode_status(frame_data['track_status']),
                    'geometry': np.array([
                        frame_data['length'],
                        frame_data['width'],
                        frame_data['heading_angle'],
                        frame_data['quality']['rcs']
                    ], dtype=np.float32)
                })
        
        # 填充数据
        for t, frame_id in enumerate(frame_ids):
            if frame_id in frame_to_tracks:
                tracks = frame_to_tracks[frame_id]
                num_tracks = min(len(tracks), M)
                
                for i in range(num_tracks):
                    track = tracks[i]
                    states[t, i] = track['state_6d']
                    mask[t, i] = True
                    track_ids[t, i] = track['track_id']
                    covariances[t, i] = track['covariance_6x6']
                    kinematic[t, i] = track['kinematic_state']
                    status[t, i] = track['track_status']
                    geometry[t, i] = track['geometry']
        
        return {
            'states': states,
            'mask': mask,
            'track_ids': track_ids,
            'covariances': covariances,
            'kinematic': kinematic,
            'status': status,
            'geometry': geometry
        }
    
    def _load_associations(self, scene_dir: Path, frame_ids: List[int], num_tracks: int) -> np.ndarray:
        """
        加载关联矩阵
        
        Returns:
            associations: (T, max_points, num_tracks) - 二值矩阵
        """
        T = len(frame_ids)
        associations = np.zeros((T, self.max_points, num_tracks), dtype=np.float32)
        
        assoc_file = scene_dir / "associations.json"
        if not assoc_file.exists():
            return associations
        
        with open(assoc_file, 'r', encoding='utf-8') as f:
            assoc_json = json.load(f)
        
        for t, frame_id in enumerate(frame_ids):
            frame_key = f"frame_{frame_id}"
            
            if frame_key in assoc_json:
                for assoc in assoc_json[frame_key]:
                    det_idx = assoc['det_idx']
                    track_id = assoc['track_id']
                    
                    if det_idx < self.max_points and track_id < num_tracks:
                        associations[t, det_idx, track_id] = 1.0
        
        return associations
    
    @staticmethod
    def _encode_kinematic(state_str: str) -> int:
        """编码运动状态"""
        mapping = {'STATIONARY': 0, 'SLOW': 1, 'FAST': 2, 'UNKNOWN': 0}
        return mapping.get(state_str, 0)
    
    @staticmethod
    def _encode_status(status_str: str) -> int:
        """编码航迹状态"""
        mapping = {'HEADER': 0, 'NEW': 1, 'MATURE': 2, 'UNKNOWN': 1}
        return mapping.get(status_str, 1)
    
    def _augment(self, points: np.ndarray, tracks: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Dict]:
        """
        数据增强（在归一化之前应用，添加安全检查）
        
        支持:
            - 随机水平翻转 (flip)
            - 随机旋转 (rotation) - 降低概率和范围
            - 随机缩放 (scale) - 降低概率和范围
            - 随机抖动 (jitter) - 降低概率和强度
        
        Args:
            points: (T, N, 10) - 点云 [x, y, vx, vy, rcs, snr, range, azimuth, elevation, doppler]
            tracks: Dict with states (T, M, 6), covariances, geometry等
        
        Returns:
            augmented_points, augmented_tracks
        """
        import random
        
        # 确保数据类型和有效性
        points = np.nan_to_num(points, nan=0.0, posinf=100.0, neginf=-100.0).astype(np.float32)
        tracks['states'] = np.nan_to_num(tracks['states'], nan=0.0, posinf=100.0, neginf=-100.0).astype(np.float32)
        if 'geometry' in tracks:
            tracks['geometry'] = np.nan_to_num(tracks['geometry'], nan=0.0, posinf=50.0, neginf=0.0).astype(np.float32)
        
        # 随机水平翻转 (50%概率)
        if random.random() < 0.5:
            points[..., 0] = -points[..., 0]  # x
            points[..., 2] = -points[..., 2]  # vx
            points[..., 7] = -points[..., 7]  # azimuth
            
            tracks['states'][..., 0] = -tracks['states'][..., 0]  # x
            tracks['states'][..., 1] = -tracks['states'][..., 1]  # vx
            tracks['states'][..., 2] = -tracks['states'][..., 2]  # ax
        
        # 随机旋转 (20%概率，降低范围)
        if random.random() < 0.2:
            angle_deg = random.uniform(-3, 3)  # 降低到±3度
            angle_rad = np.deg2rad(angle_deg)
            cos_a, sin_a = np.float32(np.cos(angle_rad)), np.float32(np.sin(angle_rad))
            
            # 旋转点云
            x, y = points[..., 0].copy(), points[..., 1].copy()
            points[..., 0] = cos_a * x - sin_a * y
            points[..., 1] = sin_a * x + cos_a * y
            
            vx, vy = points[..., 2].copy(), points[..., 3].copy()
            points[..., 2] = cos_a * vx - sin_a * vy
            points[..., 3] = sin_a * vx + cos_a * vy
            
            # 旋转tracks
            x_t, y_t = tracks['states'][..., 0].copy(), tracks['states'][..., 3].copy()
            tracks['states'][..., 0] = cos_a * x_t - sin_a * y_t
            tracks['states'][..., 3] = sin_a * x_t + cos_a * y_t
            
            vx_t, vy_t = tracks['states'][..., 1].copy(), tracks['states'][..., 4].copy()
            tracks['states'][..., 1] = cos_a * vx_t - sin_a * vy_t
            tracks['states'][..., 4] = sin_a * vx_t + cos_a * vy_t
            
            ax_t, ay_t = tracks['states'][..., 2].copy(), tracks['states'][..., 5].copy()
            tracks['states'][..., 2] = cos_a * ax_t - sin_a * ay_t
            tracks['states'][..., 5] = sin_a * ax_t + cos_a * ay_t
        
        # 随机缩放 (20%概率，降低范围)
        if random.random() < 0.2:
            scale = np.float32(random.uniform(0.98, 1.02))  # 降低到98%-102%
            
            # 安全缩放
            points[..., 0] = points[..., 0] * scale
            points[..., 1] = points[..., 1] * scale
            points[..., 6] = points[..., 6] * scale  # range
            
            tracks['states'][..., 0] = tracks['states'][..., 0] * scale
            tracks['states'][..., 3] = tracks['states'][..., 3] * scale
            
            if 'geometry' in tracks:
                tracks['geometry'][..., :2] = tracks['geometry'][..., :2] * scale
        
        # 随机抖动 (30%概率，降低强度)
        if random.random() < 0.3:
            noise_sigma = 0.005  # 降低噪声
            
            pos_noise = np.random.normal(0, noise_sigma, points[..., :2].shape).astype(np.float32)
            points[..., :2] = points[..., :2] + pos_noise
            
            vel_noise = np.random.normal(0, noise_sigma * 0.5, points[..., 2:4].shape).astype(np.float32)
            points[..., 2:4] = points[..., 2:4] + vel_noise
            
            track_noise = np.random.normal(0, noise_sigma, tracks['states'][..., [0, 3]].shape).astype(np.float32)
            tracks['states'][..., [0, 3]] = tracks['states'][..., [0, 3]] + track_noise
        
        # 最终安全裁剪
        points = np.clip(points, -500.0, 500.0)
        tracks['states'] = np.clip(tracks['states'], -500.0, 500.0)
        if 'geometry' in tracks:
            tracks['geometry'] = np.clip(tracks['geometry'], -50.0, 50.0)
        
        return points, tracks
    
    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        """
        归一化点云特征
        
        点云特征 (10维): [x, y, vx, vy, rcs, snr, range, azimuth, elevation, doppler]
        
        Args:
            points: (T, N, 10)
        
        Returns:
            normalized_points: (T, N, 10)
        """
        points = points.copy()
        
        # 位置归一化 (索引 0, 1)
        points[..., 0] /= self.normalization['position_scale']  # x
        points[..., 1] /= self.normalization['position_scale']  # y
        
        # 速度归一化 (索引 2, 3)
        points[..., 2] /= self.normalization['velocity_scale']  # vx
        points[..., 3] /= self.normalization['velocity_scale']  # vy
        
        # RCS归一化 (索引 4)
        points[..., 4] /= self.normalization['rcs_scale']
        
        # SNR归一化 (索引 5) - 假设范围 0-40 dB
        points[..., 5] /= 20.0
        
        # Range归一化 (索引 6) - 假设最大200m
        points[..., 6] /= 100.0
        
        # 角度 (索引 7, 8) 已经是弧度，除以π归一化到[-1, 1]
        points[..., 7] /= np.pi  # azimuth
        points[..., 8] /= np.pi  # elevation
        
        # Doppler归一化 (索引 9) - 假设范围 -50 到 50 m/s
        points[..., 9] /= 20.0
        
        # 替换NaN和Inf
        points = np.nan_to_num(points, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Clip到合理范围
        points = np.clip(points, -10.0, 10.0)
        
        return points
    
    def _normalize_states(self, states: np.ndarray) -> np.ndarray:
        """
        归一化状态向量 [x, vx, ax, y, vy, ay]
        
        Args:
            states: (T, M, 6)
        
        Returns:
            normalized_states: (T, M, 6)
        """
        states = states.copy()
        
        # x, y (索引 0, 3)
        states[..., 0] /= self.normalization['position_scale']
        states[..., 3] /= self.normalization['position_scale']
        
        # vx, vy (索引 1, 4)
        states[..., 1] /= self.normalization['velocity_scale']
        states[..., 4] /= self.normalization['velocity_scale']
        
        # ax, ay (索引 2, 5)
        states[..., 2] /= self.normalization['accel_scale']
        states[..., 5] /= self.normalization['accel_scale']
        
        # 替换NaN和Inf
        states = np.nan_to_num(states, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Clip到合理范围
        states = np.clip(states, -10.0, 10.0)
        
        return states
    
    def _normalize_covariances(self, covariances: np.ndarray) -> np.ndarray:
        """
        归一化协方差矩阵
        
        根据状态归一化的scale调整协方差
        
        Args:
            covariances: (T, M, 6, 6)
        
        Returns:
            normalized_covariances: (T, M, 6, 6)
        """
        covariances = covariances.copy()
        
        # 构建缩放向量 [scale_x, scale_vx, scale_ax, scale_y, scale_vy, scale_ay]
        scales = np.array([
            self.normalization['position_scale'],
            self.normalization['velocity_scale'],
            self.normalization['accel_scale'],
            self.normalization['position_scale'],
            self.normalization['velocity_scale'],
            self.normalization['accel_scale']
        ], dtype=np.float32)
        
        # 协方差归一化: Cov_norm = S^-1 * Cov * S^-1
        # 其中 S 是对角缩放矩阵
        scale_matrix = np.diag(1.0 / scales)  # (6, 6)
        
        # 对每个协方差矩阵应用缩放
        T, M = covariances.shape[:2]
        for t in range(T):
            for m in range(M):
                covariances[t, m] = scale_matrix @ covariances[t, m] @ scale_matrix.T
        
        # 替换NaN和Inf
        covariances = np.nan_to_num(covariances, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # Clip对角元素（方差）确保为正
        for i in range(6):
            covariances[..., i, i] = np.clip(covariances[..., i, i], 1e-6, 10.0)
        
        return covariances
    
    def _normalize_geometry(self, geometry: np.ndarray) -> np.ndarray:
        """
        归一化几何属性 [length, width, heading, rcs]
        
        Args:
            geometry: (T, M, 4)
        
        Returns:
            normalized_geometry: (T, M, 4)
        """
        geometry = geometry.copy()
        
        # 长度 (索引 0)
        geometry[..., 0] /= self.normalization['length_scale']
        
        # 宽度 (索引 1)
        geometry[..., 1] /= self.normalization['width_scale']
        
        # 航向角 (索引 2) - 已经是弧度，除以π
        geometry[..., 2] /= np.pi
        
        # RCS (索引 3)
        geometry[..., 3] /= self.normalization['rcs_scale']
        
        # 替换NaN和Inf
        geometry = np.nan_to_num(geometry, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # Clip到合理范围
        geometry = np.clip(geometry, -10.0, 10.0)
        
        return geometry


def collate_fn_detr(batch: List[Dict]) -> Dict:
    """
    自定义collate函数（DETR格式）
    
    将batch中的samples组织成正确的格式，特别是处理targets（list of dicts）
    
    Args:
        batch: list of samples from __getitem__
    
    Returns:
        batched_data: {
            'detections': (B, T, N, 10),
            'det_mask': (B, T, N),
            'targets': [  # list of B items
                [  # list of T frames for batch 0
                    {'labels': (K,), 'states': (K,6), ...},
                    ...
                ],
                ...  # batches 1 to B-1
            ],
            'scene_names': list of B strings,
            'frame_ids': list of B lists
        }
    """
    batch_size = len(batch)
    
    # Stack固定形状的数据
    detections = torch.stack([item['detections'] for item in batch], dim=0)  # (B, T, N, 10)
    det_mask = torch.stack([item['det_mask'] for item in batch], dim=0)      # (B, T, N)
    
    # 收集targets（保持list of dicts格式）
    targets = [item['targets'] for item in batch]  # list of B items, each is list of T dicts
    
    # 收集元数据
    scene_names = [item['scene_name'] for item in batch]
    frame_ids = [item['frame_ids'] for item in batch]
    
    return {
        'detections': detections,
        'det_mask': det_mask,
        'targets': targets,
        'scene_names': scene_names,
        'frame_ids': frame_ids
    }


def build_dataloader(
    data_root: str,
    batch_size: int,
    seq_length: int = 16,
    mode: str = 'train',
    num_workers: int = 4,
    pin_memory: bool = True,
    max_points: int = 256,
    max_tracks: int = 200,
    train_val_split: float = 0.8,
    split_seed: int = 42,
    use_detr_format: bool = True,  # 新增参数
    **kwargs
) -> DataLoader:
    """
    构建数据加载器
    
    Args:
        data_root: 数据根目录
        batch_size: 批大小
        seq_length: 时序窗口长度
        mode: 'train', 'val', 'test'
        num_workers: 数据加载进程数
        pin_memory: 是否固定内存
        max_points: 每帧最大点数
        max_tracks: 最大航迹数
        train_val_split: 训练集比例
        split_seed: 划分随机种子
        use_detr_format: 是否使用DETR格式（推荐True）
    
    Returns:
        DataLoader
    """
    dataset = RadarTrackingDataset(
        data_root=data_root,
        seq_length=seq_length,
        mode=mode,
        augment=(mode == 'train'),
        max_points=max_points,
        max_tracks=max_tracks,
        train_val_split=train_val_split,
        split_seed=split_seed,
        **kwargs
    )
    
    # 选择collate函数
    collate_fn = collate_fn_detr if use_detr_format else None
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(mode == 'train'),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=(mode == 'train'),
        collate_fn=collate_fn
    )
    
    return dataloader


if __name__ == '__main__':
    # 测试数据加载
    logging.basicConfig(level=logging.INFO)
    
    dataset = RadarTrackingDataset(
        data_root='../data/tracking_training',
        seq_length=16,
        mode='train'
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # 加载一个样本
    sample = dataset[0]
    
    print("\nSample shapes:")
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}, dtype: {value.dtype}")
        else:
            print(f"  {key}: {value}")

