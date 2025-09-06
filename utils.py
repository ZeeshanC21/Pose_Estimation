"""
Utility functions for 3D human pose estimation project.
Includes metrics, visualization, and helper functions.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2
import torch
import torch.nn as nn
from typing import List, Tuple, Dict, Optional

# Human3.6M joint connections for skeleton visualization
H36M_CONNECTIONS = [
    # Torso
    (0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6),
    # Left arm
    (3, 7), (7, 8), (8, 9), (9, 10),
    # Right arm  
    (3, 11), (11, 12), (12, 13), (13, 14),
    # Left leg
    (0, 15), (15, 16), (16, 17), (17, 18), (18, 19), (17, 20),
    # Right leg
    (0, 21), (21, 22), (22, 23), (23, 24), (24, 25), (23, 26)
]

# Joint names for Human3.6M dataset (32 joints)
H36M_JOINT_NAMES = [
    'Hip', 'RHip', 'RKnee', 'RFoot', 'LHip', 'LKnee', 'LFoot',
    'Spine', 'Thorax', 'Neck/Nose', 'Head',
    'LShoulder', 'LElbow', 'LWrist', 'LHand',
    'RShoulder', 'RElbow', 'RWrist', 'RHand',
    'LHipExtra', 'LKneeExtra', 'LFootExtra',
    'RHipExtra', 'RKneeExtra', 'RFootExtra',
    'NeckExtra', 'HeadTop'
]

def calculate_mpjpe(predicted: torch.Tensor, target: torch.Tensor, 
                   mask: Optional[torch.Tensor] = None) -> float:
    """
    Calculate Mean Per Joint Position Error (MPJPE) in millimeters.
    
    Args:
        predicted: Predicted 3D poses [batch_size, num_joints, 3]
        target: Ground truth 3D poses [batch_size, num_joints, 3]
        mask: Optional mask for valid joints [batch_size, num_joints]
    
    Returns:
        MPJPE in millimeters
    """
    # Calculate L2 distance for each joint
    diff = predicted - target
    distances = torch.sqrt(torch.sum(diff ** 2, dim=-1))
    
    if mask is not None:
        distances = distances * mask
        valid_joints = torch.sum(mask)
        if valid_joints > 0:
            return torch.sum(distances) / valid_joints * 1000.0  # Convert to mm
        else:
            return 0.0
    else:
        return torch.mean(distances) * 1000.0  # Convert to mm

def calculate_pa_mpjpe(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calculate Procrustes-aligned MPJPE (PA-MPJPE) in millimeters.
    
    Args:
        predicted: Predicted 3D poses [batch_size, num_joints, 3]
        target: Ground truth 3D poses [batch_size, num_joints, 3]
    
    Returns:
        PA-MPJPE in millimeters
    """
    batch_size = predicted.shape[0]
    total_error = 0.0
    
    for i in range(batch_size):
        pred_i = predicted[i].cpu().numpy()  # [num_joints, 3]
        target_i = target[i].cpu().numpy()   # [num_joints, 3]
        
        # Center the poses
        pred_centered = pred_i - np.mean(pred_i, axis=0)
        target_centered = target_i - np.mean(target_i, axis=0)
        
        # Procrustes alignment
        H = pred_centered.T @ target_centered
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        
        # Apply rotation
        pred_aligned = pred_centered @ R
        
        # Calculate error
        error = np.sqrt(np.sum((pred_aligned - target_centered) ** 2, axis=1))
        total_error += np.mean(error)
    
    return (total_error / batch_size) * 1000.0  # Convert to mm

def normalize_2d_keypoints(keypoints: np.ndarray, img_width: int, img_height: int) -> np.ndarray:
    """
    Normalize 2D keypoints to [-1, 1] range.
    
    Args:
        keypoints: 2D keypoints [num_joints, 2]
        img_width: Image width
        img_height: Image height
    
    Returns:
        Normalized keypoints [num_joints, 2]
    """
    normalized = keypoints.copy()
    normalized[:, 0] = (keypoints[:, 0] / img_width) * 2.0 - 1.0   # x
    normalized[:, 1] = (keypoints[:, 1] / img_height) * 2.0 - 1.0  # y
    return normalized

def denormalize_3d_keypoints(keypoints: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """
    Denormalize 3D keypoints using dataset statistics.
    
    Args:
        keypoints: Normalized 3D keypoints [num_joints, 3]
        mean: Dataset mean [num_joints, 3]
        std: Dataset std [num_joints, 3]
    
    Returns:
        Denormalized keypoints [num_joints, 3]
    """
    return keypoints * std + mean

def draw_2d_skeleton(image: np.ndarray, keypoints: np.ndarray, 
                    connections: List[Tuple[int, int]] = H36M_CONNECTIONS,
                    color: Tuple[int, int, int] = (0, 255, 0),
                    thickness: int = 2) -> np.ndarray:
    """
    Draw 2D skeleton on image.
    
    Args:
        image: Input image
        keypoints: 2D keypoints [num_joints, 2]
        connections: Joint connections
        color: Drawing color (B, G, R)
        thickness: Line thickness
    
    Returns:
        Image with drawn skeleton
    """
    img_copy = image.copy()
    h, w = img_copy.shape[:2]
    
    # Draw connections
    for start_idx, end_idx in connections:
        if start_idx < len(keypoints) and end_idx < len(keypoints):
            start_point = keypoints[start_idx]
            end_point = keypoints[end_idx]
            
            # Convert normalized coordinates to pixel coordinates if needed
            if np.all(np.abs(start_point) <= 1) and np.all(np.abs(end_point) <= 1):
                start_point = ((start_point + 1) / 2 * np.array([w, h])).astype(int)
                end_point = ((end_point + 1) / 2 * np.array([w, h])).astype(int)
            else:
                start_point = start_point.astype(int)
                end_point = end_point.astype(int)
            
            cv2.line(img_copy, tuple(start_point), tuple(end_point), color, thickness)
    
    # Draw joints
    for i, point in enumerate(keypoints):
        if np.all(np.abs(point) <= 1):  # Normalized coordinates
            point = ((point + 1) / 2 * np.array([w, h])).astype(int)
        else:
            point = point.astype(int)
        
        cv2.circle(img_copy, tuple(point), 3, color, -1)
    
    return img_copy

def plot_3d_skeleton(keypoints: np.ndarray, 
                    connections: List[Tuple[int, int]] = H36M_CONNECTIONS,
                    title: str = "3D Skeleton") -> plt.Figure:
    """
    Plot 3D skeleton using matplotlib.
    
    Args:
        keypoints: 3D keypoints [num_joints, 3]
        connections: Joint connections
        title: Plot title
    
    Returns:
        matplotlib Figure object
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot joints
    ax.scatter(keypoints[:, 0], keypoints[:, 1], keypoints[:, 2], 
              c='red', s=50, alpha=0.8)
    
    # Plot connections
    for start_idx, end_idx in connections:
        if start_idx < len(keypoints) and end_idx < len(keypoints):
            start_point = keypoints[start_idx]
            end_point = keypoints[end_idx]
            
            ax.plot([start_point[0], end_point[0]],
                   [start_point[1], end_point[1]], 
                   [start_point[2], end_point[2]], 
                   'b-', linewidth=2)
    
    # Set labels and title
    ax.set_xlabel('X')
    ax.set_ylabel('Y') 
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # Set equal aspect ratio
    max_range = np.array([keypoints[:, 0].max() - keypoints[:, 0].min(),
                         keypoints[:, 1].max() - keypoints[:, 1].min(),
                         keypoints[:, 2].max() - keypoints[:, 2].min()]).max() / 2.0
    
    mid_x = (keypoints[:, 0].max() + keypoints[:, 0].min()) * 0.5
    mid_y = (keypoints[:, 1].max() + keypoints[:, 1].min()) * 0.5
    mid_z = (keypoints[:, 2].max() + keypoints[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    return fig

def create_sliding_window(data: np.ndarray, window_size: int, stride: int = 1) -> np.ndarray:
    """
    Create sliding window sequences from data.
    
    Args:
        data: Input data [num_frames, ...]
        window_size: Size of sliding window
        stride: Stride between windows
    
    Returns:
        Windowed data [num_windows, window_size, ...]
    """
    num_frames = data.shape[0]
    num_windows = (num_frames - window_size) // stride + 1
    
    if num_windows <= 0:
        return np.array([])
    
    # Create windows
    windows = []
    for i in range(0, num_frames - window_size + 1, stride):
        window = data[i:i + window_size]
        windows.append(window)
    
    return np.array(windows)

def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, 
                   epoch: int, loss: float, filepath: str, 
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        filepath: Path to save checkpoint
        scheduler: Optional learning rate scheduler
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filepath: str, model: nn.Module, 
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        filepath: Path to checkpoint
        model: PyTorch model
        optimizer: Optional optimizer
        scheduler: Optional scheduler
    
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Checkpoint loaded: {filepath} (epoch {checkpoint['epoch']})")
    return checkpoint

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def get_bone_lengths(keypoints_3d: np.ndarray, connections: List[Tuple[int, int]]) -> np.ndarray:
    """
    Calculate bone lengths from 3D keypoints.
    
    Args:
        keypoints_3d: 3D keypoints [num_joints, 3]
        connections: Joint connections
    
    Returns:
        Bone lengths [num_bones]
    """
    bone_lengths = []
    for start_idx, end_idx in connections:
        if start_idx < len(keypoints_3d) and end_idx < len(keypoints_3d):
            start_point = keypoints_3d[start_idx]
            end_point = keypoints_3d[end_idx]
            length = np.linalg.norm(end_point - start_point)
            bone_lengths.append(length)
    
    return np.array(bone_lengths)