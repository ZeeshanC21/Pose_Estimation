"""
Data preprocessing for Human3.6M and MPI-INF-3DHP datasets.
Handles loading, normalization, and splitting of 2D/3D pose data.
"""

import os
import h5py
import numpy as np
import pickle
import json
from typing import Dict, List, Tuple, Optional
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import cv2

from utils import create_sliding_window, H36M_JOINT_NAMES

class Human36MDataset(Dataset):
    """
    Human3.6M dataset for 2D to 3D pose lifting.
    
    Dataset structure expected:
    - data/
      - human36m/
        - S1/ (Subject 1)
          - Directions-1.h5
          - Directions-2.h5
          - ...
        - S5/
        - ...
    """
    
    def __init__(self, data_path: str, subjects: List[str], actions: List[str] = None,
                 use_2d_gt: bool = True, sequence_length: int = 1):
        """
        Initialize Human3.6M dataset.
        
        Args:
            data_path: Path to Human3.6M data directory
            subjects: List of subjects to load (e.g., ['S1', 'S5', 'S6'])
            actions: List of actions to load (None for all)
            use_2d_gt: Whether to use ground truth 2D poses or detected ones
            sequence_length: Length of sequences for temporal models
        """
        self.data_path = data_path
        self.subjects = subjects
        self.actions = actions
        self.use_2d_gt = use_2d_gt
        self.sequence_length = sequence_length
        
        # Load data
        self.data_2d = []
        self.data_3d = []
        self.subjects_list = []
        self.actions_list = []
        
        self._load_data()
        
        # Calculate normalization statistics
        self._calculate_stats()
        
        print(f"Loaded {len(self.data_2d)} samples from subjects {subjects}")
        print(f"2D keypoints shape: {self.data_2d[0].shape}")
        print(f"3D keypoints shape: {self.data_3d[0].shape}")
    
    def _load_data(self):
        """Load 2D and 3D pose data from H5 files."""
        for subject in self.subjects:
            subject_path = os.path.join(self.data_path, subject)
            
            if not os.path.exists(subject_path):
                print(f"Warning: Subject path {subject_path} does not exist")
                continue
            
            # Get all action files
            action_files = [f for f in os.listdir(subject_path) if f.endswith('.h5')]
            
            for action_file in tqdm(action_files, desc=f"Loading {subject}"):
                action_name = action_file.replace('.h5', '')
                
                # Filter actions if specified
                if self.actions is not None and action_name not in self.actions:
                    continue
                
                file_path = os.path.join(subject_path, action_file)
                
                try:
                    with h5py.File(file_path, 'r') as f:
                        # Load 3D poses (ground truth)
                        if '3d' in f:
                            poses_3d = f['3d'][:]  # Shape: [num_frames, 32, 3]
                        elif 'poses_3d' in f:
                            poses_3d = f['poses_3d'][:]
                        else:
                            print(f"Warning: No 3D poses found in {file_path}")
                            continue
                        
                        # Load 2D poses
                        if self.use_2d_gt:
                            if '2d_gt' in f:
                                poses_2d = f['2d_gt'][:]  # Ground truth 2D
                            elif 'poses_2d_gt' in f:
                                poses_2d = f['poses_2d_gt'][:]
                            else:
                                print(f"Warning: No ground truth 2D poses in {file_path}")
                                continue
                        else:
                            if '2d' in f:
                                poses_2d = f['2d'][:]  # Detected 2D
                            elif 'poses_2d' in f:
                                poses_2d = f['poses_2d'][:]
                            else:
                                print(f"Warning: No detected 2D poses in {file_path}")
                                continue
                        
                        # Ensure consistent shapes
                        min_frames = min(len(poses_2d), len(poses_3d))
                        poses_2d = poses_2d[:min_frames]
                        poses_3d = poses_3d[:min_frames]
                        
                        # Create sequences if needed
                        if self.sequence_length > 1:
                            poses_2d_seq = create_sliding_window(poses_2d, self.sequence_length)
                            poses_3d_seq = create_sliding_window(poses_3d, self.sequence_length)
                            
                            for i in range(len(poses_2d_seq)):
                                self.data_2d.append(poses_2d_seq[i])
                                self.data_3d.append(poses_3d_seq[i])
                                self.subjects_list.append(subject)
                                self.actions_list.append(action_name)
                        else:
                            for i in range(min_frames):
                                self.data_2d.append(poses_2d[i])
                                self.data_3d.append(poses_3d[i])
                                self.subjects_list.append(subject)
                                self.actions_list.append(action_name)
                
                except Exception as e:
                    print(f"Error loading {file_path}: {str(e)}")
                    continue
    
    def _calculate_stats(self):
        """Calculate mean and std for normalization."""
        if len(self.data_3d) == 0:
            self.mean_3d = np.zeros((32, 3))
            self.std_3d = np.ones((32, 3))
            return
        
        # Stack all 3D poses for statistics calculation
        if self.sequence_length > 1:
            all_poses_3d = np.concatenate([poses.reshape(-1, 32, 3) for poses in self.data_3d], axis=0)
        else:
            all_poses_3d = np.array(self.data_3d)
        
        # Calculate mean and std per joint
        self.mean_3d = np.mean(all_poses_3d, axis=0)
        self.std_3d = np.std(all_poses_3d, axis=0)
        
        # Avoid division by zero
        self.std_3d[self.std_3d < 1e-6] = 1.0
        
        print(f"3D pose statistics calculated - Mean range: [{self.mean_3d.min():.3f}, {self.mean_3d.max():.3f}]")
        print(f"3D pose statistics calculated - Std range: [{self.std_3d.min():.3f}, {self.std_3d.max():.3f}]")
    
    def normalize_3d(self, poses_3d: np.ndarray) -> np.ndarray:
        """Normalize 3D poses using dataset statistics."""
        return (poses_3d - self.mean_3d) / self.std_3d
    
    def denormalize_3d(self, poses_3d: np.ndarray) -> np.ndarray:
        """Denormalize 3D poses using dataset statistics."""
        return poses_3d * self.std_3d + self.mean_3d
    
    def __len__(self):
        return len(self.data_2d)
    
    def __getitem__(self, idx):
        poses_2d = self.data_2d[idx].copy()
        poses_3d = self.data_3d[idx].copy()
        
        # Normalize 3D poses
        poses_3d_norm = self.normalize_3d(poses_3d)
        
        # Convert to tensors
        poses_2d_tensor = torch.FloatTensor(poses_2d)
        poses_3d_tensor = torch.FloatTensor(poses_3d_norm)
        
        # Flatten for single frame models
        if self.sequence_length == 1:
            poses_2d_tensor = poses_2d_tensor.flatten()  # [32*2]
            poses_3d_tensor = poses_3d_tensor.flatten()  # [32*3]
        
        return {
            'poses_2d': poses_2d_tensor,
            'poses_3d': poses_3d_tensor,
            'subject': self.subjects_list[idx],
            'action': self.actions_list[idx]
        }

class MPIINFDataset(Dataset):
    """
    MPI-INF-3DHP dataset as fallback option.
    Simplified implementation for when Human3.6M is not available.
    """
    
    def __init__(self, data_path: str, split: str = 'train'):
        """
        Initialize MPI-INF-3DHP dataset.
        
        Args:
            data_path: Path to MPI-INF-3DHP data
            split: Dataset split ('train', 'val', 'test')
        """
        self.data_path = data_path
        self.split = split
        
        # Placeholder implementation - would need actual MPI-INF data format
        self.data_2d = []
        self.data_3d = []
        
        # Generate synthetic data for demonstration
        self._generate_synthetic_data()
        
        # Calculate stats
        self._calculate_stats()
    
    def _generate_synthetic_data(self, num_samples: int = 1000):
        """Generate synthetic pose data for demonstration."""
        print(f"Generating {num_samples} synthetic samples for {self.split} split")
        
        for i in range(num_samples):
            # Generate random 2D poses (17 joints x 2 coordinates)
            pose_2d = np.random.randn(17, 2) * 100 + 300
            
            # Generate corresponding 3D poses (17 joints x 3 coordinates)
            pose_3d = np.random.randn(17, 3) * 500
            
            self.data_2d.append(pose_2d)
            self.data_3d.append(pose_3d)
    
    def _calculate_stats(self):
        """Calculate normalization statistics."""
        all_poses_3d = np.array(self.data_3d)
        self.mean_3d = np.mean(all_poses_3d, axis=0)
        self.std_3d = np.std(all_poses_3d, axis=0)
        self.std_3d[self.std_3d < 1e-6] = 1.0
    
    def normalize_3d(self, poses_3d: np.ndarray) -> np.ndarray:
        """Normalize 3D poses."""
        return (poses_3d - self.mean_3d) / self.std_3d
    
    def __len__(self):
        return len(self.data_2d)
    
    def __getitem__(self, idx):
        poses_2d = torch.FloatTensor(self.data_2d[idx].flatten())
        poses_3d = torch.FloatTensor(self.normalize_3d(self.data_3d[idx]).flatten())
        
        return {
            'poses_2d': poses_2d,
            'poses_3d': poses_3d,
            'subject': f'synthetic_{idx // 100}',
            'action': 'synthetic_action'
        }

def create_datasets(data_path: str, dataset_type: str = 'human36m', 
                   test_subjects: List[str] = None, val_split: float = 0.15,
                   sequence_length: int = 1, use_2d_gt: bool = True) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Create train, validation, and test datasets.
    
    Args:
        data_path: Path to dataset
        dataset_type: 'human36m' or 'mpiinf'
        test_subjects: Subjects to use for testing
        val_split: Fraction of training data to use for validation
        sequence_length: Sequence length for temporal models
        use_2d_gt: Use ground truth 2D poses
    
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    
    if dataset_type.lower() == 'human36m':
        # Human3.6M dataset subjects
        all_subjects = ['S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11']
        
        if test_subjects is None:
            test_subjects = ['S9', 'S11']  # Standard test subjects
        
        train_subjects = [s for s in all_subjects if s not in test_subjects]
        
        print(f"Train subjects: {train_subjects}")
        print(f"Test subjects: {test_subjects}")
        
        # Create datasets
        train_val_dataset = Human36MDataset(
            data_path, train_subjects, 
            sequence_length=sequence_length, 
            use_2d_gt=use_2d_gt
        )
        
        test_dataset = Human36MDataset(
            data_path, test_subjects,
            sequence_length=sequence_length,
            use_2d_gt=use_2d_gt
        )
        
        # Split train into train/val
        train_size = int((1 - val_split) * len(train_val_dataset))
        val_size = len(train_val_dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            train_val_dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Copy normalization stats to val dataset
        val_dataset.dataset.mean_3d = train_val_dataset.mean_3d
        val_dataset.dataset.std_3d = train_val_dataset.std_3d
        test_dataset.mean_3d = train_val_dataset.mean_3d
        test_dataset.std_3d = train_val_dataset.std_3d
        
    elif dataset_type.lower() == 'mpiinf':
        # MPI-INF-3DHP dataset
        train_dataset = MPIINFDataset(data_path, 'train')
        val_dataset = MPIINFDataset(data_path, 'val')
        test_dataset = MPIINFDataset(data_path, 'test')
        
        # Copy normalization stats
        val_dataset.mean_3d = train_dataset.mean_3d
        val_dataset.std_3d = train_dataset.std_3d
        test_dataset.mean_3d = train_dataset.mean_3d
        test_dataset.std_3d = train_dataset.std_3d
    
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    return train_dataset, val_dataset, test_dataset

def save_dataset_stats(dataset: Dataset, filepath: str):
    """Save dataset normalization statistics."""
    stats = {
        'mean_3d': dataset.mean_3d.tolist(),
        'std_3d': dataset.std_3d.tolist()
    }
    
    with open(filepath, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Dataset statistics saved to {filepath}")

def load_dataset_stats(filepath: str) -> Dict:
    """Load dataset normalization statistics."""
    with open(filepath, 'r') as f:
        stats = json.load(f)
    
    stats['mean_3d'] = np.array(stats['mean_3d'])
    stats['std_3d'] = np.array(stats['std_3d'])
    
    return stats

def create_data_loaders(train_dataset: Dataset, val_dataset: Dataset, test_dataset: Dataset,
                       batch_size: int = 64, num_workers: int = 4) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset  
        test_dataset: Test dataset
        batch_size: Batch size
        num_workers: Number of data loading workers
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

def download_human36m_sample():
    """
    Download and create a sample Human3.6M dataset structure for testing.
    This creates dummy data files in the expected format.
    """
    
    data_dir = "data/human36m"
    os.makedirs(data_dir, exist_ok=True)
    
    subjects = ['S1', 'S5', 'S6', 'S7', 'S8', 'S9', 'S11']
    actions = ['Directions-1', 'Directions-2', 'Discussion-1', 'Discussion-2', 
               'Eating-1', 'Eating-2', 'Greeting-1', 'Greeting-2',
               'Phoning-1', 'Phoning-2', 'Posing-1', 'Posing-2',
               'Purchases-1', 'Purchases-2', 'Sitting-1', 'Sitting-2',
               'SittingDown-1', 'SittingDown-2', 'Smoking-1', 'Smoking-2',
               'TakingPhoto-1', 'TakingPhoto-2', 'Waiting-1', 'Waiting-2',
               'Walking-1', 'Walking-2', 'WalkingDog-1', 'WalkingDog-2',
               'WalkTogether-1', 'WalkTogether-2']
    
    print("Creating sample Human3.6M dataset structure...")
    
    for subject in tqdm(subjects, desc="Creating subjects"):
        subject_dir = os.path.join(data_dir, subject)
        os.makedirs(subject_dir, exist_ok=True)
        
        for action in actions[:4]:  # Create only first 4 actions per subject
            filename = f"{action}.h5"
            filepath = os.path.join(subject_dir, filename)
            
            if not os.path.exists(filepath):
                # Generate synthetic pose data
                num_frames = np.random.randint(100, 500)
                
                # 32 joints for Human3.6M
                poses_2d_gt = np.random.randn(num_frames, 32, 2) * 50 + 500  # Pixel coordinates
                poses_2d = poses_2d_gt + np.random.randn(num_frames, 32, 2) * 5  # Add noise for detection
                poses_3d = np.random.randn(num_frames, 32, 3) * 1000  # mm coordinates
                
                # Save to H5 file
                with h5py.File(filepath, 'w') as f:
                    f.create_dataset('2d_gt', data=poses_2d_gt)
                    f.create_dataset('2d', data=poses_2d)  
                    f.create_dataset('3d', data=poses_3d)
                    f.create_dataset('subject', data=subject.encode('utf-8'))
                    f.create_dataset('action', data=action.encode('utf-8'))
    
    print(f"Sample dataset created in {data_dir}")
    print("You can now run preprocessing with: python data_preprocessing.py --data_path data/human36m")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess pose estimation dataset")
    parser.add_argument('--data_path', type=str, default='data/human36m',
                       help='Path to dataset directory')
    parser.add_argument('--dataset_type', type=str, default='human36m', 
                       choices=['human36m', 'mpiinf'],
                       help='Dataset type to use')
    parser.add_argument('--output_dir', type=str, default='processed_data',
                       help='Output directory for processed data')
    parser.add_argument('--test_subjects', type=str, nargs='+', default=['S9', 'S11'],
                       help='Subjects to use for testing')
    parser.add_argument('--val_split', type=float, default=0.15,
                       help='Validation split ratio')
    parser.add_argument('--sequence_length', type=int, default=1,
                       help='Sequence length for temporal models')
    parser.add_argument('--use_2d_gt', action='store_true', default=True,
                       help='Use ground truth 2D poses')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for data loaders')
    parser.add_argument('--create_sample', action='store_true',
                       help='Create sample dataset for testing')
    
    args = parser.parse_args()
    
    if args.create_sample:
        download_human36m_sample()
    
    # Check if data path exists
    if not os.path.exists(args.data_path):
        print(f"Data path {args.data_path} does not exist!")
        print("Use --create_sample to create a sample dataset for testing.")
        exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset, val_dataset, test_dataset = create_datasets(
        data_path=args.data_path,
        dataset_type=args.dataset_type,
        test_subjects=args.test_subjects,
        val_split=args.val_split,
        sequence_length=args.sequence_length,
        use_2d_gt=args.use_2d_gt
    )
    
    print(f"Dataset sizes - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    # Save dataset statistics
    if hasattr(train_dataset, 'dataset'):  # Handle random split wrapper
        stats_dataset = train_dataset.dataset
    else:
        stats_dataset = train_dataset
        
    save_dataset_stats(stats_dataset, os.path.join(args.output_dir, 'dataset_stats.json'))
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset, 
        batch_size=args.batch_size
    )
    
    # Test data loading
    print("\nTesting data loading...")
    for i, batch in enumerate(train_loader):
        print(f"Batch {i+1}:")
        print(f"  2D poses shape: {batch['poses_2d'].shape}")
        print(f"  3D poses shape: {batch['poses_3d'].shape}")
        print(f"  Subjects: {batch['subject'][:3]}...")  # Show first 3
        print(f"  Actions: {batch['action'][:3]}...")    # Show first 3
        
        if i >= 2:  # Show only first 3 batches
            break
    
    print(f"\nDataset preprocessing completed!")
    print(f"Statistics saved to: {args.output_dir}/dataset_stats.json")
    print(f"Use these datasets with the training script.")