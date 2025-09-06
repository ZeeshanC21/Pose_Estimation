"""
Evaluation script for 3D human pose estimation models.
Computes MPJPE, PA-MPJPE and other metrics on test dataset.
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import create_model, model_summary
from data_preprocessing import create_datasets, create_data_loaders, load_dataset_stats
from utils import (calculate_mpjpe, calculate_pa_mpjpe, plot_3d_skeleton, 
                   AverageMeter, H36M_JOINT_NAMES)

class Evaluator:
    """
    Evaluation class for 3D pose estimation models.
    """
    
    def __init__(self, model_path: str, config_path: str = None, 
                 data_path: str = None, device: str = 'cuda'):
        """
        Initialize evaluator.
        
        Args:
            model_path: Path to trained model weights
            config_path: Path to training config (optional)
            data_path: Path to dataset (optional, uses config if available)
            device: Device to use for evaluation
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load config if available
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
            print(f"Loaded config from: {config_path}")
        else:
            # Use default config
            self.config = self._get_default_config()
            if data_path:
                self.config['data_path'] = data_path
        
        # Load model
        self._load_model(model_path)
        
        # Load dataset
        self._load_dataset()
    
    def _get_default_config(self):
        """Get default evaluation config."""
        return {
            'data_path': 'data/human36m',
            'dataset_type': 'human36m',
            'test_subjects': ['S9', 'S11'],
            'val_split': 0.15,
            'use_2d_gt': True,
            'sequence_length': 1,
            'model_type': 'martinez',
            'num_joints_2d': 32,
            'num_joints_3d': 32,
            'hidden_dim': 1024,
            'num_blocks': 4,
            'use_bn': True,
            'dropout': 0.25,
            'activation': 'relu',
            'temporal_dim': 256,
            'rnn_type': 'gru',
            'batch_size': 64,
            'num_workers': 4
        }
    
    def _load_model(self, model_path: str):
        """Load trained model."""
        print("Loading model...")
        
        # Create model
        model_config = {
            'num_joints_2d': self.config['num_joints_2d'],
            'num_joints_3d': self.config['num_joints_3d'],
            'hidden_dim': self.config['hidden_dim'],
            'num_blocks': self.config['num_blocks'],
            'use_bn': self.config['use_bn'],
            'dropout': self.config['dropout'],
            'activation': self.config['activation']
        }
        
        if self.config['model_type'] == 'temporal':
            model_config.update({
                'temporal_dim': self.config['temporal_dim'],
                'rnn_type': self.config['rnn_type'],
                'sequence_length': self.config['sequence_length']
            })
        
        self.model = create_model(self.config['model_type'], **model_config)
        
        # Load weights
        if os.path.exists(model_path):
            if model_path.endswith('.pth') and 'checkpoint' in model_path:
                # Full checkpoint
                checkpoint = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
            else:
                # Just weights
                self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            
            self.model = self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded from: {model_path}")
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model parameters: {total_params:,}")
    
    def _load_dataset(self):
        """Load test dataset."""
        print("Loading dataset...")
        
        # Create datasets
        _, _, test_dataset = create_datasets(
            data_path=self.config['data_path'],
            dataset_type=self.config['dataset_type'],
            test_subjects=self.config['test_subjects'],
            val_split=self.config['val_split'],
            sequence_length=self.config['sequence_length'],
            use_2d_gt=self.config['use_2d_gt']
        )
        
        # Create data loader
        self.test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=self.config['num_workers'],
            pin_memory=True
        )
        
        # Store dataset for normalization stats
        self.dataset_stats = test_dataset
        print(f"Test dataset size: {len(test_dataset)}")
    
    def evaluate(self, save_predictions: bool = False, 
                visualize_samples: bool = False, num_viz_samples: int = 5):
        """
        Evaluate model on test dataset.
        
        Args:
            save_predictions: Whether to save predictions
            visualize_samples: Whether to create visualization plots
            num_viz_samples: Number of samples to visualize
        
        Returns:
            Dictionary with evaluation metrics
        """
        print("Evaluating model...")
        
        self.model.eval()
        
        # Metrics
        losses = AverageMeter()
        mpjpe_meter = AverageMeter()
        pa_mpjpe_meter = AverageMeter()
        
        # Per-joint errors
        joint_errors = []
        
        # Store predictions if requested
        all_predictions = []
        all_ground_truth = []
        all_subjects = []
        all_actions = []
        
        criterion = nn.MSELoss()
        
        with torch.no_grad():
            pbar = tqdm(self.test_loader, desc="Evaluating")
            
            for batch_idx, batch in enumerate(pbar):
                # Move data to device
                poses_2d = batch['poses_2d'].to(self.device)
                poses_3d = batch['poses_3d'].to(self.device)
                
                # Forward pass
                pred_3d = self.model(poses_2d)
                
                # Calculate loss
                loss = criterion(pred_3d, poses_3d)
                
                # Denormalize for metrics
                pred_3d_denorm = self._denormalize_poses(pred_3d)
                poses_3d_denorm = self._denormalize_poses(poses_3d)
                
                # Calculate metrics
                mpjpe = calculate_mpjpe(pred_3d_denorm, poses_3d_denorm)
                pa_mpjpe = calculate_pa_mpjpe(pred_3d_denorm, poses_3d_denorm)
                
                # Per-joint errors
                batch_joint_errors = self._calculate_per_joint_errors(
                    pred_3d_denorm, poses_3d_denorm
                )
                joint_errors.extend(batch_joint_errors)
                
                # Update meters
                losses.update(loss.item(), poses_2d.size(0))
                mpjpe_meter.update(mpjpe.item(), poses_2d.size(0))
                pa_mpjpe_meter.update(pa_mpjpe.item(), poses_2d.size(0))
                
                # Store predictions
                if save_predictions or visualize_samples:
                    all_predictions.extend(pred_3d_denorm.cpu().numpy())
                    all_ground_truth.extend(poses_3d_denorm.cpu().numpy())
                    all_subjects.extend(batch['subject'])
                    all_actions.extend(batch['action'])
                
                # Update progress bar
                pbar.set_postfix({
                    'MPJPE': f'{mpjpe_meter.avg:.1f}mm',
                    'PA-MPJPE': f'{pa_mpjpe_meter.avg:.1f}mm'
                })
        
        # Calculate per-joint statistics
        joint_errors_array = np.array(joint_errors)
        per_joint_mpjpe = np.mean(joint_errors_array, axis=0)
        
        # Results dictionary
        results = {
            'loss': losses.avg,
            'mpjpe': mpjpe_meter.avg,
            'pa_mpjpe': pa_mpjpe_meter.avg,
            'per_joint_mpjpe': per_joint_mpjpe.tolist(),
            'num_samples': len(self.test_loader.dataset)
        }
        
        # Print results
        print(f"\nEvaluation Results:")
        print(f"  Test Loss: {results['loss']:.4f}")
        print(f"  MPJPE: {results['mpjpe']:.1f}mm")
        print(f"  PA-MPJPE: {results['pa_mpjpe']:.1f}mm")
        print(f"  Number of samples: {results['num_samples']}")
        
        # Per-joint analysis
        print(f"\nPer-Joint MPJPE (mm):")
        for i, error in enumerate(per_joint_mpjpe):
            joint_name = H36M_JOINT_NAMES[i] if i < len(H36M_JOINT_NAMES) else f"Joint_{i}"
            print(f"  {joint_name}: {error:.1f}mm")
        
        # Save predictions if requested
        if save_predictions:
            predictions_data = {
                'predictions': all_predictions,
                'ground_truth': all_ground_truth,
                'subjects': all_subjects,
                'actions': all_actions,
                'metrics': results
            }
            
            save_path = 'evaluation_predictions.npz'
            np.savez(save_path, **predictions_data)
            print(f"\nPredictions saved to: {save_path}")
        
        # Create visualizations
        if visualize_samples and len(all_predictions) > 0:
            self._create_visualizations(
                all_predictions[:num_viz_samples],
                all_ground_truth[:num_viz_samples],
                all_subjects[:num_viz_samples],
                all_actions[:num_viz_samples]
            )
        
        return results
    
    def _denormalize_poses(self, poses):
        """Denormalize 3D poses for metric calculation."""
        batch_size = poses.shape[0]
        
        if self.config['sequence_length'] > 1:
            poses_reshaped = poses.view(batch_size, -1, 3)
        else:
            poses_reshaped = poses.view(batch_size, self.config['num_joints_3d'], 3)
        
        # Denormalize using dataset statistics
        mean_3d = torch.FloatTensor(self.dataset_stats.mean_3d).to(self.device)
        std_3d = torch.FloatTensor(self.dataset_stats.std_3d).to(self.device)
        
        poses_denorm = poses_reshaped * std_3d + mean_3d
        
        return poses_denorm
    
    def _calculate_per_joint_errors(self, pred_poses, gt_poses):
        """Calculate per-joint errors."""
        batch_size = pred_poses.shape[0]
        errors = []
        
        for i in range(batch_size):
            pred = pred_poses[i].cpu().numpy()  # [num_joints, 3]
            gt = gt_poses[i].cpu().numpy()      # [num_joints, 3]
            
            # Calculate L2 distance for each joint
            joint_errors = np.sqrt(np.sum((pred - gt) ** 2, axis=1)) * 1000.0  # Convert to mm
            errors.append(joint_errors)
        
        return errors
    
    def _create_visualizations(self, predictions, ground_truth, subjects, actions):
        """Create visualization plots."""
        print("Creating visualizations...")
        
        os.makedirs('evaluation_plots', exist_ok=True)
        
        for i in range(len(predictions)):
            pred_pose = predictions[i]  # [num_joints, 3]
            gt_pose = ground_truth[i]   # [num_joints, 3]
            subject = subjects[i]
            action = actions[i]
            
            # Create side-by-side 3D plots
            fig = plt.figure(figsize=(15, 6))
            
            # Ground truth
            ax1 = fig.add_subplot(121, projection='3d')
            self._plot_3d_pose(ax1, gt_pose, "Ground Truth", 'blue')
            
            # Prediction
            ax2 = fig.add_subplot(122, projection='3d')
            self._plot_3d_pose(ax2, pred_pose, "Prediction", 'red')
            
            plt.suptitle(f'Sample {i+1}: {subject} - {action}')
            plt.tight_layout()
            
            # Save plot
            save_path = f'evaluation_plots/sample_{i+1}_{subject}_{action}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"Visualizations saved to: evaluation_plots/")
    
    def _plot_3d_pose(self, ax, pose, title, color):
        """Plot 3D pose on given axis."""
        # Plot joints
        ax.scatter(pose[:, 0], pose[:, 1], pose[:, 2], 
                  c=color, s=50, alpha=0.8)
        
        # Plot connections (simplified skeleton)
        connections = [
            (0, 1), (1, 2), (2, 3),  # Right leg
            (0, 4), (4, 5), (5, 6),  # Left leg
            (0, 7), (7, 8), (8, 9), (9, 10),  # Spine to head
            (8, 11), (11, 12), (12, 13), (13, 14),  # Left arm
            (8, 15), (15, 16), (16, 17), (17, 18)   # Right arm
        ]
        
        for start_idx, end_idx in connections:
            if start_idx < len(pose) and end_idx < len(pose):
                start_point = pose[start_idx]
                end_point = pose[end_idx]
                
                ax.plot([start_point[0], end_point[0]],
                       [start_point[1], end_point[1]], 
                       [start_point[2], end_point[2]], 
                       color=color, linewidth=2)
        
        # Set labels and title
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(title)
        
        # Set equal aspect ratio
        max_range = np.array([pose[:, 0].max() - pose[:, 0].min(),
                             pose[:, 1].max() - pose[:, 1].min(),
                             pose[:, 2].max() - pose[:, 2].min()]).max() / 2.0
        
        mid_x = (pose[:, 0].max() + pose[:, 0].min()) * 0.5
        mid_y = (pose[:, 1].max() + pose[:, 1].min()) * 0.5
        mid_z = (pose[:, 2].max() + pose[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    def evaluate_per_action(self):
        """Evaluate model performance per action."""
        print("Evaluating per-action performance...")
        
        self.model.eval()
        action_metrics = {}
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Per-action evaluation"):
                poses_2d = batch['poses_2d'].to(self.device)
                poses_3d = batch['poses_3d'].to(self.device)
                actions = batch['action']
                
                pred_3d = self.model(poses_2d)
                
                # Denormalize
                pred_3d_denorm = self._denormalize_poses(pred_3d)
                poses_3d_denorm = self._denormalize_poses(poses_3d)
                
                # Calculate metrics per sample
                for i in range(len(actions)):
                    action = actions[i]
                    
                    pred_sample = pred_3d_denorm[i:i+1]
                    gt_sample = poses_3d_denorm[i:i+1]
                    
                    mpjpe = calculate_mpjpe(pred_sample, gt_sample)
                    pa_mpjpe = calculate_pa_mpjpe(pred_sample, gt_sample)
                    
                    if action not in action_metrics:
                        action_metrics[action] = {'mpjpe': [], 'pa_mpjpe': [], 'count': 0}
                    
                    action_metrics[action]['mpjpe'].append(mpjpe.item())
                    action_metrics[action]['pa_mpjpe'].append(pa_mpjpe.item())
                    action_metrics[action]['count'] += 1
        
        # Calculate average metrics per action
        print(f"\nPer-Action Results:")
        print(f"{'Action':<20} {'Count':<8} {'MPJPE (mm)':<12} {'PA-MPJPE (mm)':<12}")
        print("-" * 60)
        
        for action, metrics in action_metrics.items():
            avg_mpjpe = np.mean(metrics['mpjpe'])
            avg_pa_mpjpe = np.mean(metrics['pa_mpjpe'])
            count = metrics['count']
            
            print(f"{action:<20} {count:<8} {avg_mpjpe:<12.1f} {avg_pa_mpjpe:<12.1f}")
        
        return action_metrics
    
    def evaluate_per_subject(self):
        """Evaluate model performance per subject."""
        print("Evaluating per-subject performance...")
        
        self.model.eval()
        subject_metrics = {}
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Per-subject evaluation"):
                poses_2d = batch['poses_2d'].to(self.device)
                poses_3d = batch['poses_3d'].to(self.device)
                subjects = batch['subject']
                
                pred_3d = self.model(poses_2d)
                
                # Denormalize
                pred_3d_denorm = self._denormalize_poses(pred_3d)
                poses_3d_denorm = self._denormalize_poses(poses_3d)
                
                # Calculate metrics per sample
                for i in range(len(subjects)):
                    subject = subjects[i]
                    
                    pred_sample = pred_3d_denorm[i:i+1]
                    gt_sample = poses_3d_denorm[i:i+1]
                    
                    mpjpe = calculate_mpjpe(pred_sample, gt_sample)
                    pa_mpjpe = calculate_pa_mpjpe(pred_sample, gt_sample)
                    
                    if subject not in subject_metrics:
                        subject_metrics[subject] = {'mpjpe': [], 'pa_mpjpe': [], 'count': 0}
                    
                    subject_metrics[subject]['mpjpe'].append(mpjpe.item())
                    subject_metrics[subject]['pa_mpjpe'].append(pa_mpjpe.item())
                    subject_metrics[subject]['count'] += 1
        
        # Calculate average metrics per subject
        print(f"\nPer-Subject Results:")
        print(f"{'Subject':<10} {'Count':<8} {'MPJPE (mm)':<12} {'PA-MPJPE (mm)':<12}")
        print("-" * 50)
        
        for subject, metrics in subject_metrics.items():
            avg_mpjpe = np.mean(metrics['mpjpe'])
            avg_pa_mpjpe = np.mean(metrics['pa_mpjpe'])
            count = metrics['count']
            
            print(f"{subject:<10} {count:<8} {avg_mpjpe:<12.1f} {avg_pa_mpjpe:<12.1f}")
        
        return subject_metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate 3D pose estimation model")
    
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model weights')
    parser.add_argument('--config_path', type=str, default=None,
                       help='Path to training config file')
    parser.add_argument('--data_path', type=str, default=None,
                       help='Path to dataset (overrides config)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use for evaluation')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for evaluation')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save model predictions')
    parser.add_argument('--visualize', action='store_true',
                       help='Create visualization plots')
    parser.add_argument('--num_viz_samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--per_action', action='store_true',
                       help='Evaluate per-action performance')
    parser.add_argument('--per_subject', action='store_true',
                       help='Evaluate per-subject performance')
    parser.add_argument('--output_file', type=str, default='evaluation_results.json',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return
    
    # Create evaluator
    evaluator = Evaluator(
        model_path=args.model_path,
        config_path=args.config_path,
        data_path=args.data_path,
        device=args.device
    )
    
    # Update batch size if specified
    if hasattr(evaluator, 'config'):
        evaluator.config['batch_size'] = args.batch_size
    
    # Run evaluation
    results = evaluator.evaluate(
        save_predictions=args.save_predictions,
        visualize_samples=args.visualize,
        num_viz_samples=args.num_viz_samples
    )
    
    # Per-action evaluation
    if args.per_action:
        action_results = evaluator.evaluate_per_action()
        results['per_action'] = action_results
    
    # Per-subject evaluation  
    if args.per_subject:
        subject_results = evaluator.evaluate_per_subject()
        results['per_subject'] = subject_results
    
    # Save results
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nResults saved to: {args.output_file}")
    
    # Print final summary
    print(f"\n" + "="*60)
    print(f"FINAL EVALUATION RESULTS")
    print(f"="*60)
    print(f"Model: {args.model_path}")
    print(f"MPJPE: {results['mpjpe']:.1f}mm")
    print(f"PA-MPJPE: {results['pa_mpjpe']:.1f}mm")
    print(f"Test samples: {results['num_samples']}")
    print(f"="*60)

if __name__ == "__main__":
    main()