"""
Training pipeline for 3D human pose estimation models.
Supports configurable hyperparameters, checkpointing, and tensorboard logging.
"""

import os
import sys
import time
import json
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
import numpy as np

# Import project modules
from model import create_model, model_summary
from data_preprocessing import create_datasets, create_data_loaders, load_dataset_stats
from utils import (calculate_mpjpe, calculate_pa_mpjpe, save_checkpoint, 
                   load_checkpoint, AverageMeter)

class Trainer:
    """
    Training class for 3D pose estimation models.
    """
    
    def __init__(self, config):
        """
        Initialize trainer with configuration.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        print(f"Config: {json.dumps(config, indent=2)}")
        
        # Create output directories
        os.makedirs(config['output_dir'], exist_ok=True)
        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        
        # Initialize tensorboard
        if config['use_tensorboard']:
            self.writer = SummaryWriter(log_dir=os.path.join(config['output_dir'], 'tensorboard'))
        else:
            self.writer = None
        
        # Load datasets
        self._load_datasets()
        
        # Create model
        self._create_model()
        
        # Setup optimizer and scheduler
        self._setup_optimizer()
        
        # Setup loss function
        self.criterion = nn.MSELoss()
        
        # Training state
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_mpjpe = float('inf')
        
        # Load checkpoint if specified
        if config['resume_checkpoint']:
            self._load_checkpoint(config['resume_checkpoint'])
        
        # Save config
        with open(os.path.join(config['output_dir'], 'config.json'), 'w') as f:
            json.dump(config, f, indent=2)
    
    def _load_datasets(self):
        """Load and create datasets and data loaders."""
        print("Loading datasets...")
        
        # Create datasets
        train_dataset, val_dataset, test_dataset = create_datasets(
            data_path=self.config['data_path'],
            dataset_type=self.config['dataset_type'],
            test_subjects=self.config['test_subjects'],
            val_split=self.config['val_split'],
            sequence_length=self.config['sequence_length'],
            use_2d_gt=self.config['use_2d_gt']
        )
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader = create_data_loaders(
            train_dataset, val_dataset, test_dataset,
            batch_size=self.config['batch_size'],
            num_workers=self.config['num_workers']
        )
        
        # Store dataset for normalization stats
        if hasattr(train_dataset, 'dataset'):
            self.dataset_stats = train_dataset.dataset
        else:
            self.dataset_stats = train_dataset
        
        print(f"Dataset loaded - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    def _create_model(self):
        """Create and initialize model."""
        print("Creating model...")
        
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
        self.model = self.model.to(self.device)

        # Print model summary safely (BatchNorm fix)
        was_training = self.model.training
        self.model.eval()   # temporarily switch to eval mode

        if self.config['model_type'] == 'temporal':
            input_size = (self.config['sequence_length'], self.config['num_joints_2d'] * 2)
        else:
            input_size = (self.config['num_joints_2d'] * 2,)

        try:
            model_summary(self.model, input_size)
        finally:
            if was_training:
                self.model.train()

    
    def _setup_optimizer(self):
        """Setup optimizer and learning rate scheduler."""
        # Optimizer
        if self.config['optimizer'] == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay']
            )
        elif self.config['optimizer'] == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                momentum=0.9,
                weight_decay=self.config['weight_decay']
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config['optimizer']}")
        
        # Learning rate scheduler
        if self.config['scheduler'] == 'step':
            self.scheduler = StepLR(
                self.optimizer,
                step_size=self.config['step_size'],
                gamma=self.config['gamma']
            )
        elif self.config['scheduler'] == 'cosine':
            self.scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['epochs']
            )
        elif self.config['scheduler'] == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=self.config['gamma'],
                patience=self.config['patience'],
                verbose=True
            )
        else:
            self.scheduler = None
    
    def _load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        if os.path.exists(checkpoint_path):
            checkpoint = load_checkpoint(
                checkpoint_path, self.model, 
                self.optimizer, self.scheduler
            )
            self.start_epoch = checkpoint['epoch'] + 1
            self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            self.best_val_mpjpe = checkpoint.get('best_val_mpjpe', float('inf'))
            print(f"Resuming training from epoch {self.start_epoch}")
        else:
            print(f"Checkpoint not found: {checkpoint_path}")
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        
        losses = AverageMeter()
        mpjpe_meter = AverageMeter()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:03d}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            poses_2d = batch['poses_2d'].to(self.device)
            poses_3d = batch['poses_3d'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            pred_3d = self.model(poses_2d)
            
            # Calculate loss
            loss = self.criterion(pred_3d, poses_3d)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping if specified
            if self.config['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            
            # Optimizer step
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                # Denormalize predictions for MPJPE calculation
                pred_3d_denorm = self._denormalize_poses(pred_3d)
                poses_3d_denorm = self._denormalize_poses(poses_3d)
                
                mpjpe = calculate_mpjpe(pred_3d_denorm, poses_3d_denorm)
            
            # Update meters
            losses.update(loss.item(), poses_2d.size(0))
            mpjpe_meter.update(mpjpe.item(), poses_2d.size(0))
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'MPJPE': f'{mpjpe_meter.avg:.1f}mm'
            })
            
            # Log to tensorboard
            if self.writer and batch_idx % self.config['log_interval'] == 0:
                step = epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/Loss', loss.item(), step)
                self.writer.add_scalar('Train/MPJPE', mpjpe.item(), step)
                self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], step)
        
        return losses.avg, mpjpe_meter.avg
    
    def validate_epoch(self, epoch):
        """Validate for one epoch."""
        self.model.eval()
        
        losses = AverageMeter()
        mpjpe_meter = AverageMeter()
        pa_mpjpe_meter = AverageMeter()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Val {epoch:03d}")
            
            for batch in pbar:
                # Move data to device
                poses_2d = batch['poses_2d'].to(self.device)
                poses_3d = batch['poses_3d'].to(self.device)
                
                # Forward pass
                pred_3d = self.model(poses_2d)
                
                # Calculate loss
                loss = self.criterion(pred_3d, poses_3d)
                
                # Denormalize for metrics
                pred_3d_denorm = self._denormalize_poses(pred_3d)
                poses_3d_denorm = self._denormalize_poses(poses_3d)
                
                # Calculate metrics
                mpjpe = calculate_mpjpe(pred_3d_denorm, poses_3d_denorm)
                pa_mpjpe = calculate_pa_mpjpe(pred_3d_denorm, poses_3d_denorm)
                
                # Update meters
                losses.update(loss.item(), poses_2d.size(0))
                mpjpe_meter.update(mpjpe.item(), poses_2d.size(0))
                pa_mpjpe_meter.update(pa_mpjpe.item(), poses_2d.size(0))
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{losses.avg:.4f}',
                    'MPJPE': f'{mpjpe_meter.avg:.1f}mm',
                    'PA-MPJPE': f'{pa_mpjpe_meter.avg:.1f}mm'
                })
        
        return losses.avg, mpjpe_meter.avg, pa_mpjpe_meter.avg
    
    def _denormalize_poses(self, poses):
        """Denormalize 3D poses for metric calculation."""
        batch_size = poses.shape[0]
        
        if self.config['sequence_length'] > 1:
            # Handle temporal sequences
            poses_reshaped = poses.view(batch_size, -1, 3)
        else:
            poses_reshaped = poses.view(batch_size, self.config['num_joints_3d'], 3)
        
        # Denormalize using dataset statistics
        mean_3d = torch.FloatTensor(self.dataset_stats.mean_3d).to(self.device)
        std_3d = torch.FloatTensor(self.dataset_stats.std_3d).to(self.device)
        
        poses_denorm = poses_reshaped * std_3d + mean_3d
        
        return poses_denorm
    
    def train(self):
        """Main training loop."""
        print("Starting training...")
        print(f"Training for {self.config['epochs']} epochs")
        print(f"Best validation MPJPE so far: {self.best_val_mpjpe:.1f}mm")
        
        for epoch in range(self.start_epoch, self.config['epochs']):
            start_time = time.time()
            
            # Train
            train_loss, train_mpjpe = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_mpjpe, val_pa_mpjpe = self.validate_epoch(epoch)
            
            # Update learning rate scheduler
            if self.scheduler:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_mpjpe)
                else:
                    self.scheduler.step()
            
            # Log to tensorboard
            if self.writer:
                self.writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
                self.writer.add_scalar('Epoch/Train_MPJPE', train_mpjpe, epoch)
                self.writer.add_scalar('Epoch/Val_Loss', val_loss, epoch)
                self.writer.add_scalar('Epoch/Val_MPJPE', val_mpjpe, epoch)
                self.writer.add_scalar('Epoch/Val_PA_MPJPE', val_pa_mpjpe, epoch)
            
            epoch_time = time.time() - start_time
            
            # Print epoch summary
            print(f"\nEpoch {epoch:03d} Summary ({epoch_time:.1f}s):")
            print(f"  Train Loss: {train_loss:.4f} | Train MPJPE: {train_mpjpe:.1f}mm")
            print(f"  Val Loss: {val_loss:.4f} | Val MPJPE: {val_mpjpe:.1f}mm | Val PA-MPJPE: {val_pa_mpjpe:.1f}mm")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_mpjpe < self.best_val_mpjpe
            if is_best:
                self.best_val_loss = val_loss
                self.best_val_mpjpe = val_mpjpe
                print(f"  ✓ New best validation MPJPE: {val_mpjpe:.1f}mm")
            
            # Save regular checkpoint
            if epoch % self.config['save_interval'] == 0:
                checkpoint_path = os.path.join(
                    self.config['checkpoint_dir'], 
                    f'checkpoint_epoch_{epoch:03d}.pth'
                )
                save_checkpoint(
                    self.model, self.optimizer, epoch, val_loss, 
                    checkpoint_path, self.scheduler
                )
            
            # Save best model
            if is_best:
                best_path = os.path.join(self.config['checkpoint_dir'], 'best_model.pth')
                save_checkpoint(
                    self.model, self.optimizer, epoch, val_loss,
                    best_path, self.scheduler
                )
                
                # Also save model state dict only for inference
                torch.save(self.model.state_dict(), 
                          os.path.join(self.config['output_dir'], 'best_model_weights.pth'))
            
            print("-" * 80)
        
        print(f"\nTraining completed!")
        print(f"Best validation MPJPE: {self.best_val_mpjpe:.1f}mm")
        
        if self.writer:
            self.writer.close()

def get_default_config():
    """Get default training configuration."""
    return {
        # Data
        'data_path': 'data/human36m',
        'dataset_type': 'human36m',
        'test_subjects': ['S9', 'S11'],
        'val_split': 0.15,
        'use_2d_gt': True,
        'sequence_length': 1,
        
        # Model
        'model_type': 'martinez',
        'num_joints_2d': 17,
        'num_joints_3d': 17,
        'hidden_dim': 1024,
        'num_blocks': 4,
        'use_bn': True,
        'dropout': 0.25,
        'activation': 'relu',
        
        # Temporal model specific
        'temporal_dim': 256,
        'rnn_type': 'gru',
        
        # Training
        'batch_size': 64,
        'epochs': 100,
        'learning_rate': 1e-3,
        'optimizer': 'adam',
        'weight_decay': 1e-4,
        'grad_clip': 0.0,
        
        # Scheduler
        'scheduler': 'step',
        'step_size': 30,
        'gamma': 0.1,
        'patience': 10,
        
        # Logging and saving
        'output_dir': 'outputs',
        'checkpoint_dir': 'outputs/checkpoints',
        'log_interval': 100,
        'save_interval': 10,
        'use_tensorboard': True,
        
        # Resume training
        'resume_checkpoint': None,
        
        # System
        'device': 'cuda',
        'num_workers': 4,
        'seed': 42
    }

def main():
    parser = argparse.ArgumentParser(description="Train 3D pose estimation model")
    
    # Data arguments
    parser.add_argument('--data_path', type=str, default='data/human36m',
                       help='Path to dataset')
    parser.add_argument('--dataset_type', type=str, default='human36m',
                       choices=['human36m', 'mpiinf'],
                       help='Dataset type')
    parser.add_argument('--test_subjects', type=str, nargs='+', default=['S9', 'S11'],
                       help='Test subjects')
    parser.add_argument('--use_2d_gt', action='store_true', default=True,
                       help='Use ground truth 2D poses')
    
    # Model arguments
    parser.add_argument('--model_type', type=str, default='martinez',
                       choices=['martinez', 'temporal'],
                       help='Model type')
    parser.add_argument('--hidden_dim', type=int, default=1024,
                       help='Hidden layer dimension')
    parser.add_argument('--num_blocks', type=int, default=4,
                       help='Number of residual blocks')
    parser.add_argument('--dropout', type=float, default=0.25,
                       help='Dropout probability')
    parser.add_argument('--sequence_length', type=int, default=1,
                       help='Sequence length for temporal models')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'adamw', 'sgd'],
                       help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='step',
                       choices=['step', 'cosine', 'plateau', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay')
    
    # System arguments
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory')
    parser.add_argument('--resume_checkpoint', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Get default config and update with args
    config = get_default_config()
    config.update(vars(args))
    
    # Handle scheduler
    if config['scheduler'] == 'none':
        config['scheduler'] = None
    
    # Create trainer and start training
    trainer = Trainer(config)
    trainer.train()

if __name__ == "__main__":
    main()