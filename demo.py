"""
Real-time 3D human pose estimation demo using webcam.
Combines 2D pose detection with trained 3D lifting model.
"""

import os
import sys
import json
import argparse
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import threading
import queue
import time

# TensorFlow for 2D pose detection
import tensorflow as tf
import tensorflow_hub as hub

from model import create_model
from utils import normalize_2d_keypoints, draw_2d_skeleton, plot_3d_skeleton, H36M_CONNECTIONS

class PoseDetector2D:
    """
    2D pose detector using TensorFlow Hub models.
    Supports MoveNet and BlazePose.
    """
    
    def __init__(self, model_name='movenet', input_size=192):  # Changed from 256 to 192
        """
        Initialize 2D pose detector.
        
        Args:
            model_name: Model to use ('movenet', 'blazepose')
            input_size: Input image size (192 for MoveNet Lightning)
        """
        self.model_name = model_name.lower()
        self.input_size = input_size
        
        print(f"Loading {model_name} model...")
        
        if self.model_name == 'movenet':
            # MoveNet Lightning model expects 192x192 input
            model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
            self.model = hub.load(model_url)
            self.movenet = self.model.signatures['serving_default']
            self.num_keypoints = 17
            print("MoveNet model loaded successfully")
            
            # Ensure input size is correct for MoveNet
            if input_size != 192:
                print(f"Warning: MoveNet Lightning expects 192x192 input, but got {input_size}")
                self.input_size = 192
    
    def preprocess_image(self, image):
        """Preprocess image for 2D pose detection."""
        # Resize and convert to tensor
        image_resized = cv2.resize(image, (self.input_size, self.input_size))
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor
        input_tensor = tf.cast(image_rgb, dtype=tf.int32)
        input_tensor = tf.expand_dims(input_tensor, axis=0)
        
        return input_tensor
    
    def detect_pose(self, image):
        """
        Detect 2D pose keypoints in image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            keypoints: 2D keypoints [num_keypoints, 2]
            confidence: Confidence scores [num_keypoints]
        """
        h, w = image.shape[:2]
        
        if self.model_name == 'movenet':
            # Preprocess image
            input_tensor = self.preprocess_image(image)
            
            # Run inference
            outputs = self.movenet(input_tensor)
            keypoints_with_scores = outputs['output_0'].numpy()[0, 0, :, :]
            
            # Extract keypoints and scores
            keypoints = keypoints_with_scores[:, :2]  # y, x format
            confidence = keypoints_with_scores[:, 2]
            
            # Convert to x, y format and scale to image size
            keypoints = keypoints[:, [1, 0]]  # Swap to x, y
            keypoints[:, 0] *= w  # Scale x
            keypoints[:, 1] *= h  # Scale y
            
            return keypoints, confidence
        
        else:
            # Placeholder for other models
            return np.zeros((self.num_keypoints, 2)), np.zeros(self.num_keypoints)
    
    def filter_keypoints(self, keypoints, confidence, threshold=0.3):
        """Filter keypoints based on confidence threshold."""
        valid_mask = confidence > threshold
        filtered_keypoints = keypoints.copy()
        filtered_keypoints[~valid_mask] = 0  # Set low-confidence keypoints to zero
        return filtered_keypoints, valid_mask

class Pose3DLifter:
    """
    3D pose lifting model wrapper.
    """
    
    def __init__(self, model_path, config_path=None, device='cuda'):
        """
        Initialize 3D pose lifter.
        
        Args:
            model_path: Path to trained model weights
            config_path: Path to training config
            device: Device to use
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load config
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            self.config = self._get_default_config()
        
        # Create and load model
        self._load_model(model_path)
        
        # Load normalization stats if available
        self._load_normalization_stats()
        
        print(f"3D lifter loaded on {self.device}")
    
    def _get_default_config(self):
        """Get default config for 3D lifter."""
        return {
            'model_type': 'martinez',
            'num_joints_2d': 17,  # MoveNet has 17 keypoints
            'num_joints_3d': 17,
            'hidden_dim': 1024,
            'num_blocks': 4,
            'use_bn': True,
            'dropout': 0.25,
            'activation': 'relu',
            'sequence_length': 1
        }
    
    def _load_model(self, model_path):
        """Load 3D lifting model."""
        model_config = {
            'num_joints_2d': self.config['num_joints_2d'],
            'num_joints_3d': self.config['num_joints_3d'],
            'hidden_dim': self.config['hidden_dim'],
            'num_blocks': self.config['num_blocks'],
            'use_bn': self.config['use_bn'],
            'dropout': self.config['dropout'],
            'activation': self.config['activation']
        }
        
        self.model = create_model(self.config['model_type'], **model_config)
        
        # Load weights
        if os.path.exists(model_path):
            try:
                if 'checkpoint' in model_path:
                    checkpoint = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Using randomly initialized model for demo")
        else:
            print(f"Model file not found: {model_path}")
            print("Using randomly initialized model for demo")
        
        self.model.to(self.device)
        self.model.eval()
    
    def _load_normalization_stats(self):
        """Load dataset normalization statistics."""
        stats_path = 'processed_data/dataset_stats.json'
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            self.mean_3d = np.array(stats['mean_3d'])
            self.std_3d = np.array(stats['std_3d'])
            print("Loaded normalization statistics")
        else:
            # Use dummy stats
            self.mean_3d = np.zeros((self.config['num_joints_3d'], 3))
            self.std_3d = np.ones((self.config['num_joints_3d'], 3))
            print("Using dummy normalization statistics")
    
    def lift_pose(self, keypoints_2d, img_width, img_height):
        """
        Lift 2D pose to 3D.
        
        Args:
            keypoints_2d: 2D keypoints [num_joints, 2]
            img_width: Image width
            img_height: Image height
            
        Returns:
            keypoints_3d: 3D keypoints [num_joints, 3]
        """
        # Handle keypoint format mismatch between MoveNet (17) and Human3.6M (32)
        if keypoints_2d.shape[0] != self.config['num_joints_2d']:
            # Pad or truncate keypoints to match model input
            target_joints = self.config['num_joints_2d']
            current_joints = keypoints_2d.shape[0]
            
            if current_joints < target_joints:
                # Pad with zeros
                padded_keypoints = np.zeros((target_joints, 2))
                padded_keypoints[:current_joints] = keypoints_2d
                keypoints_2d = padded_keypoints
            else:
                # Truncate
                keypoints_2d = keypoints_2d[:target_joints]
        
        # Normalize 2D keypoints
        keypoints_2d_norm = normalize_2d_keypoints(keypoints_2d, img_width, img_height)
        
        # Convert to tensor
        input_tensor = torch.FloatTensor(keypoints_2d_norm.flatten()).unsqueeze(0).to(self.device)
        
        # Forward pass
        with torch.no_grad():
            output_3d = self.model(input_tensor)
        
        # Reshape and denormalize
        output_3d_reshaped = output_3d.view(self.config['num_joints_3d'], 3).cpu().numpy()
        keypoints_3d = output_3d_reshaped * self.std_3d + self.mean_3d
        
        return keypoints_3d

class RealTimePoseDemo:
    """
    Real-time 3D pose estimation demo.
    """
    
    def __init__(self, model_path, config_path=None, camera_id=0, 
                 show_3d=True, save_video=False):
        """
        Initialize demo.
        
        Args:
            model_path: Path to 3D lifting model
            config_path: Path to config file
            camera_id: Camera device ID
            show_3d: Whether to show 3D visualization
            save_video: Whether to save output video
        """
        self.camera_id = camera_id
        self.show_3d = show_3d
        self.save_video = save_video
        
        # Initialize components
        self.pose_detector_2d = PoseDetector2D('movenet')
        self.pose_lifter_3d = Pose3DLifter(model_path, config_path)
        
        # Video capture
        self.cap = cv2.VideoCapture(camera_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_id}")
        
        # Video writer for saving
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.video_writer = cv2.VideoWriter(
                'pose_demo_output.avi', fourcc, 20.0, (640, 480)
            )
        
        # 3D visualization setup
        if show_3d:
            self._setup_3d_visualization()
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.avg_fps = 0
        
        print("Demo initialized successfully!")
        print("Press 'q' to quit, 's' to save screenshot")
    
    def _setup_3d_visualization(self):
        """Setup matplotlib 3D visualization."""
        plt.ion()  # Turn on interactive mode
        self.fig_3d = plt.figure(figsize=(8, 6))
        self.ax_3d = self.fig_3d.add_subplot(111, projection='3d')
        
        # Initialize empty plot elements
        self.scat_3d = self.ax_3d.scatter([], [], [], c='red', s=50)
        self.lines_3d = []
        
        # Set up the plot
        self.ax_3d.set_xlabel('X (mm)')
        self.ax_3d.set_ylabel('Y (mm)')
        self.ax_3d.set_zlabel('Z (mm)')
        self.ax_3d.set_title('3D Pose Estimation')
        
        plt.tight_layout()
    
    def _update_3d_visualization(self, keypoints_3d):
        """Update 3D visualization with new pose."""
        if not self.show_3d:
            return
        
        # Clear previous plot elements
        self.ax_3d.clear()
        
        # Plot joints
        self.ax_3d.scatter(keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2], 
                          c='red', s=50, alpha=0.8)
        
        # Plot connections (simplified for MoveNet keypoints)
        movenet_connections = [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
        ]
        
        for start_idx, end_idx in movenet_connections:
            if start_idx < len(keypoints_3d) and end_idx < len(keypoints_3d):
                start_point = keypoints_3d[start_idx]
                end_point = keypoints_3d[end_idx]
                
                self.ax_3d.plot([start_point[0], end_point[0]],
                               [start_point[1], end_point[1]], 
                               [start_point[2], end_point[2]], 
                               'b-', linewidth=2)
        
        # Set labels and title
        self.ax_3d.set_xlabel('X (mm)')
        self.ax_3d.set_ylabel('Y (mm)')
        self.ax_3d.set_zlabel('Z (mm)')
        self.ax_3d.set_title('Real-time 3D Pose')
        
        # Set axis limits for better visualization
        axis_range = 1000  # mm
        self.ax_3d.set_xlim([-axis_range, axis_range])
        self.ax_3d.set_ylim([-axis_range, axis_range])
        self.ax_3d.set_zlim([0, 2*axis_range])
        
        # Update display
        plt.pause(0.001)
    
    def _calculate_fps(self):
        """Calculate and update FPS."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:  # Update every second
            self.avg_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def run(self):
        """Run the real-time demo."""
        print("Starting real-time pose estimation...")
        print("Press 'q' to quit, 's' to save screenshot")
        
        try:
            while True:
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                start_time = time.time()
                
                # Detect 2D pose
                keypoints_2d, confidence = self.pose_detector_2d.detect_pose(frame)
                keypoints_2d_filtered, valid_mask = self.pose_detector_2d.filter_keypoints(
                    keypoints_2d, confidence, threshold=0.3
                )
                
                # Lift to 3D
                h, w = frame.shape[:2]
                keypoints_3d = self.pose_lifter_3d.lift_pose(keypoints_2d_filtered, w, h)
                
                # Draw 2D skeleton on frame
                # Define MoveNet connections for 17 keypoints
                movenet_connections = [
                    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
                    (5, 11), (6, 12), (11, 12),  # Torso
                    (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
                ]

                # Only draw joints that have sufficient confidence
                filtered_keypoints = keypoints_2d_filtered.copy()
                filtered_keypoints[~valid_mask] = [-1000, -1000]  # Move low-confidence joints off-screen

                frame_with_pose = draw_2d_skeleton(frame, filtered_keypoints, movenet_connections)
                
                # Add FPS and info to frame
                self._calculate_fps()
                inference_time = (time.time() - start_time) * 1000  # ms
                
                cv2.putText(frame_with_pose, f'FPS: {self.avg_fps:.1f}', 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame_with_pose, f'Inference: {inference_time:.1f}ms', 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(frame_with_pose, f'Valid joints: {valid_mask.sum()}/{len(valid_mask)}', 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Show 2D result
                cv2.imshow('2D Pose Detection', frame_with_pose)
                
                # Update 3D visualization
                if self.show_3d:
                    self._update_3d_visualization(keypoints_3d)
                
                # Save video if enabled
                if self.save_video:
                    self.video_writer.write(frame_with_pose)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # Save screenshot
                    timestamp = time.strftime("%Y%m%d_%H%M%S")
                    cv2.imwrite(f'pose_screenshot_{timestamp}.jpg', frame_with_pose)
                    print(f"Screenshot saved as pose_screenshot_{timestamp}.jpg")
                elif key == ord('r'):
                    # Reset 3D view
                    if self.show_3d:
                        self.ax_3d.view_init(elev=20, azim=45)
                
        except KeyboardInterrupt:
            print("\nStopping demo...")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources."""
        print("Cleaning up...")
        self.cap.release()
        if self.save_video:
            self.video_writer.release()
        cv2.destroyAllWindows()
        if self.show_3d:
            plt.close('all')
        print("Demo stopped.")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(description='Real-time 3D Pose Estimation Demo')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                        help='Path to trained 3D lifting model')
    parser.add_argument('--config', type=str, default='config/model_config.json',
                        help='Path to model configuration file')
    
    # Demo arguments
    parser.add_argument('--camera', type=int, default=0,
                        help='Camera device ID (default: 0)')
    parser.add_argument('--no-3d', action='store_true',
                        help='Disable 3D visualization (faster)')
    parser.add_argument('--save-video', action='store_true',
                        help='Save output video')
    parser.add_argument('--detector', type=str, default='movenet',
                        choices=['movenet', 'blazepose'],
                        help='2D pose detector to use')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Warning: Model file {args.model} not found!")
        print("Demo will run with randomly initialized weights.")
        print("To get a trained model, first run: python train.py")
        
        # Create dummy model file for demo
        os.makedirs(os.path.dirname(args.model), exist_ok=True)
    
    # Create demo instance
    demo = RealTimePoseDemo(
        model_path=args.model,
        config_path=args.config if os.path.exists(args.config) else None,
        camera_id=args.camera,
        show_3d=not args.no_3d,
        save_video=args.save_video
    )
    
    # Run demo
    demo.run()


if __name__ == '__main__':
    main()