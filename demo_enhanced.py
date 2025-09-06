"""
Enhanced real-time 3D pose estimation demo with pose assessment.
Integrates with your existing MPI-INF-3DHP project.
"""

import cv2
import numpy as np
import torch
import argparse
import time
import os
import sys

# Your existing imports (adjust paths as needed)
from model import create_model  # Your existing model
from utils import load_dataset_stats, denormalize_poses  # Your existing utils
import tensorflow as tf
import tensorflow_hub as hub

# New pose assessment import
from pose_analyzer import PoseAnalyzer, PostureType

class EnhancedPoseDemo:
    """Enhanced demo with pose assessment integration"""
    
    def __init__(self, model_path: str, stats_path: str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load your trained 3D pose model
        self.pose_model = self._load_3d_model(model_path)
        
        # Load dataset statistics for denormalization
        self.dataset_stats = self._load_stats(stats_path)
        
        # Load 2D pose detector (same as your existing demo)
        self.detector_2d = self._load_2d_detector()
        
        # Initialize pose analyzer (NEW)
        self.pose_analyzer = PoseAnalyzer()
        
        # Current assessment mode
        self.current_posture = PostureType.T_POSE
        self.assessment_enabled = True
        
        # Performance tracking
        self.frame_times = []
        
        print("Enhanced pose demo initialized successfully!")
        print("Assessment features added to your existing pipeline.")
    
    def _load_3d_model(self, model_path: str):
        """Load your existing trained 3D pose lifting model"""
        try:
            # Adjust based on your model architecture
            # This should match your existing model creation
            model = create_model('martinez', 
                               num_joints_2d=17, 
                               num_joints_3d=17, 
                               hidden_dim=1024,
                               num_blocks=4,
                               dropout=0.25)
            
            # Load model weights
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                    
                model.to(self.device)
                model.eval()
                print(f"Loaded 3D model from: {model_path}")
            else:
                print(f"Model path not found: {model_path}")
                return None
                
            return model
        except Exception as e:
            print(f"Error loading 3D model: {e}")
            return None
    
    def _load_stats(self, stats_path: str):
        """Load dataset statistics for denormalization"""
        try:
            if stats_path and os.path.exists(stats_path):
                return load_dataset_stats(stats_path)
            else:
                # Default stats if not provided
                print("Using default normalization stats")
                return {
                    'mean_3d': np.zeros((17, 3)),
                    'std_3d': np.ones((17, 3))
                }
        except Exception as e:
            print(f"Error loading stats: {e}")
            return {'mean_3d': np.zeros((17, 3)), 'std_3d': np.ones((17, 3))}
    
    def _load_2d_detector(self):
        """Load 2D pose detector (same as your existing demo)"""
        try:
            model_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
            detector = hub.load(model_url)
            print("Loaded MoveNet 2D pose detector")
            return detector
        except Exception as e:
            print(f"Error loading 2D detector: {e}")
            return None
    
    def detect_2d_pose(self, frame: np.ndarray) -> np.ndarray:
        """Extract 2D keypoints (same as your existing method)"""
        if self.detector_2d is None:
            return None
        
        try:
            # Preprocess for MoveNet
            input_frame = cv2.resize(frame, (192, 192))
            input_frame = cv2.cvtColor(input_frame, cv2.COLOR_BGR2RGB)
            input_frame = tf.cast(input_frame, dtype=tf.int32)
            input_frame = tf.expand_dims(input_frame, axis=0)
            
            # Run detection
            outputs = self.detector_2d.signatures['serving_default'](input_frame)
            keypoints = outputs['output_0'].numpy()[0, 0, :, :]
            
            # Convert to pixel coordinates
            h, w = frame.shape[:2]
            keypoints[:, 0] *= h  # y
            keypoints[:, 1] *= w  # x
            keypoints = keypoints[:, [1, 0, 2]]  # [x, y, confidence]
            
            return keypoints
            
        except Exception as e:
            print(f"2D detection error: {e}")
            return None
    
    def lift_to_3d(self, keypoints_2d: np.ndarray) -> np.ndarray:
        """Convert 2D to 3D using your trained model (same as existing)"""
        if self.pose_model is None or keypoints_2d is None:
            return None
        
        try:
            # Preprocess 2D keypoints (adjust based on your preprocessing)
            pose_2d = keypoints_2d[:, :2].flatten()  # (34,)
            
            # Normalize if needed (adjust based on your method)
            # pose_2d = your_normalization_function(pose_2d)
            
            # Convert to tensor
            pose_tensor = torch.FloatTensor(pose_2d).unsqueeze(0).to(self.device)
            
            # 3D lifting
            with torch.no_grad():
                pose_3d = self.pose_model(pose_tensor)
                pose_3d = pose_3d.cpu().numpy()[0]
            
            # Denormalize and reshape
            pose_3d = pose_3d.reshape(17, 3)
            
            # Apply dataset statistics for denormalization
            if self.dataset_stats:
                mean_3d = self.dataset_stats['mean_3d']
                std_3d = self.dataset_stats['std_3d']
                pose_3d = pose_3d * std_3d + mean_3d
            
            return pose_3d
            
        except Exception as e:
            print(f"3D lifting error: {e}")
            return None
    
    def project_3d_to_2d(self, pose_3d: np.ndarray, frame_shape: tuple) -> np.ndarray:
        """Project 3D pose to 2D for visualization (same as your existing method)"""
        h, w = frame_shape[:2]
        
        # Simple orthographic projection (adjust based on your method)
        pose_2d = np.zeros((17, 2))
        
        # Scale and center
        scale = min(w, h) * 0.15
        center_x, center_y = w // 2, h // 2 + 50
        
        pose_2d[:, 0] = center_x + pose_3d[:, 0] * scale
        pose_2d[:, 1] = center_y - pose_3d[:, 2] * scale  # Flip Y
        
        return pose_2d
    
    def draw_basic_skeleton(self, frame: np.ndarray, keypoints_2d: np.ndarray) -> np.ndarray:
        """Draw basic green skeleton (your original method)"""
        connections = [
            (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
            (5, 11), (6, 12), (11, 12),  # Torso
            (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
        ]
        
        # Draw connections
        for j1, j2 in connections:
            if j1 < len(keypoints_2d) and j2 < len(keypoints_2d):
                pt1 = tuple(map(int, keypoints_2d[j1][:2]))
                pt2 = tuple(map(int, keypoints_2d[j2][:2]))
                cv2.line(frame, pt1, pt2, (0, 255, 0), 3)  # Green lines
        
        # Draw joints
        for i, point in enumerate(keypoints_2d):
            center = tuple(map(int, point[:2]))
            cv2.circle(frame, center, 5, (0, 255, 0), -1)
        
        return frame
    
    def draw_ui_controls(self, frame: np.ndarray) -> np.ndarray:
        """Draw UI controls and information"""
        h, w = frame.shape[:2]
        
        # Mode indicator (top center)
        mode_text = f"Mode: {self.current_posture.value.upper()}"
        status_text = "ASSESSMENT ON" if self.assessment_enabled else "ASSESSMENT OFF"
        
        cv2.putText(frame, mode_text, (w//2 - 100, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, status_text, (w//2 - 80, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                   (0, 255, 0) if self.assessment_enabled else (0, 0, 255), 1)
        
        # FPS (top right)
        if len(self.frame_times) > 0:
            fps = 1.0 / np.mean(self.frame_times[-10:])
            cv2.putText(frame, f"FPS: {fps:.1f}", (w - 120, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Controls (bottom)
        controls = [
            "Q: Quit | A: Toggle Assessment | T: T-Pose | S: Squat | P: Push-up",
            "SPACE: Pause | R: Reset | H: Help"
        ]
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - 70), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        for i, control_text in enumerate(controls):
            cv2.putText(frame, control_text, (10, h - 45 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run_demo(self, camera_id: int = 0):
        """Main demo loop with pose assessment integration"""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Enhanced pose demo started!")
        print(f"Current mode: {self.current_posture.value}")
        print("Controls:")
        print("  Q: Quit")
        print("  A: Toggle pose assessment on/off")
        print("  T: Switch to T-Pose mode")
        print("  S: Switch to Squat mode")
        print("  P: Switch to Push-up mode")
        print("  SPACE: Pause/Resume")
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    break
                
                start_time = time.time()
                frame = cv2.flip(frame, 1)  # Mirror effect
                
                # Step 1: 2D pose detection (your existing pipeline)
                keypoints_2d = self.detect_2d_pose(frame)
                
                if keypoints_2d is not None:
                    # Step 2: 3D pose lifting (your existing pipeline)
                    keypoints_3d = self.lift_to_3d(keypoints_2d)
                    
                    if keypoints_3d is not None:
                        # Step 3: Project 3D back to 2D for drawing
                        projected_2d = self.project_3d_to_2d(keypoints_3d, frame.shape)
                        
                        if self.assessment_enabled:
                            # NEW: Pose assessment step
                            analysis = self.pose_analyzer.analyze_pose(
                                keypoints_3d, self.current_posture
                            )
                            
                            # NEW: Draw skeleton with color-coded feedback
                            frame = self.pose_analyzer.draw_skeleton_with_feedback(
                                frame, projected_2d, analysis
                            )
                            
                            # NEW: Draw assessment overlay
                            frame = self.pose_analyzer.draw_feedback_overlay(frame, analysis)
                        else:
                            # Original: Draw basic green skeleton
                            frame = self.draw_basic_skeleton(frame, projected_2d)
                
                # Track performance
                frame_time = time.time() - start_time
                self.frame_times.append(frame_time)
                if len(self.frame_times) > 30:
                    self.frame_times.pop(0)
            
            # Draw UI
            frame = self.draw_ui_controls(frame)
            
            # Display frame
            cv2.imshow('Enhanced 3D Pose Estimation', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord('a'):  # Toggle assessment
                self.assessment_enabled = not self.assessment_enabled
                status = "ON" if self.assessment_enabled else "OFF"
                print(f"Pose assessment: {status}")
            elif key == ord('t'):  # T-Pose mode
                self.current_posture = PostureType.T_POSE
                print("Switched to T-Pose assessment")
            elif key == ord('s'):  # Squat mode
                self.current_posture = PostureType.SQUAT
                print("Switched to Squat assessment")
            elif key == ord('p'):  # Push-up mode
                self.current_posture = PostureType.PUSHUP_UP
                print("Switched to Push-up assessment")
            elif key == ord(' '):  # Pause
                paused = not paused
                print(f"Demo {'paused' if paused else 'resumed'}")
            elif key == ord('h'):  # Help
                self.print_help()
        
        cap.release()
        cv2.destroyAllWindows()
        print("Demo ended")
    
    def print_help(self):
        """Print help information"""
        print("\n" + "="*50)
        print("ENHANCED 3D POSE ESTIMATION DEMO")
        print("="*50)
        print("POSE ASSESSMENT MODES:")
        print("  T-Pose: Stand with arms extended horizontally")
        print("  Squat: Squat with thighs parallel to ground")
        print("  Push-up: High plank position")
        print()
        print("FEEDBACK COLORS:")
        print("  GREEN: Perfect form (85%+ score)")
        print("  YELLOW: Good form (70-84% score)")
        print("  ORANGE: Needs work (50-69% score)")
        print("  RED: Incorrect form (<50% score)")
        print()
        print("CONTROLS:")
        print("  Q/ESC: Quit demo")
        print("  A: Toggle assessment ON/OFF")
        print("  T: T-Pose mode")
        print("  S: Squat mode")  
        print("  P: Push-up mode")
        print("  SPACE: Pause/Resume")
        print("  H: Show this help")
        print("="*50)

def main():
    parser = argparse.ArgumentParser(description='Enhanced 3D Pose Estimation Demo')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to your trained 3D pose model (.pth file)')
    parser.add_argument('--stats', type=str, default=None,
                       help='Path to dataset statistics JSON file')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera device ID')
    parser.add_argument('--no_assessment', action='store_true',
                       help='Start with assessment disabled')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please provide the path to your trained .pth model file")
        return
    
    try:
        # Initialize demo
        demo = EnhancedPoseDemo(args.model, args.stats)
        
        # Disable assessment if requested
        if args.no_assessment:
            demo.assessment_enabled = False
            print("Started with pose assessment disabled")
        
        # Run demo
        demo.run_demo(args.camera)
        
    except KeyboardInterrupt:
        print("\nDemo interrupted by user")
    except Exception as e:
        print(f"Error running demo: {e}")
        print("Make sure your model file and dependencies are correct")

if __name__ == "__main__":
    main()