import numpy as np
import cv2
from typing import Dict, List, Tuple
from enum import Enum

class PostureType(Enum):
    T_POSE = "t_pose"
    SQUAT = "squat"
    PUSHUP_UP = "pushup_up"

class PoseAnalyzer:
    """
    Pose analysis for MPI-INF-3DHP 17-joint format.
    Compatible with your existing 3D pose estimation pipeline.
    """
    
    def __init__(self):
        # MPI-INF-3DHP joint indices (17 joints)
        self.joint_names = {
            0: 'nose', 1: 'left_eye', 2: 'right_eye', 3: 'left_ear', 4: 'right_ear',
            5: 'left_shoulder', 6: 'right_shoulder', 7: 'left_elbow', 8: 'right_elbow',
            9: 'left_wrist', 10: 'right_wrist', 11: 'left_hip', 12: 'right_hip',
            13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle'
        }
        
        # Skeleton connections for drawing
        self.skeleton_connections = [
            (0, 1), (0, 2), (1, 3), (2, 4),  # Head
            (5, 6),  # Shoulders
            (5, 7), (7, 9),  # Left arm
            (6, 8), (8, 10),  # Right arm
            (5, 11), (6, 12),  # Torso
            (11, 12),  # Hips
            (11, 13), (13, 15),  # Left leg
            (12, 14), (14, 16),  # Right leg
        ]
        
        # Color definitions
        self.colors = {
            'perfect': (0, 255, 0),      # Green
            'good': (0, 255, 255),       # Yellow
            'needs_work': (0, 165, 255), # Orange
            'incorrect': (0, 0, 255),    # Red
            'default': (255, 255, 255)   # White
        }
        
        # Pose definitions
        self.pose_definitions = self._define_poses()
    
    def _define_poses(self) -> Dict:
        """Define target poses with required angles"""
        return {
            PostureType.T_POSE: {
                'name': 'T-Pose',
                'angles': [
                    # Left arm should be straight (shoulder-elbow-wrist ~180°)
                    {'joints': [5, 7, 9], 'target': 180.0, 'tolerance': 20.0, 'name': 'left_arm'},
                    # Right arm should be straight
                    {'joints': [6, 8, 10], 'target': 180.0, 'tolerance': 20.0, 'name': 'right_arm'},
                    # Left shoulder angle (hip-shoulder-elbow ~90°)
                    {'joints': [11, 5, 7], 'target': 90.0, 'tolerance': 25.0, 'name': 'left_shoulder'},
                    # Right shoulder angle
                    {'joints': [12, 6, 8], 'target': 90.0, 'tolerance': 25.0, 'name': 'right_shoulder'},
                ],
                'instructions': [
                    "Stand upright with arms extended horizontally",
                    "Keep arms straight and parallel to ground",
                    "Maintain level shoulders"
                ]
            },
            
            PostureType.SQUAT: {
                'name': 'Squat',
                'angles': [
                    # Left knee angle (~90° for proper squat)
                    {'joints': [11, 13, 15], 'target': 90.0, 'tolerance': 20.0, 'name': 'left_knee'},
                    # Right knee angle
                    {'joints': [12, 14, 16], 'target': 90.0, 'tolerance': 20.0, 'name': 'right_knee'},
                    # Back straightness (shoulder-hip-knee)
                    {'joints': [5, 11, 13], 'target': 160.0, 'tolerance': 25.0, 'name': 'back'},
                ],
                'instructions': [
                    "Squat until thighs are parallel to ground",
                    "Keep back straight",
                    "Knees should be at 90 degrees"
                ]
            },
            
            PostureType.PUSHUP_UP: {
                'name': 'Push-up Position',
                'angles': [
                    # Arms straight
                    {'joints': [5, 7, 9], 'target': 180.0, 'tolerance': 15.0, 'name': 'left_arm'},
                    {'joints': [6, 8, 10], 'target': 180.0, 'tolerance': 15.0, 'name': 'right_arm'},
                    # Body straight (shoulder-hip-knee)
                    {'joints': [5, 11, 13], 'target': 180.0, 'tolerance': 20.0, 'name': 'body_line'},
                ],
                'instructions': [
                    "Keep arms fully extended",
                    "Maintain straight body line",
                    "Core engaged"
                ]
            }
        }
    
    def calculate_angle_3d(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """Calculate 3D angle between three points"""
        try:
            # Vectors from p2 to p1 and p2 to p3
            v1 = p1 - p2
            v2 = p3 - p2
            
            # Calculate angle using dot product
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            
            angle = np.arccos(cos_angle)
            return np.degrees(angle)
        except:
            return 0.0
    
    def analyze_pose(self, keypoints_3d: np.ndarray, posture_type: PostureType) -> Dict:
        """
        Analyze pose against target posture
        
        Args:
            keypoints_3d: (17, 3) array of 3D joint coordinates from your model
            posture_type: Target posture to analyze
            
        Returns:
            Analysis results with colors and corrections
        """
        if keypoints_3d.shape != (17, 3):
            return self._empty_analysis(posture_type)
        
        pose_def = self.pose_definitions[posture_type]
        
        results = {
            'posture_name': pose_def['name'],
            'overall_score': 0.0,
            'joint_colors': {},
            'connection_colors': {},
            'corrections': [],
            'instructions': pose_def['instructions']
        }
        
        # Initialize all joints as default color
        for i in range(17):
            results['joint_colors'][i] = self.colors['default']
        
        # Initialize all connections as default color
        for connection in self.skeleton_connections:
            results['connection_colors'][connection] = self.colors['default']
        
        scores = []
        
        # Analyze each required angle
        for angle_def in pose_def['angles']:
            try:
                j1, j2, j3 = angle_def['joints']
                
                # Get 3D points
                p1 = keypoints_3d[j1]
                p2 = keypoints_3d[j2]
                p3 = keypoints_3d[j3]
                
                # Calculate current angle
                current_angle = self.calculate_angle_3d(p1, p2, p3)
                target_angle = angle_def['target']
                tolerance = angle_def['tolerance']
                
                # Calculate score for this angle
                angle_diff = abs(current_angle - target_angle)
                
                if angle_diff <= tolerance * 0.5:
                    color_key = 'perfect'
                    score = 100.0
                elif angle_diff <= tolerance:
                    color_key = 'good'
                    score = 80.0
                elif angle_diff <= tolerance * 1.5:
                    color_key = 'needs_work'
                    score = 60.0
                else:
                    color_key = 'incorrect'
                    score = 30.0
                
                scores.append(score)
                color = self.colors[color_key]
                
                # Color the relevant joints
                for joint_idx in angle_def['joints']:
                    results['joint_colors'][joint_idx] = color
                
                # Color relevant connections
                for connection in self.skeleton_connections:
                    if connection[0] in angle_def['joints'] and connection[1] in angle_def['joints']:
                        results['connection_colors'][connection] = color
                
                # Generate correction if needed
                if score < 85:
                    correction = self._generate_correction(angle_def, current_angle, target_angle)
                    if correction:
                        results['corrections'].append(correction)
                        
            except Exception as e:
                continue
        
        # Calculate overall score
        if scores:
            results['overall_score'] = np.mean(scores)
        
        return results
    
    def _generate_correction(self, angle_def: Dict, current: float, target: float) -> str:
        """Generate human-readable correction"""
        name = angle_def['name']
        diff = target - current
        
        corrections = {
            'left_arm': f"Left arm: {'straighten more' if diff > 0 else 'bend slightly'} (need {target:.0f}°)",
            'right_arm': f"Right arm: {'straighten more' if diff > 0 else 'bend slightly'} (need {target:.0f}°)",
            'left_shoulder': f"Left shoulder: {'raise arm higher' if diff > 0 else 'lower arm'} ({target:.0f}°)",
            'right_shoulder': f"Right shoulder: {'raise arm higher' if diff > 0 else 'lower arm'} ({target:.0f}°)",
            'left_knee': f"Left knee: {'squat deeper' if diff < 0 else 'squat less deep'} ({target:.0f}°)",
            'right_knee': f"Right knee: {'squat deeper' if diff < 0 else 'squat less deep'} ({target:.0f}°)",
            'back': f"Back: {'straighten more' if diff > 0 else 'lean forward less'} ({target:.0f}°)",
            'body_line': f"Body alignment: {'straighten body line' if diff > 0 else 'adjust posture'}"
        }
        
        return corrections.get(name, f"Adjust {name}: need {target:.0f}° (currently {current:.0f}°)")
    
    def _empty_analysis(self, posture_type: PostureType) -> Dict:
        """Return empty analysis for invalid input"""
        return {
            'posture_name': self.pose_definitions[posture_type]['name'],
            'overall_score': 0.0,
            'joint_colors': {i: self.colors['default'] for i in range(17)},
            'connection_colors': {conn: self.colors['default'] for conn in self.skeleton_connections},
            'corrections': ["Invalid pose data"],
            'instructions': self.pose_definitions[posture_type]['instructions']
        }
    
    def draw_skeleton_with_feedback(self, frame: np.ndarray, keypoints_2d: np.ndarray, 
                                  analysis: Dict) -> np.ndarray:
        """
        Draw skeleton with color-coded feedback
        
        Args:
            frame: OpenCV frame
            keypoints_2d: (17, 2) array of 2D joint coordinates for drawing
            analysis: Analysis results from analyze_pose()
            
        Returns:
            Frame with color-coded skeleton
        """
        if keypoints_2d.shape[0] != 17:
            return frame
        
        # Draw skeleton connections with feedback colors
        for connection in self.skeleton_connections:
            j1, j2 = connection
            if j1 < len(keypoints_2d) and j2 < len(keypoints_2d):
                pt1 = tuple(map(int, keypoints_2d[j1][:2]))
                pt2 = tuple(map(int, keypoints_2d[j2][:2]))
                
                # Get color from analysis
                color = analysis['connection_colors'].get(connection, self.colors['default'])
                
                # Draw line
                cv2.line(frame, pt1, pt2, color, 4)
        
        # Draw joints with feedback colors
        for i, point in enumerate(keypoints_2d):
            if i < len(keypoints_2d):
                center = tuple(map(int, point[:2]))
                color = analysis['joint_colors'].get(i, self.colors['default'])
                
                # Draw filled circle
                cv2.circle(frame, center, 6, color, -1)
                # Draw white outline
                cv2.circle(frame, center, 6, (255, 255, 255), 2)
        
        return frame
    
    def draw_feedback_overlay(self, frame: np.ndarray, analysis: Dict) -> np.ndarray:
        """Draw text feedback overlay"""
        h, w = frame.shape[:2]
        
        # Score panel (top left)
        score = analysis['overall_score']
        if score >= 85:
            score_color = self.colors['perfect']
            status = "EXCELLENT"
        elif score >= 70:
            score_color = self.colors['good'] 
            status = "GOOD"
        elif score >= 50:
            score_color = self.colors['needs_work']
            status = "NEEDS WORK"
        else:
            score_color = self.colors['incorrect']
            status = "INCORRECT"
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (300, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Text
        cv2.putText(frame, f"Pose: {analysis['posture_name']}", 
                   (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Score: {score:.0f}% - {status}", 
                   (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, score_color, 2)
        
        # Corrections panel (right side)
        corrections = analysis['corrections'][:4]  # Show max 4
        if corrections:
            panel_x = w - 400
            panel_height = len(corrections) * 25 + 50
            
            cv2.rectangle(frame, (panel_x, 10), (w - 10, 10 + panel_height), (0, 0, 0), -1)
            cv2.rectangle(frame, (panel_x, 10), (w - 10, 10 + panel_height), (100, 100, 100), 2)
            
            cv2.putText(frame, "CORRECTIONS:", (panel_x + 10, 35), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            for i, correction in enumerate(corrections):
                cv2.putText(frame, f"• {correction}", (panel_x + 10, 60 + i * 25), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return frame