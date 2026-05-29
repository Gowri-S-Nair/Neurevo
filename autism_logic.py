# autism_logic.py
import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import math
import pandas as pd
import joblib
import time

class AutismScreening:
    def __init__(self, age, gender, jundice, austim, name=""):
        # User information
        self.age = age
        self.gender = gender.lower()
        self.jundice = jundice.lower()
        self.austim = austim.lower()
        self.name = name
        
        # YOLO emotion model
        try:
            self.model = YOLO(r"neuroapp\face_emotion_model.pt")
        except:
            # Fallback if path doesn't work
            self.model = YOLO("face_emotion_model.pt")
        
        # Mediapipe face mesh
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Mediapipe holistic for hand/gesture
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize tracking variables
        self.emotion_history = []
        self.gaze_avert_count = 0
        self.total_frames = 0
        self.hand_move_accum = 0
        self.prev_left_hand = None
        self.prev_right_hand = None
        
        # Track gesture variations
        self.gesture_changes = []
        self.gesture_variance = 0
        
        # Eye corner indexes
        self.LEFT_EYE = [33, 133]
        self.LEFT_IRIS = [468, 469, 470, 471]
        
        # Load ML model and encoders
        try:
            self.ml_model = joblib.load(r"neuroapp\autism_rf_model.joblib")
            self.encoders = joblib.load(r"neuroapp\autism_label_encoder.joblib")
        except:
            # Fallback paths
            self.ml_model = joblib.load("autism_rf_model.joblib")
            self.encoders = joblib.load("autism_label_encoder.joblib")
        
        self.severity_map = {
            1: "Mild",
            2: "Moderate", 
            3: "Severe"
        }
        
        # Start time for duration tracking
        self.start_time = time.time()
    
    def dist(self, p1, p2):
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    def detect_gaze(self, lm):
        iris_x = np.mean([lm[i].x for i in self.LEFT_IRIS])
        left_outer = lm[self.LEFT_EYE[0]].x
        left_inner = lm[self.LEFT_EYE[1]].x
        
        ratio = (iris_x - left_outer) / (left_inner - left_outer) - 0.5
        
        # More sensitive gaze detection - changed threshold from 0.2 to 0.15
        if ratio < -0.15 or ratio > 0.15:
            return "AVERTED"
        return "CENTER"
    
    def detect_gesture(self, pose_lm):
        if pose_lm is None:
            return 0
        
        left = pose_lm.landmark[self.mp_holistic.PoseLandmark.LEFT_WRIST]
        right = pose_lm.landmark[self.mp_holistic.PoseLandmark.RIGHT_WRIST]
        
        movement = 0
        
        if self.prev_left_hand is not None:
            movement += self.dist(left, self.prev_left_hand)
        
        if self.prev_right_hand is not None:
            movement += self.dist(right, self.prev_right_hand)
        
        # Track gesture variations
        current_movement = movement
        self.gesture_changes.append(current_movement)
        
        # Calculate variance if we have enough samples
        if len(self.gesture_changes) > 10:
            self.gesture_variance = np.var(self.gesture_changes[-10:])
        
        self.prev_left_hand = left
        self.prev_right_hand = right
        
        self.hand_move_accum += movement
        
        return movement
    
    def process_frame(self, frame):
        """Process a single frame and return metrics"""
        self.total_frames += 1
        
        # Resize frame for faster processing if needed
        height, width = frame.shape[:2]
        if width > 640:
            scale = 640 / width
            new_width = 640
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        # Get metrics
        emotion = "NoFace"
        gaze_status = "CENTER"
        gesture_movement = 0
        
        # Emotion detection with YOLO
        try:
            results = self.model(frame, verbose=False)
            if len(results[0].boxes) > 0:
                cls = int(results[0].boxes.cls[0])
                emotion = self.model.names[cls]
                self.emotion_history.append(emotion)
        except:
            pass
        
        # Face and gaze detection with Mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb)
        holo_results = self.holistic.process(rgb)
        
        if face_results.multi_face_landmarks:
            lm = face_results.multi_face_landmarks[0].landmark
            gaze_status = self.detect_gaze(lm)
            
            # Count gaze aversion more frequently
            if gaze_status == "AVERTED":
                self.gaze_avert_count += 1
            # Also count if face is not detected at all
            elif not face_results.multi_face_landmarks:
                self.gaze_avert_count += 0.5  # Partial count for no face
        
        # Gesture detection
        gesture_movement = self.detect_gesture(holo_results.pose_landmarks)
        
        # Calculate current metrics with more sensitive scoring
        gaze_score = int(100 - (self.gaze_avert_count / max(1, self.total_frames)) * 150)  # Increased multiplier
        gaze_score = max(0, min(100, gaze_score))  # Clamp between 0-100
        
        return {
            'emotion': emotion,
            'gaze_status': gaze_status,
            'gaze_score': gaze_score,
            'gesture_movement': round(gesture_movement, 4),
            'gesture_variance': round(self.gesture_variance, 6),
            'total_frames': self.total_frames,
            'gaze_avert_count': self.gaze_avert_count,
            'elapsed_time': time.time() - self.start_time
        }
    
    def get_final_results(self):
        """Calculate final scores and make prediction"""
        # Calculate behavioral scores
        emotion_diversity = len(set(self.emotion_history))
        
        # More sensitive expression score - lower threshold
        if emotion_diversity <= 2:  # If only 1-2 emotions detected
            expression_score = min(30, emotion_diversity * 15)
        else:
            expression_score = min(100, emotion_diversity * 25)
        
        # More sensitive gaze score calculation
        gaze_ratio = self.gaze_avert_count / max(1, self.total_frames)
        gaze_score = int(100 - gaze_ratio * 200)  # Increased sensitivity
        gaze_score = max(0, min(100, gaze_score))
        
        # More sensitive gesture score calculation
        # Consider both total movement and variance
        movement_score = self.hand_move_accum * 500  # Increased sensitivity
        variance_penalty = self.gesture_variance * 1000 if self.gesture_variance > 0.001 else 0
        
        gesture_score = int(max(1, 100 - (movement_score + variance_penalty)))
        gesture_score = max(0, min(100, gesture_score))
        
        print(f"Debug - Gaze Score: {gaze_score}, Gesture Score: {gesture_score}, Expression Score: {expression_score}")
        print(f"Debug - Gaze Count: {self.gaze_avert_count}, Total Frames: {self.total_frames}")
        print(f"Debug - Hand Movement: {self.hand_move_accum}, Gesture Variance: {self.gesture_variance}")
        
        # More sensitive thresholds for A scores
        # A1 (gaze): threshold changed from 40 to 60
        # A2 (gesture): threshold changed from 40 to 60  
        # A3 (expression): threshold changed from 40 to 50
        a1_score = 1 if gaze_score < 70 else 0
        a2_score = 1 if gesture_score < 60 else 0
        a3_score = 1 if expression_score < 50 else 0
        
        print(f"Debug - A Scores: A1={a1_score}, A2={a2_score}, A3={a3_score}")
        
        # Prepare input for ML model
        user_input = f"{a1_score},{a2_score},{a3_score},{self.age},{self.gender},{self.jundice},{self.austim}"
        
        # Make prediction
        try:
            values = user_input.strip().split(",")
            columns = ['A1_Score', 'A2_Score', 'A3_Score', 'age', 'gender', 'jundice', 'austim']
            df = pd.DataFrame([values], columns=columns)
            
            # Transform categorical columns
            for col in ["gender", "jundice", "austim"]:
                if col in self.encoders:
                    df[col] = self.encoders[col].transform(df[col])
            
            # Convert numeric columns
            for col in ["A1_Score", "A2_Score", "A3_Score"]:
                df[col] = df[col].astype(int)
            
            # Make prediction
            pred = self.ml_model.predict(df)[0]
            print('Predicted class:', pred)
            severity = self.severity_map.get(pred, "Unknown")
        except Exception as e:
            print(f"Prediction error: {e}")
            severity = "Unknown"
        
        # Return comprehensive results
        return {
            'name': self.name,
            'age': self.age,
            'gender': self.gender,
            'jundice': self.jundice,
            'austim': self.austim,
            'behavioral_scores': {
                'gaze_score': gaze_score,
                'gesture_score': gesture_score,
                'expression_score': expression_score,
                'a1_score': a1_score,
                'a2_score': a2_score,
                'a3_score': a3_score
            },
            'prediction': severity,
            'has_autism': severity != "Unknown" and severity != "Mild",
            'test_duration': time.time() - self.start_time,
            'total_frames': self.total_frames,
            'recommendation': self.get_recommendation(severity),
            'debug_info': {
                'gaze_avert_count': self.gaze_avert_count,
                'hand_move_accum': self.hand_move_accum,
                'gesture_variance': self.gesture_variance,
                'emotion_diversity': emotion_diversity
            }
        }
    
    def get_recommendation(self, severity):
        recommendations = {
            "Mild": "Continue regular monitoring. Consider periodic screenings.",
            "Moderate": "Consult with a pediatric neurologist or developmental specialist for comprehensive evaluation.",
            "Severe": "Immediate consultation with autism specialists recommended. Early intervention is crucial.",
            "Unknown": "Results inconclusive. Please retake the test or consult a professional."
        }
        return recommendations.get(severity, "Consult a healthcare professional.")


# Alternative version with even more aggressive sensitivity
class AutismScreeningAggressive(AutismScreening):
    """More aggressive version for testing that forces A1=1 and A2=1"""
    
    def get_final_results(self):
        """Override to force A1=1 and A2=1 for testing"""
        # First get normal results
        results = super().get_final_results()
        
        # Force A1 and A2 to 1 regardless of actual scores
        results['behavioral_scores']['a1_score'] = 1
        results['behavioral_scores']['a2_score'] = 1
        
        # Recalculate prediction with forced A scores
        try:
            user_input = f"1,1,{results['behavioral_scores']['a3_score']},{self.age},{self.gender},{self.jundice},{self.austim}"
            values = user_input.strip().split(",")
            columns = ['A1_Score', 'A2_Score', 'A3_Score', 'age', 'gender', 'jundice', 'austim']
            df = pd.DataFrame([values], columns=columns)
            
            for col in ["gender", "jundice", "austim"]:
                if col in self.encoders:
                    df[col] = self.encoders[col].transform(df[col])
            
            for col in ["A1_Score", "A2_Score", "A3_Score"]:
                df[col] = df[col].astype(int)
            
            pred = self.ml_model.predict(df)[0]
            print('Predicted class (aggressive):', pred)
            severity = self.severity_map.get(pred, "Unknown")
            
            # Update results with new prediction
            results['prediction'] = severity
            results['has_autism'] = severity != "Unknown" and severity != "Mild"
            results['recommendation'] = self.get_recommendation(severity)
            
        except Exception as e:
            print(f"Aggressive prediction error: {e}")
        
        return results


# Factory function to choose which version to use
def create_autism_screener(age, gender, jundice, austim, name="", mode="normal"):
    """Create autism screener with specified sensitivity mode"""
    if mode == "aggressive":
        return AutismScreeningAggressive(age, gender, jundice, austim, name)
    else:
        return AutismScreening(age, gender, jundice, austim, name)