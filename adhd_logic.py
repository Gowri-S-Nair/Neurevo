import cv2
import mediapipe as mp
import time
import math
import numpy as np
import logging


# Setup logging
logger = logging.getLogger(__name__)

class ADHDTracker:
    def __init__(self):
        # Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        # Holistic for body tracking
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Correct eye landmarks for blink detection (from the provided code)
        self.LEFT_EYE_IDXS = [33, 160, 158, 133, 153, 144]
        self.RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]
        self.EAR_THRESHOLD = 0.21  # Standard EAR threshold for blink detection
        
        # Iris landmarks for gaze detection
        self.LEFT_IRIS = [468, 469, 470, 471]
        self.LEFT_EYE_CORNERS = [33, 133]

        # ADHD Metrics
        self.total_frames = 0
        self.offscreen_frames = 0
        self.gaze_switch_count = 0
        self.last_gaze = "CENTER"

        # Blink tracking (from provided code)
        self.blink_start = None  # Timestamp when blink started
        self.blink_count = 0
        self.blink_durations = []  # Store blink durations for analysis
        self.ear_values = []  # Store EAR values
        self.last_ear = 0.25  # Default EAR value
        self.start_time = time.time()
        
        # Frame-based blink tracking
        self.blink_frames = 0  # Frames where eyes are closed
        self.consecutive_blink_frames = 0  # For tracking blink duration in frames

        # Accumulated movement
        self.head_move_accum = 0.0
        self.upper_body_accum = 0.0
        self.eye_jitter_accum = 0.0

        # Last positions for movement/jitter
        self.prev_nose = None
        self.prev_shoulders = None
        self.prev_iris_center = None
        
        # For storing metrics
        self.attention_scores = []
        self.blink_rates = []
        self.blink_history = []  # Store detailed blink info

    # --------------------------
    # Utility Helpers
    # --------------------------
    def distance(self, p1, p2):
        """Euclidean distance between two Mediapipe landmarks."""
        return math.dist((p1.x, p1.y), (p2.x, p2.y))

    def get_center(self, lm, ids):
        xs = [lm[i].x for i in ids]
        ys = [lm[i].y for i in ids]
        return np.mean(xs), np.mean(ys)

    # --------------------------
    # BLINK DETECTION (from provided code)
    # --------------------------
    def eye_aspect_ratio(self, landmarks, indices):
        """Calculate Eye Aspect Ratio - exact method from provided code"""
        pts = [landmarks[i] for i in indices]
        vertical = self.distance(pts[1], pts[5]) + self.distance(pts[2], pts[4])
        horizontal = self.distance(pts[0], pts[3]) * 2.0
        return (vertical / horizontal) if horizontal else 0.0

    def detect_blink(self, left_ear, right_ear):
        """Enhanced blink detection based on provided code logic"""
        ear = (left_ear + right_ear) / 2.0
        self.last_ear = ear
        self.ear_values.append(ear)
        
        now_ms = time.time() * 1000  # Current time in milliseconds
        
        # Check if eyes are closed (EAR below threshold)
        if ear < self.EAR_THRESHOLD:
            # Start tracking blink if not already tracking
            if self.blink_start is None:
                self.blink_start = now_ms
            
            # Count as blink frame
            self.blink_frames += 1
            self.consecutive_blink_frames += 1
            
            return True, ear
            
        else:
            # Eyes are open
            if self.blink_start is not None:
                # Blink just ended
                duration = now_ms - self.blink_start
                
                # Count as valid blink if duration is reasonable (100-400ms)
                if 100 <= duration <= 400:
                    self.blink_count += 1
                    self.blink_durations.append(duration)
                    self.blink_history.append({
                        'timestamp': time.time(),
                        'duration_ms': duration,
                        'ear': ear
                    })
                    logger.info(f"Blink detected! Total: {self.blink_count}, Duration: {duration:.0f}ms")
                
                # Reset blink tracking
                self.blink_start = None
                self.consecutive_blink_frames = 0
            
            return False, ear

    # --------------------------
    # Gaze Detection
    # --------------------------
    def compute_gaze(self, lm):
        """Calculate gaze direction"""
        try:
            iris_x, iris_y = self.get_center(lm, self.LEFT_IRIS)
            left_outer = lm[self.LEFT_EYE_CORNERS[0]].x
            left_inner = lm[self.LEFT_EYE_CORNERS[1]].x

            if abs(left_inner - left_outer) < 0.001:
                return "CENTER", 0

            horiz_ratio = (iris_x - left_outer) / (left_inner - left_outer) - 0.5

            if horiz_ratio < -0.15:
                return "LEFT", horiz_ratio
            elif horiz_ratio > 0.15:
                return "RIGHT", horiz_ratio
            else:
                return "CENTER", horiz_ratio
        except:
            return "CENTER", 0

    # --------------------------
    # Head Movement
    # --------------------------
    def compute_head_movement(self, lm):
        if len(lm) < 2:
            return 0
            
        nose = lm[1]

        if self.prev_nose is None:
            self.prev_nose = nose
            return 0

        move = self.distance(nose, self.prev_nose)
        self.prev_nose = nose
        self.head_move_accum += move

        return move

    # --------------------------
    # Upper Body Movement
    # --------------------------
    def compute_upper_body_movement(self, pose):
        if pose is None or len(pose.landmark) < 24:
            return 0

        lm = pose.landmark
        shoulders = [
            lm[self.mp_holistic.PoseLandmark.LEFT_SHOULDER],
            lm[self.mp_holistic.PoseLandmark.RIGHT_SHOULDER]
        ]

        if self.prev_shoulders is None:
            self.prev_shoulders = shoulders
            return 0

        move = (
            self.distance(shoulders[0], self.prev_shoulders[0]) +
            self.distance(shoulders[1], self.prev_shoulders[1])
        ) / 2

        self.upper_body_accum += move
        self.prev_shoulders = shoulders

        return move

    # --------------------------
    # Eye Jitter (micro movements)
    # --------------------------
    def compute_jitter(self, iris_center):
        if self.prev_iris_center is None:
            self.prev_iris_center = iris_center
            return 0

        jitter = math.sqrt(
            (iris_center[0] - self.prev_iris_center[0]) ** 2 +
            (iris_center[1] - self.prev_iris_center[1]) ** 2
        )

        self.eye_jitter_accum += jitter
        self.prev_iris_center = iris_center

        return jitter

    # --------------------------
    # FINAL ADHD ATTENTION SCORE
    # --------------------------
    def compute_attention_score(self):
        if self.total_frames == 0:
            return 50.0
            
        offscreen_ratio = self.offscreen_frames / self.total_frames
        gaze_instability = self.gaze_switch_count / self.total_frames
        
        # Calculate blink ratio (frames with eyes closed / total frames)
        blink_ratio = self.blink_frames / self.total_frames if self.total_frames > 0 else 0
        
        # Calculate average blink rate per minute
        elapsed_time = time.time() - self.start_time
        blink_rate = (self.blink_count / elapsed_time) * 60 if elapsed_time > 0 else 0
        
        # Simplified calculation with proper limits
        score = 100
        
        # Apply penalties with limits
        score -= min(offscreen_ratio * 60, 60)  # Max 60
        score -= min(gaze_instability * 50, 50)  # Max 50
        score -= min(blink_ratio * 100, 30)      # Max 30
        score -= min(blink_rate * 0.5, 20)       # Max 20 (rate/2)
        score -= min(self.head_move_accum * 100, 25)  # Max 25
        score -= min(self.upper_body_accum * 80, 20)  # Max 20
        score -= min(self.eye_jitter_accum * 150, 25) # Max 25

        # Decay accumulated movements
        self.head_move_accum *= 0.97
        self.upper_body_accum *= 0.97
        self.eye_jitter_accum *= 0.97

        return max(1, min(100, score))

    # --------------------------
    # FRAME PROCESSOR
    # --------------------------
    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_result = self.face_mesh.process(rgb)
        body_result = self.holistic.process(rgb)

        self.total_frames += 1

        if not face_result.multi_face_landmarks:
            # No face detected
            self.offscreen_frames += 1
            
            # Calculate blink rate even without face
            elapsed_time = time.time() - self.start_time
            blink_rate = (self.blink_count / elapsed_time) * 60 if elapsed_time > 0 else 0
            
            return {
                "attention_score": 30.0,  # Lower score when no face
                "blink_rate": round(blink_rate, 2),
                "gaze_instability": round(self.gaze_switch_count / max(1, self.total_frames), 3),
                "head_movement": round(self.head_move_accum, 3),
                "body_movement": round(self.upper_body_accum, 3),
                "eye_jitter": round(self.eye_jitter_accum, 3),
                "offscreen_ratio": round(self.offscreen_frames / max(1, self.total_frames), 3),
                "total_blinks": self.blink_count,
                "blink_frames": self.blink_frames,
                "ear": 0.25,
                "gaze_direction": "NONE",
                "frame_number": self.total_frames,
                "is_blinking": False,
                "blink_ratio": round(self.blink_frames / max(1, self.total_frames), 3),
                "elapsed_time": round(time.time() - self.start_time, 2)
            }

        lm = face_result.multi_face_landmarks[0].landmark

        # ---- Blink Detection (using provided code method) ----
        left_ear = self.eye_aspect_ratio(lm, self.LEFT_EYE_IDXS)
        right_ear = self.eye_aspect_ratio(lm, self.RIGHT_EYE_IDXS)
        is_blinking, avg_ear = self.detect_blink(left_ear, right_ear)

        # ---- Gaze ----
        gaze, horiz_val = self.compute_gaze(lm)

        if gaze != "CENTER":
            self.offscreen_frames += 1

        if gaze != self.last_gaze:
            self.gaze_switch_count += 1
            self.last_gaze = gaze

        # ---- Movements ----
        head_move = self.compute_head_movement(lm)
        body_move = self.compute_upper_body_movement(body_result.pose_landmarks)
        iris_center = self.get_center(lm, self.LEFT_IRIS)
        jitter = self.compute_jitter(iris_center)

        # ---- Final score ----
        score = self.compute_attention_score()
        
        # Calculate blink metrics
        elapsed_time = time.time() - self.start_time
        blink_rate = (self.blink_count / elapsed_time) * 60 if elapsed_time > 0 else 0
        blink_ratio = self.blink_frames / self.total_frames if self.total_frames > 0 else 0
        
        # Store for final metrics
        self.attention_scores.append(score)
        self.blink_rates.append(blink_rate)

        return {
            "attention_score": round(score, 2),
            "blink_rate": round(blink_rate, 2),
            "blink_ratio": round(blink_ratio, 3),
            "gaze_instability": round(self.gaze_switch_count / max(1, self.total_frames), 3),
            "head_movement": round(self.head_move_accum, 3),
            "body_movement": round(self.upper_body_accum, 3),
            "eye_jitter": round(self.eye_jitter_accum, 3),
            "offscreen_ratio": round(self.offscreen_frames / max(1, self.total_frames), 3),
            "total_blinks": self.blink_count,
            "blink_frames": self.blink_frames,
            "ear": round(avg_ear, 3),
            "left_ear": round(left_ear, 3),
            "right_ear": round(right_ear, 3),
            "gaze_direction": gaze,
            "frame_number": self.total_frames,
            "is_blinking": is_blinking,
            "elapsed_time": round(elapsed_time, 2),
            "consecutive_blink_frames": self.consecutive_blink_frames
        }

    def get_final_metrics(self):
        """Get final metrics after test completion"""
        elapsed_time = time.time() - self.start_time
        
        if not self.attention_scores:
            return {
                'average_attention': 50.0,
                'average_blink_rate': 18.0,
                'average_gaze_instability': 0.5,
                'total_frames': self.total_frames,
                'test_duration': round(elapsed_time, 2),
                'total_blinks': self.blink_count,
                'blink_frames': self.blink_frames,
                'blink_ratio': 0.0,
                'avg_ear': 0.25
            }
        
        # Calculate averages
        avg_attention = sum(self.attention_scores) / len(self.attention_scores)
        avg_blink_rate = sum(self.blink_rates) / len(self.blink_rates) if self.blink_rates else 0
        
        # Calculate gaze instability
        gaze_instability = self.gaze_switch_count / max(1, self.total_frames)
        
        # Calculate blink metrics
        blink_ratio = self.blink_frames / self.total_frames if self.total_frames > 0 else 0
        avg_blink_per_frame = self.blink_count / self.total_frames if self.total_frames > 0 else 0
        
        # Calculate average EAR
        avg_ear = sum(self.ear_values) / len(self.ear_values) if self.ear_values else 0.25
        
        # Calculate blink duration statistics
        if self.blink_durations:
            avg_blink_duration = sum(self.blink_durations) / len(self.blink_durations)
            min_blink_duration = min(self.blink_durations)
            max_blink_duration = max(self.blink_durations)
        else:
            avg_blink_duration = min_blink_duration = max_blink_duration = 0
        
        return {
            'average_attention': round(avg_attention, 2),
            'average_blink_rate': round(avg_blink_rate, 2),
            'average_gaze_instability': round(gaze_instability, 3),
            'average_blink_per_frame': round(avg_blink_per_frame, 4),
            'blink_ratio': round(blink_ratio, 3),
            'attention_scores': self.attention_scores,
            'blink_rates': self.blink_rates,
            'total_frames': self.total_frames,
            'test_duration': round(elapsed_time, 2),
            'total_blinks': self.blink_count,
            'blink_frames': self.blink_frames,
            'avg_ear': round(avg_ear, 3),
            'head_movement': round(self.head_move_accum, 3),
            'body_movement': round(self.upper_body_accum, 3),
            'eye_jitter': round(self.eye_jitter_accum, 3),
            'offscreen_ratio': round(self.offscreen_frames / max(1, self.total_frames), 3),
            'blink_history': self.blink_history,
            'avg_blink_duration_ms': round(avg_blink_duration, 1),
            'min_blink_duration_ms': round(min_blink_duration, 1),
            'max_blink_duration_ms': round(max_blink_duration, 1),
            'blink_durations': self.blink_durations
        }

    def reset(self):
        """Reset tracker for new test"""
        self.total_frames = 0
        self.offscreen_frames = 0
        self.gaze_switch_count = 0
        self.last_gaze = "CENTER"
        self.blink_count = 0
        self.blink_frames = 0
        self.consecutive_blink_frames = 0
        self.blink_start = None
        self.head_move_accum = 0.0
        self.upper_body_accum = 0.0
        self.eye_jitter_accum = 0.0
        self.prev_nose = None
        self.prev_shoulders = None
        self.prev_iris_center = None
        self.attention_scores = []
        self.blink_rates = []
        self.ear_values = []
        self.blink_history = []
        self.blink_durations = []
        self.start_time = time.time()