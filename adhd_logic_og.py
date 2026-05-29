import cv2
import mediapipe as mp
import time
import math
import numpy as np
from collections import deque


class ADHDTracker:

    def __init__(self):
        # Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Holistic for body tracking
        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Iris landmarks
        self.LEFT_IRIS = [468, 469, 470, 471]
        self.LEFT_EYE_CORNERS = [33, 133]

        # Blink landmarks
        self.UPPER_LOWER_LEFT = [159, 145]
        self.UPPER_LOWER_RIGHT = [386, 374]

        # ADHD Metrics
        self.total_frames = 0
        self.offscreen_frames = 0
        self.gaze_switch_count = 0
        self.last_gaze = "CENTER"

        # Blink
        self.blink_count = 0
        self.last_eye_state = "OPEN"

        # Accumulated movement
        self.head_move_accum = 0.0
        self.upper_body_accum = 0.0
        self.eye_jitter_accum = 0.0

        # Last positions for movement/jitter
        self.prev_nose = None
        self.prev_shoulders = None
        self.prev_iris_center = None
        
        # NEW: Blink rate tracking
        self.total_blinks = 0  # Track total blinks for average calculation
        self.gaze_history = deque(maxlen=30)  # Track last 30 frames (1 sec at 30fps)
        
        # NEW: Restlessness tracking
        self.movement_spikes = 0
        self.movement_history = deque(maxlen=60)  # Track 2 seconds of movement
        self.high_movement_threshold = 0.015  # Threshold for e+xcessive movement
        
        # NEW: Gaze wandering patterns
        self.prolonged_offscreen_count = 0
        self.offscreen_streak = 0
        self.max_offscreen_streak = 0
        
        # NEW: Impulsiveness indicators (sudden movements)
        self.sudden_movement_count = 0
        self.prev_head_move = 0
        self.movement_acceleration_threshold = 0.01
        
        # NEW: Fidgeting detection (hand/body micro-movements)
        self.fidget_count = 0
        self.prev_hands = None
        
        # Timestamps for rate calculations
        self.last_time = time.time()


    # --------------------------
    # Utility Helpers
    # --------------------------
    def distance(self, p1, p2):
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

    def get_center(self, lm, ids):
        xs = [lm[i].x for i in ids]
        ys = [lm[i].y for i in ids]
        return np.mean(xs), np.mean(ys)


    # --------------------------
    # Blink Detection (Enhanced)
    # --------------------------
    def compute_EAR(self, lm):
        left_h = self.distance(lm[159], lm[145])
        left_w = self.distance(lm[33], lm[133])
        right_h = self.distance(lm[386], lm[374])
        right_w = self.distance(lm[362], lm[263])

        ear_left = left_h / left_w
        ear_right = right_h / right_w

        return (ear_left + ear_right) / 2
    
    def get_average_blink_rate(self):
        """Calculate average blinks per frame"""
        if self.total_frames == 0:
            return 0
        return self.total_blinks / self.total_frames


    # --------------------------
    # Gaze Detection (Enhanced)
    # --------------------------
    def compute_gaze(self, lm):
        iris_x, iris_y = self.get_center(lm, self.LEFT_IRIS)
        left_outer = lm[self.LEFT_EYE_CORNERS[0]].x
        left_inner = lm[self.LEFT_EYE_CORNERS[1]].x

        horiz_ratio = (iris_x - left_outer) / (left_inner - left_outer) - 0.5

        # More sensitive thresholds for ADHD detection
        if horiz_ratio < -0.12:
            return "LEFT", horiz_ratio
        elif horiz_ratio > 0.12:
            return "RIGHT", horiz_ratio
        else:
            return "CENTER", horiz_ratio


    # --------------------------
    # NEW: Restlessness Detection
    # --------------------------
    def detect_restlessness(self, current_movement):
        """Detects excessive body movement patterns"""
        self.movement_history.append(current_movement)
        
        if len(self.movement_history) < 60:
            return 0
        
        # Check if movement is consistently high
        avg_movement = sum(self.movement_history) / len(self.movement_history)
        
        if avg_movement > self.high_movement_threshold:
            self.movement_spikes += 1
            return 1
        return 0


    # --------------------------
    # NEW: Impulsiveness Detection
    # --------------------------
    def detect_impulsiveness(self, current_head_move):
        """Detects sudden, jerky movements indicating impulsiveness"""
        if self.prev_head_move == 0:
            self.prev_head_move = current_head_move
            return 0
        
        # Calculate acceleration (change in movement speed)
        acceleration = abs(current_head_move - self.prev_head_move)
        
        if acceleration > self.movement_acceleration_threshold:
            self.sudden_movement_count += 1
            self.prev_head_move = current_head_move
            return 1
        
        self.prev_head_move = current_head_move
        return 0


    # --------------------------
    # NEW: Gaze Wandering Tracking
    # --------------------------
    def track_gaze_wandering(self, gaze):
        """Tracks prolonged periods of looking away"""
        if gaze != "CENTER":
            self.offscreen_streak += 1
            self.max_offscreen_streak = max(self.max_offscreen_streak, self.offscreen_streak)
            
            # Prolonged wandering (more than 2 seconds at 30fps = 60 frames)
            if self.offscreen_streak > 60:
                self.prolonged_offscreen_count += 1
        else:
            self.offscreen_streak = 0


    # --------------------------
    # NEW: Fidgeting Detection
    # --------------------------
    def detect_fidgeting(self, pose):
        """Detects hand and small body movements (fidgeting)"""
        if pose is None:
            return 0
        
        lm = pose.landmark
        
        try:
            hands = [
                lm[self.mp_holistic.PoseLandmark.LEFT_WRIST],
                lm[self.mp_holistic.PoseLandmark.RIGHT_WRIST]
            ]
            
            if self.prev_hands is None:
                self.prev_hands = hands
                return 0
            
            # Calculate hand movement
            hand_move = (
                self.distance(hands[0], self.prev_hands[0]) +
                self.distance(hands[1], self.prev_hands[1])
            ) / 2
            
            self.prev_hands = hands
            
            # Small, frequent movements indicate fidgeting
            if 0.005 < hand_move < 0.03:
                self.fidget_count += 1
                return 1
                
        except:
            pass
        
        return 0


    # --------------------------
    # Head Movement
    # --------------------------
    def compute_head_movement(self, lm):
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
        if pose is None:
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
    # ENHANCED ADHD ATTENTION SCORE
    # --------------------------
    def compute_attention_score(self):
        # Base metrics
        offscreen_ratio = self.offscreen_frames / max(1, self.total_frames)
        gaze_instability = self.gaze_switch_count / max(1, self.total_frames)
        
        # NEW: Enhanced ADHD-specific metrics
        avg_blink_rate = self.get_average_blink_rate()
        restlessness_rate = self.movement_spikes / max(1, self.total_frames / 60)
        impulsiveness_rate = self.sudden_movement_count / max(1, self.total_frames)
        fidgeting_rate = self.fidget_count / max(1, self.total_frames)
        prolonged_wandering_rate = self.prolonged_offscreen_count / max(1, self.total_frames / 60)

        # COMPREHENSIVE ADHD SCORING with weighted penalties
        score = 100 \
                - (offscreen_ratio * 40) \
                - (gaze_instability * 35) \
                - (avg_blink_rate * 2000) \
                - (restlessness_rate * 20) \
                - (impulsiveness_rate * 30) \
                - (fidgeting_rate * 15) \
                - (prolonged_wandering_rate * 20) \
                - (self.head_move_accum * 200) \
                - (self.upper_body_accum * 120)

        # Decay rates (slower for more persistent behaviors)
        self.head_move_accum *= 0.96
        self.upper_body_accum *= 0.96
        self.eye_jitter_accum *= 0.95

        return max(1, min(100, score))


    # --------------------------
    # ADHD BEHAVIOR CLASSIFICATION
    # --------------------------
    def classify_adhd_behaviors(self):
        """Provides detailed breakdown of ADHD indicators"""
        behaviors = {
            "restlessness": "LOW",
            "blink_pattern": "NORMAL",
            "gaze_wandering": "LOW",
            "impulsiveness": "LOW"
        }
        
        # Restlessness classification
        restlessness_score = (self.movement_spikes + self.fidget_count) / max(1, self.total_frames / 30)
        if restlessness_score > 0.5:
            behaviors["restlessness"] = "HIGH"
        elif restlessness_score > 0.2:
            behaviors["restlessness"] = "MODERATE"
        
        # Blink pattern analysis (excessive or reduced blinking can indicate ADHD)
        avg_blink_rate = self.get_average_blink_rate()
        blinks_per_minute = avg_blink_rate * 30 * 60  # Assuming 30 fps
        
        # Normal: 15-20 blinks/min, ADHD can show excessive (>30) or reduced (<10)
        if blinks_per_minute > 30 or blinks_per_minute < 10:
            behaviors["blink_pattern"] = "IRREGULAR"
        elif blinks_per_minute > 25 or blinks_per_minute < 12:
            behaviors["blink_pattern"] = "ATYPICAL"
        
        # Gaze wandering
        wandering_score = (self.offscreen_frames + self.prolonged_offscreen_count) / max(1, self.total_frames)
        if wandering_score > 0.5:
            behaviors["gaze_wandering"] = "HIGH"
        elif wandering_score > 0.3:
            behaviors["gaze_wandering"] = "MODERATE"
        
        # Impulsiveness
        impulsive_score = self.sudden_movement_count / max(1, self.total_frames)
        if impulsive_score > 0.15:
            behaviors["impulsiveness"] = "HIGH"
        elif impulsive_score > 0.08:
            behaviors["impulsiveness"] = "MODERATE"
        
        return behaviors


    # --------------------------
    # FRAME PROCESSOR (Enhanced)
    # --------------------------
    def process_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_result = self.face_mesh.process(rgb)
        body_result = self.holistic.process(rgb)

        if not face_result.multi_face_landmarks:
            return None

        lm = face_result.multi_face_landmarks[0].landmark
        self.total_frames += 1

        # ---- Gaze ----
        gaze, horiz_val = self.compute_gaze(lm)
        self.gaze_history.append(gaze)

        if gaze != "CENTER":
            self.offscreen_frames += 1

        if gaze != self.last_gaze:
            self.gaze_switch_count += 1
            self.last_gaze = gaze

        # ---- Blink ----
        EAR = self.compute_EAR(lm)
        eye_state = "CLOSED" if EAR < 0.19 else "OPEN"

        if eye_state == "CLOSED" and self.last_eye_state == "OPEN":
            self.total_blinks += 1

        self.last_eye_state = eye_state

        # ---- NEW: Enhanced ADHD detection ----
        self.track_gaze_wandering(gaze)

        # ---- Movements ----
        head_move = self.compute_head_movement(lm)
        body_move = self.compute_upper_body_movement(body_result.pose_landmarks)
        
        # NEW: Enhanced movement analysis
        impulsiveness = self.detect_impulsiveness(head_move)
        restlessness = self.detect_restlessness(body_move)
        fidgeting = self.detect_fidgeting(body_result.pose_landmarks)
        
        iris_center = self.get_center(lm, self.LEFT_IRIS)
        jitter = self.compute_jitter(iris_center)

        # ---- Final score ----
        score = self.compute_attention_score()
        behaviors = self.classify_adhd_behaviors()

        return {
            "attention_score": round(score, 2),
            "behaviors": behaviors,
            
            # Core metrics
            "offscreen_ratio": round(self.offscreen_frames / self.total_frames, 3),
            "gaze_instability": round(self.gaze_switch_count / self.total_frames, 3),
            "total_blinks": self.total_blinks,
            "average_blink_rate": round(self.get_average_blink_rate(), 6),
            "blinks_per_minute": round(self.get_average_blink_rate() * 30 * 60, 2),
            
            # Movement metrics
            "head_movement": round(self.head_move_accum, 3),
            "upper_body_movement": round(self.upper_body_accum, 3),
            "eye_jitter": round(self.eye_jitter_accum, 3),
            
            # NEW: ADHD-specific metrics
            "restlessness_events": self.movement_spikes,
            "impulsive_movements": self.sudden_movement_count,
            "fidget_count": self.fidget_count,
            "prolonged_wandering": self.prolonged_offscreen_count,
            "max_offscreen_streak": self.max_offscreen_streak
        }


# --------------------------
# LIVE RUNNER
# --------------------------
def main():
    cap = cv2.VideoCapture(0)
    tracker = ADHDTracker()

    attention_scores = []
    behavior_log = []

    print("\n" + "="*50)
    print(" ADHD ATTENTION MONITORING SYSTEM")
    print("="*50)
    print("Press 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        metrics = tracker.process_frame(frame)

        if metrics:
            attention_scores.append(metrics["attention_score"])
            behavior_log.append(metrics["behaviors"])
            
            # Display on frame
            score = metrics["attention_score"]
            color = (0, 255, 0) if score > 60 else (0, 165, 255) if score > 40 else (0, 0, 255)
            
            cv2.putText(frame, f"Attention: {score}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
            
            # Display behavior indicators
            y_pos = 80
            behaviors = metrics["behaviors"]
            for behavior, level in behaviors.items():
                text = f"{behavior.replace('_', ' ').title()}: {level}"
                cv2.putText(frame, text, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_pos += 30

        cv2.imshow("ADHD Attention Monitor", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    # ---------- COMPREHENSIVE END SUMMARY ----------
    if attention_scores:
        avg_score = sum(attention_scores) / len(attention_scores)
        
        print("\n" + "="*60)
        print(" FINAL ADHD ASSESSMENT REPORT")
        print("="*60)
        
        print(f"\n📊 OVERALL ATTENTION SCORE: {avg_score:.2f}/100")
        
        # ADHD Risk Classification
        print("\n🎯 ADHD RISK LEVEL:")
        if avg_score < 35:
            print("   ⚠️  HIGH - Multiple ADHD indicators detected")
        elif avg_score < 55:
            print("   ⚡ MODERATE - Some attention difficulties observed")
        elif avg_score < 70:
            print("   ✓  MILD - Minor attention fluctuations")
        else:
            print("   ✓✓ LOW - Normal attention patterns")
        
        # Behavior Analysis
        print("\n📋 BEHAVIOR ANALYSIS:")
        
        # Aggregate behaviors
        behavior_summary = {
            "restlessness": {"HIGH": 0, "MODERATE": 0, "LOW": 0},
            "blink_pattern": {"IRREGULAR": 0, "ATYPICAL": 0, "NORMAL": 0},
            "gaze_wandering": {"HIGH": 0, "MODERATE": 0, "LOW": 0},
            "impulsiveness": {"HIGH": 0, "MODERATE": 0, "LOW": 0}
        }
        
        for log in behavior_log:
            for key, value in log.items():
                behavior_summary[key][value] += 1
        
        for behavior, counts in behavior_summary.items():
            total = sum(counts.values())
            dominant = max(counts, key=counts.get)
            percentage = (counts[dominant] / total) * 100
            print(f"   • {behavior.replace('_', ' ').title()}: {dominant} ({percentage:.1f}% of time)")
        
        # Detailed Metrics
        last_metrics = metrics
        print("\n📈 DETAILED METRICS:")
        print(f"   • Total Blinks: {last_metrics['total_blinks']}")
        print(f"   • Average Blink Rate: {last_metrics['average_blink_rate']:.6f} blinks/frame")
        print(f"   • Blinks Per Minute: {last_metrics['blinks_per_minute']:.2f}")
        print(f"   • Restlessness Events: {last_metrics['restlessness_events']}")
        print(f"   • Impulsive Movements: {last_metrics['impulsive_movements']}")
        print(f"   • Fidget Count: {last_metrics['fidget_count']}")
        print(f"   • Gaze Wandering Events: {last_metrics['prolonged_wandering']}")
        print(f"   • Max Offscreen Duration: {last_metrics['max_offscreen_streak']} frames")
        
        print("\n" + "="*60)
        print("⚕️  Note: This is a screening tool, not a diagnostic tool.")
        print("    Consult a healthcare professional for proper evaluation.")
        print("="*60 + "\n")

    else:
        print("No attention data captured.")


if __name__ == "__main__":
    main()