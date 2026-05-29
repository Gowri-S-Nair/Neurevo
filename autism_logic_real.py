import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
import time
import math


# =============================
#   AUTISM SCREENING MODULE
# =============================
class AutismScreening:

    def __init__(self):
        # YOLO emotion model
        self.model = YOLO(r"neuroapp\face_emotion_model.pt")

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

        # ===== Expression Tracking =====
        self.emotion_history = []

        # ===== Gaze Tracking =====
        self.gaze_avert_count = 0
        self.total_frames = 0

        # Eye corner indexes
        self.LEFT_EYE = [33, 133]
        self.LEFT_IRIS = [468, 469, 470, 471]

        # ===== Gesture Tracking =====
        self.hand_move_accum = 0
        self.prev_left_hand = None
        self.prev_right_hand = None


    # --------------------------
    # Utility distance
    # --------------------------
    def dist(self, p1, p2):
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)


    # --------------------------
    # Gaze Aversion Detection
    # --------------------------
    def detect_gaze(self, lm):

        iris_x = np.mean([lm[i].x for i in self.LEFT_IRIS])
        left_outer = lm[self.LEFT_EYE[0]].x
        left_inner = lm[self.LEFT_EYE[1]].x

        ratio = (iris_x - left_outer) / (left_inner - left_outer) - 0.5

        if ratio < -0.2 or ratio > 0.2:
            return "AVERTED"
        return "CENTER"


    # --------------------------
    # Gesture Monitoring
    # --------------------------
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

        self.prev_left_hand = left
        self.prev_right_hand = right

        self.hand_move_accum += movement

        return movement


    # --------------------------
    # MAIN PROCESSOR PER FRAME
    # --------------------------
    def process(self, frame):
        self.total_frames += 1

        # ---------------- YOLO EMOTION ----------------
        results = self.model(frame, verbose=False)
        if len(results[0].boxes) > 0:
            cls = int(results[0].boxes.cls[0])
            emotion = self.model.names[cls]
            self.emotion_history.append(emotion)
        else:
            emotion = "NoFace"

        # ---------------- MEDIAPIPE FACE ----------------
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_results = self.face_mesh.process(rgb)
        holo_results = self.holistic.process(rgb)

        gaze_status = "CENTER"
        gesture_movement = 0

        if face_results.multi_face_landmarks:
            lm = face_results.multi_face_landmarks[0].landmark
            gaze_status = self.detect_gaze(lm)

            if gaze_status == "AVERTED":
                self.gaze_avert_count += 1

        # ---------------- GESTURES ----------------
        gesture_movement = self.detect_gesture(holo_results.pose_landmarks)

        # ---------------- DISPLAY ----------------
        cv2.putText(frame, f"Emotion: {emotion}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"Gaze: {gaze_status}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(frame, f"Gesture move: {round(gesture_movement,4)}", (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

        return frame


    # --------------------------
    # CALCULATE FINAL SCORES
    # --------------------------
    def get_scores(self):
        # ===== Expression score =====
        # (Higher = better, more expressive)
        emotion_diversity = len(set(self.emotion_history))
        expression_score = min(100, emotion_diversity * 20)

        # ===== Gaze Score =====
        gaze_ratio = self.gaze_avert_count / max(1, self.total_frames)
        gaze_score = int(100 - gaze_ratio * 100)

        # ===== Gesture Score =====
        # More repetitive movement = lower score
        gesture_score = int(max(1, 100 - (self.hand_move_accum * 300)))
        


        return gaze_score, gesture_score, expression_score


# =============================
#       MAIN PROGRAM
# =============================
def main():
    cap = cv2.VideoCapture(0)
    screen = AutismScreening()

    print("Autism Detection Running... Press 'q' to stop.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        output = screen.process(frame)
        cv2.imshow("Autism Screening", output)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # FINAL SCORES
    expr, gaze, gesture = screen.get_scores()

    print("\n========== FINAL AUTISM SCREENING SCORES ==========")
    print(f"Expression Score : {expr}/100")
    print(f"Gaze Score       : {gaze}/100")
    print(f"Gesture Score    : {gesture}/100")
    print("===================================================")

    if gaze < 40 :
        a1_score=1
    else:
        a1_score=0

    if gesture < 40 :
        a2_score=1
    else:
        a2_score=0
    
    if expr < 40 :
        a3_score=1
    else:
        a3_score=0

    return a1_score,a2_score,a3_score

A1_score,A2_score,A3_score= main()


import pandas as pd
import joblib

# Load saved model and encoders
model = joblib.load(r"neuroapp\autism_rf_model.joblib")
encoders = joblib.load(r"neuroapp\autism_label_encoder.joblib")  # must be a DICT

severity_map = {
    1: "Mild",
    2: "Moderate",
    3: "Severe"
}

def predict(input_string):

    # convert "1,0,1,m,no,no" to values list
    values = input_string.strip().split(",")

    # correct column names
    columns = ['A1_Score', 'A2_Score', 'A3_Score','age', 'gender', 'jundice', 'austim']

    # create dataframe
    df = pd.DataFrame([values], columns=columns)

    # transform categorical columns
    for col in ["gender", "jundice", "austim"]:
        df[col] = encoders[col].transform(df[col])

    # convert numeric columns
    for col in ["A1_Score", "A2_Score", "A3_Score"]:
        df[col] = df[col].astype(int)

    pred = model.predict(df)[0]
    return severity_map[pred]


age=10
gender='m'
autim='no'
jundice='no'
autism='no'
user_input = f"{A1_score},{A2_score},{A3_score},{age},{gender},{jundice},{autism}"

result = predict(user_input)
print("\nPredicted Autism Level:", result)
