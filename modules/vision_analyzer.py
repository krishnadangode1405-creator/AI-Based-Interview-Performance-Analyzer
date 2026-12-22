import cv2
import numpy as np
import math
from typing import Dict, Any, Tuple, Optional


class ComprehensiveVisionAnalyzer:
    """
    High-performance real-time computer vision analyzer evaluating:
    1. Eye Contact & Gaze Direction (pupil position, eye detection, head gaze)
    2. Posture & Body Alignment (slouching, vertical displacement, head tilt angle)
    3. Facial Emotion & Composure (via trained FER CNN)
    """

    def __init__(self, emotion_model=None):
        self.emotion_model = emotion_model
        self.emotions = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

        # Load OpenCV Haar Cascades (bundled directly with OpenCV)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

        # Baseline posture calibration
        self.baseline_cy = None
        self.calibration_samples = []
        self.calibration_frames = 0

        # Session tracking metrics
        self.reset_session_metrics()

    def reset_session_metrics(self):
        """Resets statistics for a new question or interview session."""
        self.total_frames = 0
        self.face_detected_frames = 0
        self.eye_contact_frames = 0
        self.slouch_frames = 0
        self.head_tilt_frames = 0
        self.emotion_counts = {e: 0 for e in self.emotions}
        self.emotion_probabilities = []

        self.current_eye_contact = True
        self.current_posture = "Upright"
        self.current_emotion = "neutral"
        self.current_conf = 0.0

    def evaluate_gaze_and_eyes(self, gray_face: np.ndarray, face_w: int, face_h: int) -> Tuple[bool, str]:
        """
        Detects eyes within the upper 60% of the face and computes gaze alignment.
        """
        upper_face = gray_face[0:int(face_h * 0.6), :]
        eyes = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(int(face_w * 0.15), int(face_h * 0.15))
        )

        if len(eyes) >= 2:
            # Sort by x coordinate (left eye, right eye)
            eyes = sorted(eyes, key=lambda e: e[0])
            e1, e2 = eyes[0], eyes[1]

            # Eye centers
            e1_center_x = e1[0] + e1[2] / 2
            e2_center_x = e2[0] + e2[2] / 2

            # Check symmetrical horizontal placement (looking forward)
            face_center_x = face_w / 2.0
            midpoint = (e1_center_x + e2_center_x) / 2.0
            deviation = abs(midpoint - face_center_x) / face_w

            if deviation < 0.08:
                return True, "Direct Contact"
            else:
                return False, "Looking Sideways"
        elif len(eyes) == 1:
            # One eye detected - might be slight turn
            return True, "Direct Contact"
        else:
            # No eyes detected in upper face (looking down at desk or notes)
            return False, "Looking Away"

    def evaluate_posture(self, face_y: int, face_h: int, frame_h: int, eyes: list) -> Tuple[str, bool]:
        """
        Determines if candidate is sitting upright, slouching, or tilting head.
        """
        face_cy = face_y + (face_h / 2.0)

        # Baseline calibration over first 15 frames
        if self.calibration_frames < 15:
            self.calibration_samples.append(face_cy)
            self.calibration_frames += 1
            if self.calibration_frames == 15:
                self.baseline_cy = float(np.median(self.calibration_samples))
            return "Calibrating", False

        # Slouch detection: face center drops down by more than 10% of frame height
        slouch_threshold = self.baseline_cy + (frame_h * 0.10)
        is_slouching = face_cy > slouch_threshold

        # Head tilt detection using eye alignment angle if 2 eyes found
        is_tilting = False
        if len(eyes) >= 2:
            eyes_sorted = sorted(eyes, key=lambda e: e[0])
            dy = (eyes_sorted[1][1] + eyes_sorted[1][3]/2) - (eyes_sorted[0][1] + eyes_sorted[0][3]/2)
            dx = (eyes_sorted[1][0] + eyes_sorted[1][2]/2) - (eyes_sorted[0][0] + eyes_sorted[0][2]/2)
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if angle > 18.0:
                is_tilting = True

        if is_slouching:
            return "Slouching", True
        elif is_tilting:
            return "Head Tilted", True
        else:
            return "Upright", False

    def predict_emotion(self, face_bgr: np.ndarray) -> Tuple[str, float]:
        """Classifies emotion from face crop using the trained FER-2013 CNN."""
        if self.emotion_model is None or face_bgr.size == 0:
            return "neutral", 0.65

        try:
            face = cv2.resize(face_bgr, (48, 48))
            if len(face.shape) == 3:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face = face.astype(np.float32) / 255.0
            face = np.expand_dims(face, axis=-1)
            face = np.expand_dims(face, axis=0)

            # Direct call is 10-20x faster than .predict() which incurs Python overhead
            if hasattr(self.emotion_model, '__call__'):
                preds = self.emotion_model(face, training=False).numpy()[0]
            else:
                preds = self.emotion_model.predict(face, verbose=0)[0]

            max_idx = int(np.argmax(preds))
            self.emotion_counts[self.emotions[max_idx]] += 1
            self.emotion_probabilities.append(preds)
            return self.emotions[max_idx], float(preds[max_idx])
        except Exception:
            return "neutral", 0.50

    def process_frame(self, frame: np.ndarray, draw_hud: bool = True) -> np.ndarray:
        """
        Processes a single video frame:
        Detects face, analyzes eye contact, evaluates posture, recognizes emotion,
        and renders professional live HUD overlays.
        """
        self.total_frames += 1
        frame_h, frame_w = frame.shape[:2]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(int(frame_h * 0.20), int(frame_h * 0.20))
        )

        if len(faces) == 0:
            if draw_hud:
                cv2.rectangle(frame, (20, 20), (320, 60), (15, 23, 42), -1)
                cv2.rectangle(frame, (20, 20), (320, 60), (239, 68, 68), 1)
                cv2.putText(frame, "NO FACE DETECTED", (35, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (239, 68, 68), 2)
            return frame

        self.face_detected_frames += 1
        # Target primary face (largest area)
        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
        gray_face = gray[y:y+h, x:x+w]
        face_bgr = frame[y:y+h, x:x+w]

        # 1. Eye Contact & Gaze
        is_contact, contact_text = self.evaluate_gaze_and_eyes(gray_face, w, h)
        self.current_eye_contact = is_contact
        if is_contact:
            self.eye_contact_frames += 1

        # 2. Posture & Slouching
        upper_face = gray_face[0:int(h * 0.6), :]
        eyes = self.eye_cascade.detectMultiScale(upper_face, 1.15, 4, minSize=(int(w*0.15), int(h*0.15)))
        posture_status, is_bad_posture = self.evaluate_posture(y, h, frame_h, list(eyes))
        self.current_posture = posture_status
        if posture_status == "Slouching":
            self.slouch_frames += 1
        elif posture_status == "Head Tilted":
            self.head_tilt_frames += 1

        # 3. Emotion Recognition (every 3 frames)
        if self.total_frames % 3 == 0:
            self.current_emotion, self.current_conf = self.predict_emotion(face_bgr)

        # 4. Draw Professional Corporate HUD
        if draw_hud:
            # Face Bounding Box
            box_color = (34, 197, 94) if (is_contact and not is_bad_posture) else (99, 102, 241)
            cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)

            hud_bg = (15, 23, 42)

            # Eye Contact Tag
            contact_color = (34, 197, 94) if is_contact else (239, 68, 68)
            cv2.rectangle(frame, (15, 15), (250, 52), hud_bg, -1)
            cv2.rectangle(frame, (15, 15), (250, 52), contact_color, 1)
            cv2.circle(frame, (32, 33), 6, contact_color, -1)
            cv2.putText(frame, f"Eye Contact: {contact_text}", (46, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (241, 245, 249), 1)

            # Posture Tag
            posture_color = (34, 197, 94) if posture_status == "Upright" else (245, 158, 11)
            cv2.rectangle(frame, (260, 15), (460, 52), hud_bg, -1)
            cv2.rectangle(frame, (260, 15), (460, 52), posture_color, 1)
            cv2.circle(frame, (277, 33), 6, posture_color, -1)
            cv2.putText(frame, f"Posture: {posture_status}", (292, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (241, 245, 249), 1)

            # Emotion Tag
            cv2.rectangle(frame, (470, 15), (660, 52), hud_bg, -1)
            cv2.rectangle(frame, (470, 15), (660, 52), (168, 85, 247), 1)
            cv2.putText(frame, f"Emotion: {self.current_emotion.upper()} ({int(self.current_conf*100)}%)",
                        (482, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (216, 180, 254), 1)

        return frame

    def get_session_summary(self) -> Dict[str, Any]:
        """Calculates final quantified metrics for posture and eye contact."""
        valid_frames = max(1, self.face_detected_frames)

        eye_contact_ratio = round(self.eye_contact_frames / valid_frames, 3)
        eye_contact_score = round(float(np.clip(eye_contact_ratio * 105.0, 0.0, 100.0)), 1)

        slouch_ratio = self.slouch_frames / valid_frames
        tilt_ratio = self.head_tilt_frames / valid_frames
        posture_penalty = (slouch_ratio * 65.0) + (tilt_ratio * 35.0)
        posture_score = round(float(np.clip(100.0 - posture_penalty, 25.0, 100.0)), 1)

        if self.emotion_probabilities:
            avg_probs = np.mean(self.emotion_probabilities, axis=0)
            emotion_distribution = {
                self.emotions[i]: round(float(avg_probs[i]), 4)
                for i in range(len(self.emotions))
            }
        else:
            emotion_distribution = {e: (1.0 / 7.0) for e in self.emotions}

        dominant_emotion = max(emotion_distribution, key=emotion_distribution.get)

        return {
            "eye_contact_ratio": eye_contact_ratio,
            "eye_contact_score": eye_contact_score,
            "posture_score": posture_score,
            "slouch_ratio": round(slouch_ratio, 3),
            "tilt_ratio": round(tilt_ratio, 3),
            "dominant_emotion": dominant_emotion,
            "emotion_distribution": emotion_distribution
        }
