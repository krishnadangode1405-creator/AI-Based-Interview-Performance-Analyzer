import os
import cv2
import numpy as np
import tensorflow as tf


class VideoEmotionAnalyzer:

    EMOTIONS = [
        "angry",
        "disgust",
        "fear",
        "happy",
        "sad",
        "surprise",
        "neutral"
    ]


    def __init__(
        self,
        model_path,
        frame_skip=10
    ):

        print("=" * 60)
        print("LOADING FACIAL EMOTION MODEL")
        print("=" * 60)

        if not os.path.exists(model_path):

            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        self.model = tf.keras.models.load_model(
            model_path
        )

        self.frame_skip = frame_skip

        print("Facial model loaded successfully.")


    # ========================================================
    # PREPROCESS FRAME
    # ========================================================

    def preprocess_face(self, face):

        face = cv2.resize(
            face,
            (48, 48)
        )

        face = cv2.cvtColor(
            face,
            cv2.COLOR_BGR2GRAY
        )

        face = face.astype(
            np.float32
        ) / 255.0

        face = np.expand_dims(
            face,
            axis=-1
        )

        face = np.expand_dims(
            face,
            axis=0
        )

        return face


    # ========================================================
    # ANALYZE VIDEO
    # ========================================================

    def analyze_video(
        self,
        video_path
    ):

        if not os.path.exists(video_path):

            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )


        capture = cv2.VideoCapture(
            video_path
        )


        if not capture.isOpened():

            raise ValueError(
                "Unable to open video."
            )


        # ----------------------------------------------------
        # FACE DETECTOR
        # ----------------------------------------------------

        face_detector = cv2.CascadeClassifier(
            cv2.data.haarcascades +
            "haarcascade_frontalface_default.xml"
        )


        emotion_values = []

        frame_count = 0

        processed_frames = 0


        # ----------------------------------------------------
        # PROCESS FRAMES
        # ----------------------------------------------------

        while True:

            success, frame = capture.read()


            if not success:

                break


            frame_count += 1


            if frame_count % self.frame_skip != 0:

                continue


            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY
            )


            faces = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30)
            )


            for (x, y, w, h) in faces:

                face = frame[
                    y:y + h,
                    x:x + w
                ]


                if face.size == 0:

                    continue


                processed_face = (
                    self.preprocess_face(face)
                )


                predictions = self.model.predict(
                    processed_face,
                    verbose=0
                )[0]


                emotion_values.append(
                    predictions
                )


                processed_frames += 1


        capture.release()


        # ----------------------------------------------------
        # NO FACE FOUND
        # ----------------------------------------------------

        if not emotion_values:

            print(
                "No face detected in video."
            )

            return {
                emotion: 0.0
                for emotion in self.EMOTIONS
            }


        # ----------------------------------------------------
        # AVERAGE PREDICTIONS
        # ----------------------------------------------------

        average_predictions = np.mean(
            emotion_values,
            axis=0
        )


        # ----------------------------------------------------
        # CREATE RESULT
        # ----------------------------------------------------

        result = {}


        for i, emotion in enumerate(
            self.EMOTIONS
        ):

            result[emotion] = round(
                float(
                    average_predictions[i]
                ),
                4
            )


        print(
            f"Frames processed: {processed_frames}"
        )


        return result