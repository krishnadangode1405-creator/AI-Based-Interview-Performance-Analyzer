import numpy as np


# ============================================================
# MULTIMODAL FEATURE FUSION
# ============================================================

class MultimodalFusion:

    def __init__(self):

        self.feature_names = []


    # ========================================================
    # FACIAL FEATURES
    # ========================================================

    def process_facial_features(
        self,
        facial_features
    ):

        features = {}

        emotions = [
            "angry",
            "disgust",
            "fear",
            "happy",
            "neutral",
            "sad",
            "surprise"
        ]

        for emotion in emotions:

            features[
                f"emotion_{emotion}"
            ] = facial_features.get(
                emotion,
                0.0
            )

        return features


    # ========================================================
    # SPEECH FEATURES
    # ========================================================

    def process_speech_features(
        self,
        speech_features
    ):

        return {

            "speech_word_count":
                speech_features.get(
                    "word_count",
                    0
                ),

            "speaking_rate_wpm":
                speech_features.get(
                    "speaking_rate_wpm",
                    0.0
                ),

            "filler_word_count":
                speech_features.get(
                    "filler_word_count",
                    0
                ),

            "filler_word_ratio":
                speech_features.get(
                    "filler_word_ratio",
                    0.0
                ),

            "audio_duration_seconds":
                speech_features.get(
                    "audio_duration_seconds",
                    0.0
                ),

            "speech_duration_seconds":
                speech_features.get(
                    "estimated_speech_duration_seconds",
                    0.0
                ),

            "pause_duration_seconds":
                speech_features.get(
                    "estimated_pause_duration_seconds",
                    0.0
                )
        }


    # ========================================================
    # CONTENT FEATURES
    # ========================================================

    def process_content_features(
        self,
        content_features
    ):

        return {

            "content_word_count":
                content_features.get(
                    "word_count",
                    0
                ),

            "tfidf_similarity":
                content_features.get(
                    "tfidf_similarity",
                    0.0
                ),

            "keyword_coverage":
                content_features.get(
                    "keyword_coverage",
                    0.0
                ),

            "semantic_similarity":
                content_features.get(
                    "semantic_similarity",
                    0.0
                )
        }


    # ========================================================
    # FUSE FEATURES
    # ========================================================

    def fuse(
        self,
        facial_features,
        speech_features,
        content_features
    ):

        facial = (
            self.process_facial_features(
                facial_features
            )
        )

        speech = (
            self.process_speech_features(
                speech_features
            )
        )

        content = (
            self.process_content_features(
                content_features
            )
        )

        combined = {
            **facial,
            **speech,
            **content
        }

        self.feature_names = list(
            combined.keys()
        )

        return combined


    # ========================================================
    # CONVERT TO NUMPY VECTOR
    # ========================================================

    def to_vector(
        self,
        combined_features
    ):

        vector = np.array(
            [
                combined_features[name]
                for name in self.feature_names
            ],
            dtype=float
        )

        return vector