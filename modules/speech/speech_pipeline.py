import os
import json

from whisper_transcriber import WhisperTranscriber
from speech_analyzer import analyze_speech


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "base"

RESULTS_DIR = os.path.join(
    "results",
    "speech"
)

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)


# ============================================================
# SPEECH PIPELINE
# ============================================================

class SpeechPipeline:

    def __init__(self):

        print("=" * 60)
        print("Initializing Speech Pipeline")
        print("=" * 60)

        self.transcriber = WhisperTranscriber(
            model_name=MODEL_NAME
        )


    # ========================================================
    # PROCESS AUDIO
    # ========================================================

    def process(self, audio_path):

        if not os.path.exists(audio_path):

            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        print("\nAudio file:")
        print(audio_path)

        # ----------------------------------------------------
        # Whisper transcription
        # ----------------------------------------------------

        transcript = self.transcriber.transcribe(
            audio_path
        )

        print("\nTranscript:")
        print(transcript)

        # ----------------------------------------------------
        # Speech feature extraction
        # ----------------------------------------------------

        features = analyze_speech(
            audio_path,
            transcript
        )

        # ----------------------------------------------------
        # Add transcript to results
        # ----------------------------------------------------

        features["transcript"] = transcript

        return features


    # ========================================================
    # SAVE RESULTS
    # ========================================================

    def save_results(
        self,
        features,
        filename="speech_features.json"
    ):

        output_path = os.path.join(
            RESULTS_DIR,
            filename
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                features,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            f"\nResults saved to:\n{output_path}"
        )

        return output_path