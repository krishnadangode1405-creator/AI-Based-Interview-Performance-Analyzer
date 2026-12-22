import os
import sys
import numpy as np
import scipy.io.wavfile as wavfile

from modules.speech.whisper_transcriber import WhisperTranscriber, safe_load_audio
from modules.speech.speech_analyzer import SpeechAnalyzer


class RealSpeechPipeline:

    def __init__(self, model_name="base"):
        print("=" * 60)
        print("INITIALIZING SPEECH PIPELINE")
        print("=" * 60)
        self.transcriber = WhisperTranscriber(model_name=model_name)
        self.analyzer = SpeechAnalyzer()
        print("Speech pipeline ready.")

    # ========================================================
    # PROCESS AUDIO
    # ========================================================

    def process(self, audio_path, live_transcript=""):
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # ----------------------------------------------------
        # 1. PURE-PYTHON AUDIO NORMALIZATION (NO FFMPEG DEPENDENCY)
        # ----------------------------------------------------
        base_name = os.path.splitext(audio_path)[0]
        normalized_audio_path = base_name + "_normalized.wav"

        try:
            audio_array = safe_load_audio(audio_path, target_sr=16000)
            int16_audio = (np.clip(audio_array, -1.0, 1.0) * 32767).astype(np.int16)
            wavfile.write(normalized_audio_path, 16000, int16_audio)
        except Exception as e:
            print(f"Python audio normalization note: {e}")
            normalized_audio_path = audio_path
            audio_array = None

        # ----------------------------------------------------
        # 2. WHISPER TRANSCRIPTION
        # ----------------------------------------------------
        transcript = ""
        try:
            if audio_array is not None and len(audio_array) > 0:
                transcript = self.transcriber.transcribe(audio_array)
            else:
                transcript = self.transcriber.transcribe(normalized_audio_path)
        except Exception as e:
            print(f"Whisper transcription failed: {e}")
            transcript = ""

        # ----------------------------------------------------
        # 2b. FUSION WITH REAL-TIME LIVE STT TRANSCRIPT
        # ----------------------------------------------------
        # If Whisper returned empty or very short but live transcript captured user speech
        if (not transcript or len(transcript.strip()) < 3) and live_transcript and len(live_transcript.strip()) > 3:
            print(f"Using live speech-to-text transcript: '{live_transcript}'")
            transcript = live_transcript.strip()
        elif transcript and live_transcript:
            # If both exist and whisper transcript is very short compared to live transcript
            if len(transcript.split()) < len(live_transcript.split()) // 2:
                print("Whisper captured fewer words than live STT; using live transcript.")
                transcript = live_transcript.strip()

        # ----------------------------------------------------
        # 3. SPEECH ANALYSIS (FLUENCY, WPM, FILLERS, DURATION)
        # ----------------------------------------------------
        speech_features = self.analyzer.analyze(
            transcript,
            normalized_audio_path if os.path.exists(normalized_audio_path) else audio_path
        )

        return {
            "transcript": transcript,
            "speech_features": speech_features
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python modules\\speech\\real_speech_pipeline.py <audio_file>")
        sys.exit()

    audio_path = sys.argv[1]
    pipeline = RealSpeechPipeline()
    result = pipeline.process(audio_path)

    print("\n" + "=" * 60)
    print("TRANSCRIPT")
    print("=" * 60)
    print(result["transcript"])

    print("\n" + "=" * 60)
    print("SPEECH FEATURES")
    print("=" * 60)
    for key, value in result["speech_features"].items():
        print(f"{key}: {value}")