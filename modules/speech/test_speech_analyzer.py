import sys
import os

from speech_analyzer import SpeechAnalyzer


# ============================================================
# CHECK ARGUMENT
# ============================================================

if len(sys.argv) < 2:

    print(
        "Usage:"
    )

    print(
        "python modules\\speech\\test_speech_analyzer.py "
        "<audio_file>"
    )

    sys.exit()


audio_path = sys.argv[1]


# ============================================================
# CHECK FILE
# ============================================================

if not os.path.exists(audio_path):

    print("ERROR: Audio file not found.")
    print(audio_path)

    sys.exit()


# ============================================================
# TRANSCRIPT
# ============================================================

transcript = input(
    "\nPaste the Whisper transcript:\n"
)


# ============================================================
# ANALYSIS
# ============================================================

analyzer = SpeechAnalyzer()

result = analyzer.analyze(
    transcript,
    audio_path
)


# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 60)
print("SPEECH FEATURES")
print("=" * 60)

for key, value in result.items():

    print(
        f"{key}: {value}"
    )