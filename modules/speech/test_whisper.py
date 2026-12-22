import os

from whisper_transcriber import WhisperTranscriber


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)


# ============================================================
# AUDIO FILE
# ============================================================

AUDIO_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "interview",
    "audio",
    "test_answer.wav"
)


# ============================================================
# CHECK AUDIO FILE
# ============================================================

print("=" * 60)
print("AUDIO FILE CHECK")
print("=" * 60)

print(f"Audio path:\n{AUDIO_PATH}")

if not os.path.exists(AUDIO_PATH):

    print("\nERROR: Audio file not found.")

    print(
        "\nMake sure this file exists:"
    )

    print(
        os.path.join(
            "data",
            "interview",
            "audio",
            "test_answer.wav"
        )
    )

    raise FileNotFoundError(
        "test_answer.wav was not found."
    )

print("\nAudio file found successfully.")


# ============================================================
# LOAD WHISPER
# ============================================================

transcriber = WhisperTranscriber(
    model_name="base"
)


# ============================================================
# TRANSCRIBE
# ============================================================

transcript = transcriber.transcribe(
    AUDIO_PATH
)


# ============================================================
# DISPLAY RESULT
# ============================================================

print("\n" + "=" * 60)
print("TRANSCRIPTION RESULT")
print("=" * 60)

print("\nTranscript:")
print(transcript)

print("\n" + "=" * 60)