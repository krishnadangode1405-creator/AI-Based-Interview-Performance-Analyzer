import os

from speech_pipeline import SpeechPipeline


# ============================================================
# FIND AUDIO FILE
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

AUDIO_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "interview",
    "audio"
)


# ============================================================
# FIND FIRST AUDIO FILE
# ============================================================

audio_extensions = (
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg"
)

audio_files = [
    file
    for file in os.listdir(AUDIO_DIR)
    if file.lower().endswith(
        audio_extensions
    )
]


if not audio_files:

    print("=" * 60)
    print("NO AUDIO FILE FOUND")
    print("=" * 60)

    print(
        "\nPut an audio file inside:"
    )

    print(AUDIO_DIR)

    print(
        "\nSupported formats:"
    )

    print(
        ".wav, .mp3, .m4a, .flac, .ogg"
    )

    raise FileNotFoundError(
        "No interview audio file found."
    )


audio_path = os.path.join(
    AUDIO_DIR,
    audio_files[0]
)


# ============================================================
# RUN PIPELINE
# ============================================================

pipeline = SpeechPipeline()

features = pipeline.process(
    audio_path
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("SPEECH FEATURES")
print("=" * 60)

for key, value in features.items():

    print(
        f"{key}: {value}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

pipeline.save_results(
    features
)

print("\n" + "=" * 60)
print("SPEECH PIPELINE COMPLETED")
print("=" * 60)