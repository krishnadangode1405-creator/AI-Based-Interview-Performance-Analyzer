import sys
import os

from modules.speech.whisper_transcriber import WhisperTranscriber


if len(sys.argv) < 2:

    print("Usage:")
    print(
        "python modules\\speech\\test_real_audio.py "
        "<audio_file>"
    )

    sys.exit()


audio_path = sys.argv[1]


if not os.path.exists(audio_path):

    print("\nERROR: Audio file not found.")
    print(audio_path)

    sys.exit()


transcriber = WhisperTranscriber(
    model_name="base"
)


transcript = transcriber.transcribe(
    audio_path
)


print("\n" + "=" * 60)
print("TRANSCRIPT")
print("=" * 60)

print(transcript)