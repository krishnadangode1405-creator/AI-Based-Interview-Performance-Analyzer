import sys
import os

from video_emotion_analyzer import VideoEmotionAnalyzer


# ============================================================
# CHECK ARGUMENTS
# ============================================================

if len(sys.argv) < 3:

    print(
        "Usage:"
    )

    print(
        "python modules\\facial\\test_video_emotion.py "
        "<model_path> <video_path>"
    )

    sys.exit()


model_path = sys.argv[1]

video_path = sys.argv[2]


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(model_path):

    print("ERROR: Model file not found.")

    print(model_path)

    sys.exit()


if not os.path.exists(video_path):

    print("ERROR: Video file not found.")

    print(video_path)

    sys.exit()


# ============================================================
# LOAD ANALYZER
# ============================================================

analyzer = VideoEmotionAnalyzer(
    model_path=model_path,
    frame_skip=10
)


# ============================================================
# ANALYZE VIDEO
# ============================================================

result = analyzer.analyze_video(
    video_path
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FACIAL EMOTION FEATURES")
print("=" * 60)


for emotion, value in result.items():

    print(
        f"{emotion}: {value}"
    )