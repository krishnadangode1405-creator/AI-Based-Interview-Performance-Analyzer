import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from modules.interview_pipeline import InterviewPipeline
except ImportError:
    from interview_pipeline import InterviewPipeline


# ============================================================
# SAMPLE INTERVIEW
# ============================================================

candidate_id = "candidate_002"

question = "What is a primary key in SQL?"

transcript = (
    "A primary key uniquely identifies each record "
    "in a database table. It must contain unique values "
    "and cannot contain NULL values."
)


# ============================================================
# FACIAL FEATURES
# ============================================================

facial_features = {

    "angry": 0.02,
    "disgust": 0.01,
    "fear": 0.03,
    "happy": 0.65,
    "neutral": 0.22,
    "sad": 0.04,
    "surprise": 0.03
}


# ============================================================
# SPEECH FEATURES
# ============================================================

speech_features = {

    "word_count": 29,

    "speaking_rate_wpm": 118.5,

    "filler_word_count": 2,

    "filler_word_ratio": 0.069,

    "audio_duration_seconds": 15.2,

    "estimated_speech_duration_seconds": 13.8,

    "estimated_pause_duration_seconds": 1.4
}


# ============================================================
# HUMAN RATINGS
# ============================================================

ratings = {

    "content_quality": 4,

    "communication_quality": 4,

    "confidence_engagement": 4,

    "overall": 4
}


# ============================================================
# RUN PIPELINE
# ============================================================

pipeline = InterviewPipeline()


record = pipeline.create_record(

    candidate_id,

    question,

    transcript,

    facial_features,

    speech_features,

    ratings
)


print("\nGenerated Interview Record:")
print("=" * 60)

for key, value in record.items():

    print(f"{key}: {value}")


# ============================================================
# SAVE
# ============================================================

pipeline.save_record(record)