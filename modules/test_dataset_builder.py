from dataset_builder import (
    MultimodalDatasetBuilder
)


# ============================================================
# SAMPLE FEATURES
# ============================================================

facial_features = {

    "angry": 0.02,
    "disgust": 0.01,
    "fear": 0.03,
    "happy": 0.72,
    "neutral": 0.18,
    "sad": 0.03,
    "surprise": 0.01
}


speech_features = {

    "word_count": 82,
    "speaking_rate_wpm": 116.29,
    "filler_word_count": 4,
    "filler_word_ratio": 0.0488,
    "audio_duration_seconds": 42.31,
    "estimated_speech_duration_seconds": 35.20,
    "estimated_pause_duration_seconds": 7.11
}


content_features = {

    "word_count": 22,
    "tfidf_similarity": 0.55,
    "keyword_coverage": 0.75,
    "semantic_similarity": 0.82
}


ratings = {

    "content_quality": 4,
    "communication_quality": 4,
    "confidence_engagement": 3,
    "overall": 4
}


# ============================================================
# BUILD DATASET
# ============================================================

builder = MultimodalDatasetBuilder(
    "data/interviews/features.csv"
)


record = builder.add_interview(
    "candidate_001",
    facial_features,
    speech_features,
    content_features,
    ratings
)


builder.save([record])


print("\nDataset record created:")
print(record)