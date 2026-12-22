from fusion import MultimodalFusion


# ============================================================
# SAMPLE FACIAL FEATURES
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


# ============================================================
# SAMPLE SPEECH FEATURES
# ============================================================

speech_features = {

    "word_count": 82,

    "speaking_rate_wpm": 116.29,

    "filler_word_count": 4,

    "filler_word_ratio": 0.0488,

    "audio_duration_seconds": 42.31,

    "estimated_speech_duration_seconds": 35.20,

    "estimated_pause_duration_seconds": 7.11
}


# ============================================================
# SAMPLE CONTENT FEATURES
# ============================================================

content_features = {

    "word_count": 22,

    "tfidf_similarity": 0.55,

    "keyword_coverage": 0.75,

    "semantic_similarity": 0.82
}


# ============================================================
# FUSION
# ============================================================

fusion = MultimodalFusion()

combined = fusion.fuse(
    facial_features,
    speech_features,
    content_features
)


# ============================================================
# DISPLAY
# ============================================================

print("=" * 60)
print("COMBINED MULTIMODAL FEATURES")
print("=" * 60)

for key, value in combined.items():

    print(
        f"{key}: {value}"
    )


# ============================================================
# VECTOR
# ============================================================

vector = fusion.to_vector(
    combined
)

print("\n" + "=" * 60)
print("FEATURE VECTOR")
print("=" * 60)

print(vector)

print(
    "\nVector shape:",
    vector.shape
)