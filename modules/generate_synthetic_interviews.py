import os
import sys
import random
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.scoring_engine import MultimodalScoringEngine

def generate_synthetic_interview_dataset(num_samples=50, output_path="data/interviews/features.csv"):
    """
    Generates a realistic benchmark dataset of interview candidate features
    and calculated ratings across various competency tiers (Poor to Exemplary).
    This allows training and comparing multimodal ML models (Random Forest, etc.)
    without requiring hundreds of manual recordings.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    engine = MultimodalScoringEngine()
    records = []

    # Persona archetypes to simulate real interview distributions
    # 1. Strong Technical & Confident Communicator (Overall 4 - 5)
    # 2. Competent Engineer but Nervous/High Fillers (Overall 3 - 4)
    # 3. Good Communicator but Weak Technical Answer (Overall 2 - 3)
    # 4. Underprepared / Anxious Candidate (Overall 1 - 2)

    for i in range(1, num_samples + 1):
        archetype = random.choices([1, 2, 3, 4], weights=[0.30, 0.35, 0.20, 0.15])[0]

        if archetype == 1:
            # Exemplary / Proficient
            wpm = random.uniform(125, 155)
            word_count = random.randint(70, 160)
            filler_count = random.randint(0, 3)
            audio_duration = (word_count / wpm) * 60.0 + random.uniform(2, 6)
            pause_duration = random.uniform(2.0, 5.5)
            speech_duration = audio_duration - pause_duration

            semantic_sim = random.uniform(0.68, 0.88)
            keyword_cov = random.uniform(0.65, 0.95)
            tfidf_sim = random.uniform(0.35, 0.65)

            neutral_ratio = random.uniform(0.40, 0.65)
            happy_ratio = random.uniform(0.20, 0.45)
            surprise_ratio = random.uniform(0.02, 0.08)
            fear_ratio = random.uniform(0.01, 0.04)
            sad_ratio = random.uniform(0.01, 0.03)
            angry_ratio = random.uniform(0.00, 0.02)
            disgust_ratio = random.uniform(0.00, 0.01)

        elif archetype == 2:
            # Competent but nervous/fast
            wpm = random.choice([random.uniform(90, 110), random.uniform(165, 195)])
            word_count = random.randint(50, 130)
            filler_count = random.randint(4, 9)
            audio_duration = (word_count / wpm) * 60.0 + random.uniform(3, 8)
            pause_duration = random.uniform(3.0, 7.0)
            speech_duration = audio_duration - pause_duration

            semantic_sim = random.uniform(0.52, 0.72)
            keyword_cov = random.uniform(0.50, 0.75)
            tfidf_sim = random.uniform(0.25, 0.45)

            neutral_ratio = random.uniform(0.35, 0.50)
            happy_ratio = random.uniform(0.05, 0.18)
            surprise_ratio = random.uniform(0.05, 0.12)
            fear_ratio = random.uniform(0.10, 0.25)
            sad_ratio = random.uniform(0.03, 0.08)
            angry_ratio = random.uniform(0.01, 0.05)
            disgust_ratio = random.uniform(0.01, 0.03)

        elif archetype == 3:
            # Fluent speaker, shallow answer
            wpm = random.uniform(130, 160)
            word_count = random.randint(40, 80)
            filler_count = random.randint(1, 4)
            audio_duration = (word_count / wpm) * 60.0 + random.uniform(2, 5)
            pause_duration = random.uniform(2.0, 4.0)
            speech_duration = audio_duration - pause_duration

            semantic_sim = random.uniform(0.25, 0.48)
            keyword_cov = random.uniform(0.20, 0.45)
            tfidf_sim = random.uniform(0.08, 0.25)

            neutral_ratio = random.uniform(0.45, 0.60)
            happy_ratio = random.uniform(0.20, 0.35)
            surprise_ratio = random.uniform(0.03, 0.08)
            fear_ratio = random.uniform(0.02, 0.06)
            sad_ratio = random.uniform(0.01, 0.04)
            angry_ratio = random.uniform(0.00, 0.03)
            disgust_ratio = random.uniform(0.00, 0.02)

        else:
            # Underprepared
            wpm = random.uniform(70, 105)
            word_count = random.randint(15, 45)
            filler_count = random.randint(5, 12)
            audio_duration = (word_count / wpm) * 60.0 + random.uniform(4, 10)
            pause_duration = random.uniform(4.0, 9.0)
            speech_duration = audio_duration - pause_duration

            semantic_sim = random.uniform(0.15, 0.35)
            keyword_cov = random.uniform(0.10, 0.30)
            tfidf_sim = random.uniform(0.02, 0.15)

            neutral_ratio = random.uniform(0.30, 0.45)
            happy_ratio = random.uniform(0.02, 0.10)
            surprise_ratio = random.uniform(0.05, 0.15)
            fear_ratio = random.uniform(0.20, 0.38)
            sad_ratio = random.uniform(0.08, 0.20)
            angry_ratio = random.uniform(0.02, 0.08)
            disgust_ratio = random.uniform(0.02, 0.06)

        # Normalize emotion vector sum to 1.0
        tot_emo = happy_ratio + neutral_ratio + surprise_ratio + fear_ratio + sad_ratio + angry_ratio + disgust_ratio
        emotions = {
            "angry": round(angry_ratio / tot_emo, 4),
            "disgust": round(disgust_ratio / tot_emo, 4),
            "fear": round(fear_ratio / tot_emo, 4),
            "happy": round(happy_ratio / tot_emo, 4),
            "neutral": round(neutral_ratio / tot_emo, 4),
            "sad": round(sad_ratio / tot_emo, 4),
            "surprise": round(surprise_ratio / tot_emo, 4)
        }

        filler_ratio = round(filler_count / word_count if word_count > 0 else 0.0, 4)

        speech_feats = {
            "word_count": word_count,
            "speaking_rate_wpm": round(wpm, 2),
            "filler_word_count": filler_count,
            "filler_word_ratio": filler_ratio,
            "audio_duration_seconds": round(audio_duration, 2),
            "speech_duration_seconds": round(speech_duration, 2),
            "pause_duration_seconds": round(pause_duration, 2)
        }

        content_feats = {
            "content_word_count": word_count,
            "tfidf_similarity": round(tfidf_sim, 4),
            "keyword_coverage": round(keyword_cov, 4),
            "semantic_similarity": round(semantic_sim, 4)
        }

        # Evaluate score via rubric
        eval_res = engine.evaluate(emotions, speech_feats, content_feats)
        ratings = eval_res["ratings"]

        # Discretize ratings to clean integer/half-integer values for classification
        overall_cat = int(round(ratings["overall"]))
        overall_cat = max(1, min(5, overall_cat))

        record = {
            "emotion_angry": emotions["angry"],
            "emotion_disgust": emotions["disgust"],
            "emotion_fear": emotions["fear"],
            "emotion_happy": emotions["happy"],
            "emotion_neutral": emotions["neutral"],
            "emotion_sad": emotions["sad"],
            "emotion_surprise": emotions["surprise"],
            "speech_word_count": word_count,
            "speaking_rate_wpm": round(wpm, 2),
            "filler_word_count": filler_count,
            "filler_word_ratio": filler_ratio,
            "audio_duration_seconds": round(audio_duration, 2),
            "speech_duration_seconds": round(speech_duration, 2),
            "pause_duration_seconds": round(pause_duration, 2),
            "content_word_count": word_count,
            "tfidf_similarity": round(tfidf_sim, 4),
            "keyword_coverage": round(keyword_cov, 4),
            "semantic_similarity": round(semantic_sim, 4),
            "candidate_id": f"candidate_bench_{i:03d}",
            "content_quality": float(int(round(ratings["content_quality"]))),
            "communication_quality": float(int(round(ratings["communication_quality"]))),
            "confidence_engagement": float(int(round(ratings["confidence_engagement"]))),
            "overall": float(overall_cat)
        }
        records.append(record)

    df_synth = pd.DataFrame(records)

    # Append to existing records if file exists, or create new
    if os.path.exists(output_path):
        existing_df = pd.read_csv(output_path)
        # Filter out completely blank rows
        existing_df = existing_df.dropna(subset=["overall"])
        combined_df = pd.concat([existing_df, df_synth], ignore_index=True)
    else:
        combined_df = df_synth

    combined_df.to_csv(output_path, index=False)
    print(f"Successfully generated {num_samples} synthetic interview samples.")
    print(f"Total dataset size now: {len(combined_df)} records.")
    print("\nTarget 'overall' distribution:")
    print(combined_df["overall"].value_counts().sort_index())
    return combined_df

if __name__ == "__main__":
    generate_synthetic_interview_dataset(num_samples=60)
