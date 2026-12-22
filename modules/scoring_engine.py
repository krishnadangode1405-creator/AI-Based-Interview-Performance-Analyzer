import numpy as np
from typing import Optional, Dict, Any, List


class MultimodalScoringEngine:
    """
    Rubric-based multimodal interview evaluation engine.
    Computes objective scores (0 - 100) and standard 1 - 5 ratings across:
    1. Content & Relevance (40%)
    2. Communication & Delivery (35%)
    3. Confidence & Composure (25%)
    """

    def __init__(
        self,
        weight_content=0.40,
        weight_communication=0.35,
        weight_confidence=0.25
    ):
        self.w_content = weight_content
        self.w_comm = weight_communication
        self.w_conf = weight_confidence

    # ========================================================
    # 1. CONTENT & RELEVANCE SCORING (0 - 100)
    # ========================================================
    def evaluate_content(self, content_features, transcript=""):
        """
        Evaluates semantic similarity, keyword coverage, and depth.
        """
        semantic_sim = float(content_features.get("semantic_similarity", 0.0))
        keyword_cov = float(content_features.get("keyword_coverage", 0.0))
        tfidf_sim = float(content_features.get("tfidf_similarity", 0.0))
        word_count = int(content_features.get("content_word_count", 0))

        # Semantic relevance component (0 - 45 points)
        # SentenceTransformer cosine similarity typically ranges 0.2 - 0.85
        # Scale: below 0.25 -> 0, above 0.75 -> 45
        normalized_semantic = np.clip((semantic_sim - 0.20) / 0.55, 0.0, 1.0)
        semantic_points = normalized_semantic * 45.0

        # Keyword alignment component (0 - 35 points)
        # Combines keyword coverage and tf-idf similarity
        keyword_points = (0.7 * keyword_cov + 0.3 * np.clip(tfidf_sim * 2.0, 0, 1)) * 35.0

        # Answer length & depth component (0 - 20 points)
        # Ideal interview answer: 40 - 250 words
        if word_count < 15:
            length_points = (word_count / 15.0) * 8.0
        elif 15 <= word_count < 40:
            length_points = 8.0 + ((word_count - 15) / 25.0) * 8.0
        elif 40 <= word_count <= 250:
            length_points = 20.0
        elif 250 < word_count <= 400:
            # Slightly long but acceptable
            length_points = 18.0
        else:
            # Too rambling
            length_points = 14.0

        content_score = round(float(semantic_points + keyword_points + length_points), 1)
        content_score = float(np.clip(content_score, 0.0, 100.0))

        return {
            "score": content_score,
            "semantic_points": round(semantic_points, 1),
            "keyword_points": round(keyword_points, 1),
            "length_points": round(length_points, 1),
            "word_count": word_count
        }

    # ========================================================
    # 2. COMMUNICATION & DELIVERY SCORING (0 - 100)
    # ========================================================
    def evaluate_communication(self, speech_features):
        """
        Evaluates speech pace (WPM), filler word frequency, and pauses.
        Ideal speaking rate: 120 - 160 words per minute (WPM).
        """
        wpm = float(speech_features.get("speaking_rate_wpm", 0.0))
        filler_count = int(speech_features.get("filler_word_count", 0))
        filler_ratio = float(speech_features.get("filler_word_ratio", 0.0))
        audio_dur = float(speech_features.get("audio_duration_seconds", 0.0))
        pause_dur = float(speech_features.get("pause_duration_seconds", 0.0))

        # Speaking pace score (0 - 45 points)
        # Optimal: 120-160 WPM -> 45 pts
        # Acceptable: 100-120 or 160-180 WPM -> 35-42 pts
        # Sub-optimal: <90 or >190 WPM -> reduced
        if 120 <= wpm <= 160:
            pace_points = 45.0
        elif 100 <= wpm < 120:
            pace_points = 35.0 + ((wpm - 100) / 20.0) * 10.0
        elif 160 < wpm <= 185:
            pace_points = 45.0 - ((wpm - 160) / 25.0) * 10.0
        elif 70 <= wpm < 100:
            pace_points = 20.0 + ((wpm - 70) / 30.0) * 15.0
        elif 185 < wpm <= 220:
            pace_points = 35.0 - ((wpm - 185) / 35.0) * 15.0
        elif wpm > 220:
            pace_points = 15.0
        else: # wpm < 70
            pace_points = max(5.0, (wpm / 70.0) * 20.0)

        # Fluency / Filler word score (0 - 35 points)
        # Optimal: filler_ratio <= 0.02 (2%) -> 35 pts
        # Severe penalty if filler_ratio > 0.08 (8%)
        if filler_ratio <= 0.02:
            filler_points = 35.0
        elif filler_ratio <= 0.05:
            filler_points = 35.0 - ((filler_ratio - 0.02) / 0.03) * 12.0
        elif filler_ratio <= 0.09:
            filler_points = 23.0 - ((filler_ratio - 0.05) / 0.04) * 13.0
        else:
            filler_points = max(5.0, 10.0 - (filler_ratio - 0.09) * 50.0)

        # Pauses & rhythm score (0 - 20 points)
        # Pause ratio = pause_dur / audio_dur (normal is 10% - 25%)
        pause_ratio = (pause_dur / audio_dur) if audio_dur > 0 else 0.15
        if 0.08 <= pause_ratio <= 0.28:
            pause_points = 20.0
        elif pause_ratio < 0.08:
            pause_points = 16.0  # Slightly rushed, few pauses
        else:
            # Excessive silence
            pause_points = max(6.0, 20.0 - ((pause_ratio - 0.28) / 0.30) * 14.0)

        comm_score = round(float(pace_points + filler_points + pause_points), 1)
        comm_score = float(np.clip(comm_score, 0.0, 100.0))

        return {
            "score": comm_score,
            "pace_points": round(pace_points, 1),
            "filler_points": round(filler_points, 1),
            "pause_points": round(pause_points, 1),
            "wpm": round(wpm, 1),
            "filler_count": filler_count,
            "filler_ratio": round(filler_ratio, 4)
        }

    # ========================================================
    # 3. CONFIDENCE & COMPOSURE SCORING (0 - 100)
    # ========================================================
    def evaluate_confidence(self, facial_features):
        """
        Evaluates non-verbal composure from facial emotion distribution.
        Positive/composed states: happy, neutral.
        High stress/tension states: fear, angry, sad, disgust.
        Surprise can be natural engagement if moderate.
        """
        happy = float(facial_features.get("happy", facial_features.get("emotion_happy", 0.0)))
        neutral = float(facial_features.get("neutral", facial_features.get("emotion_neutral", 0.0)))
        surprise = float(facial_features.get("surprise", facial_features.get("emotion_surprise", 0.0)))
        fear = float(facial_features.get("fear", facial_features.get("emotion_fear", 0.0)))
        sad = float(facial_features.get("sad", facial_features.get("emotion_sad", 0.0)))
        angry = float(facial_features.get("angry", facial_features.get("emotion_angry", 0.0)))
        disgust = float(facial_features.get("disgust", facial_features.get("emotion_disgust", 0.0)))

        # Total detected signal
        total = happy + neutral + surprise + fear + sad + angry + disgust
        if total <= 0.001:
            # No face or flat signal
            return {
                "score": 50.0,
                "dominant_emotion": "neutral",
                "composed_ratio": 0.5,
                "stress_ratio": 0.0
            }

        composed_weight = neutral * 0.85 + happy * 1.0 + surprise * 0.4
        stress_weight = fear * 1.0 + sad * 0.8 + angry * 1.0 + disgust * 0.9

        # Base composure score out of 100
        # High neutral + happy indicates professional composure
        composure_ratio = composed_weight / total
        stress_ratio = stress_weight / total

        # Compute score:
        conf_score = (composure_ratio * 80.0) + (max(0.0, 1.0 - stress_ratio * 1.8) * 20.0)

        # If candidate smiles pleasantly (happy > 0.15), bonus up to 5 pts
        if happy > 0.15:
            conf_score += min(5.0, happy * 15.0)

        conf_score = round(float(np.clip(conf_score, 10.0, 100.0)), 1)

        # Determine dominant emotion
        emotions_dict = {
            "Happy": happy,
            "Neutral": neutral,
            "Surprise": surprise,
            "Fear": fear,
            "Sad": sad,
            "Angry": angry,
            "Disgust": disgust
        }
        dominant = max(emotions_dict, key=emotions_dict.get)

        return {
            "score": conf_score,
            "dominant_emotion": dominant,
            "composed_ratio": round(composure_ratio, 3),
            "stress_ratio": round(stress_ratio, 3)
        }

    # ========================================================
    # 4. EYE CONTACT & POSTURE SCORING (0 - 100)
    # ========================================================
    def evaluate_nonverbal_presence(self, vision_metrics: Optional[Dict[str, Any]] = None):
        """
        Evaluates real-time gaze eye contact and upright posture.
        """
        if not vision_metrics:
            return {
                "eye_contact_score": 80.0,
                "eye_contact_ratio": 0.80,
                "posture_score": 85.0,
                "slouch_ratio": 0.05,
                "combined_score": 82.5
            }

        eye_contact_score = float(vision_metrics.get("eye_contact_score", 80.0))
        eye_contact_ratio = float(vision_metrics.get("eye_contact_ratio", 0.80))
        posture_score = float(vision_metrics.get("posture_score", 85.0))
        slouch_ratio = float(vision_metrics.get("slouch_ratio", 0.05))

        combined_score = round(0.50 * eye_contact_score + 0.50 * posture_score, 1)

        return {
            "eye_contact_score": eye_contact_score,
            "eye_contact_ratio": eye_contact_ratio,
            "posture_score": posture_score,
            "slouch_ratio": slouch_ratio,
            "combined_score": combined_score
        }

    # ========================================================
    # 5. OVERALL COMPOSITE EVALUATION (SINGLE ANSWER)
    # ========================================================
    def evaluate(
        self,
        facial_features,
        speech_features,
        content_features,
        transcript="",
        vision_metrics=None
    ):
        content_res = self.evaluate_content(content_features, transcript)
        comm_res = self.evaluate_communication(speech_features)
        conf_res = self.evaluate_confidence(facial_features)
        presence_res = self.evaluate_nonverbal_presence(vision_metrics)

        # 4-Pillar corporate weighting:
        # Content: 35%, Communication: 25%, Posture/Eye Contact: 20%, Confidence: 20%
        overall_score = round(
            0.35 * content_res["score"] +
            0.25 * comm_res["score"] +
            0.20 * presence_res["combined_score"] +
            0.20 * conf_res["score"],
            1
        )
        overall_score = float(np.clip(overall_score, 0.0, 100.0))

        def score_to_rating(score):
            rating = 1.0 + (score / 100.0) * 4.0
            return round(float(rating), 1)

        overall_rating = score_to_rating(overall_score)

        if overall_score >= 88:
            tier = "Exemplary"
            badge_color = "#10B981"
        elif overall_score >= 75:
            tier = "Proficient"
            badge_color = "#3B82F6"
        elif overall_score >= 60:
            tier = "Competent"
            badge_color = "#F59E0B"
        elif overall_score >= 45:
            tier = "Needs Improvement"
            badge_color = "#F97316"
        else:
            tier = "Unsatisfactory"
            badge_color = "#EF4444"

        strengths, improvements = self._generate_feedback(
            content_res,
            comm_res,
            conf_res,
            overall_score,
            presence_res
        )

        return {
            "overall_score": overall_score,
            "overall_rating": overall_rating,
            "performance_tier": tier,
            "badge_color": badge_color,
            "content": content_res,
            "communication": comm_res,
            "confidence": conf_res,
            "presence": presence_res,
            "ratings": {
                "content_quality": score_to_rating(content_res["score"]),
                "communication_quality": score_to_rating(comm_res["score"]),
                "confidence_engagement": score_to_rating(conf_res["score"]),
                "posture_gaze": score_to_rating(presence_res["combined_score"]),
                "overall": overall_rating
            },
            "strengths": strengths,
            "improvements": improvements
        }

    # ========================================================
    # 6. AGGREGATED 5-QUESTION INTERVIEW EVALUATION
    # ========================================================
    def evaluate_full_interview(self, questions_results: list):
        """
        Aggregates results across all 5 interview questions into a final corporate report.
        """
        if not questions_results:
            return None

        n = len(questions_results)
        avg_content = np.mean([q["evaluation"]["content"]["score"] for q in questions_results])
        avg_comm = np.mean([q["evaluation"]["communication"]["score"] for q in questions_results])
        avg_conf = np.mean([q["evaluation"]["confidence"]["score"] for q in questions_results])
        avg_eye = np.mean([q["evaluation"]["presence"]["eye_contact_score"] for q in questions_results])
        avg_posture = np.mean([q["evaluation"]["presence"]["posture_score"] for q in questions_results])
        avg_presence = np.mean([q["evaluation"]["presence"]["combined_score"] for q in questions_results])

        total_score = round(
            0.35 * avg_content +
            0.25 * avg_comm +
            0.20 * avg_presence +
            0.20 * avg_conf,
            1
        )
        total_score = float(np.clip(total_score, 0.0, 100.0))
        total_rating = round(1.0 + (total_score / 100.0) * 4.0, 1)

        if total_score >= 88:
            tier = "Exemplary Candidate"
            tier_color = "#10B981"
            hiring_rec = "Strong Hire (Exceeds Expectations)"
        elif total_score >= 75:
            tier = "Proficient Candidate"
            tier_color = "#3B82F6"
            hiring_rec = "Hire (Meets Corporate Standards)"
        elif total_score >= 60:
            tier = "Competent Candidate"
            tier_color = "#F59E0B"
            hiring_rec = "Borderline / Needs Follow-up Round"
        elif total_score >= 45:
            tier = "Needs Development"
            tier_color = "#F97316"
            hiring_rec = "Do Not Hire at This Time"
        else:
            tier = "Unsatisfactory"
            tier_color = "#EF4444"
            hiring_rec = "Rejection"

        # Synthesize cross-cutting feedback
        all_strengths = []
        all_improvements = []

        # Eye contact feedback
        if avg_eye >= 80:
            all_strengths.append(f"Excellent camera eye contact ({avg_eye:.0f}%), conveying strong engagement and focus.")
        else:
            all_improvements.append(f"Eye contact dropped to {avg_eye:.0f}%. Practice looking directly into the webcam rather than looking around the room.")

        # Posture feedback
        if avg_posture >= 80:
            all_strengths.append(f"Maintained an upright, professional seated posture ({avg_posture:.0f}/100) throughout the session.")
        else:
            all_improvements.append(f"Detected instances of slouching or head tilting (Posture Score: {avg_posture:.0f}/100). Adjust your chair height and sit back upright.")

        # Speech pace & fillers
        total_fillers = sum([q["evaluation"]["communication"]["filler_count"] for q in questions_results])
        avg_wpm = np.mean([q["evaluation"]["communication"]["wpm"] for q in questions_results])
        if total_fillers <= 5:
            all_strengths.append(f"Exceptional vocal clarity with only {total_fillers} filler words across all 5 answers.")
        else:
            all_improvements.append(f"Detected {total_fillers} filler words across the interview. Pause silently instead of saying 'um' or 'like'.")

        if 120 <= avg_wpm <= 160:
            all_strengths.append(f"Consistent and natural speaking tempo ({avg_wpm:.0f} WPM).")

        # Technical depth
        if avg_content >= 75:
            all_strengths.append(f"Strong technical accuracy and domain keyword coverage across questions ({avg_content:.0f}/100).")
        else:
            all_improvements.append(f"Technical depth can be strengthened ({avg_content:.0f}/100). Elaborate more on architectural nuances and edge cases.")

        return {
            "total_score": total_score,
            "total_rating": total_rating,
            "tier": tier,
            "tier_color": tier_color,
            "hiring_recommendation": hiring_rec,
            "avg_content": round(avg_content, 1),
            "avg_communication": round(avg_comm, 1),
            "avg_confidence": round(avg_conf, 1),
            "avg_eye_contact": round(avg_eye, 1),
            "avg_posture": round(avg_posture, 1),
            "total_filler_words": total_fillers,
            "avg_wpm": round(avg_wpm, 1),
            "strengths": all_strengths,
            "improvements": all_improvements,
            "questions_results": questions_results
        }

    # ========================================================
    # 7. AUTOMATED FEEDBACK GENERATOR
    # ========================================================
    def _generate_feedback(self, content_res, comm_res, conf_res, overall, presence_res=None):
        strengths = []
        improvements = []

        # Content feedback
        if content_res["semantic_points"] >= 30:
            strengths.append("Strong semantic alignment with the interview question.")
        else:
            improvements.append("Answer drifted away from the core question; focus directly on key concepts.")

        if content_res["keyword_points"] >= 25:
            strengths.append("Excellent use of domain-specific terminology and relevant keywords.")
        else:
            improvements.append("Incorporate more technical/domain keywords to demonstrate depth of knowledge.")

        if content_res["word_count"] < 25:
            improvements.append(f"Answer was very brief ({content_res['word_count']} words). Elaborate with examples or the STAR method.")
        elif content_res["word_count"] >= 60:
            strengths.append(f"Thorough and well-developed response ({content_res['word_count']} words).")

        # Communication feedback
        wpm = comm_res["wpm"]
        if 120 <= wpm <= 160:
            strengths.append(f"Ideal speaking pace ({wpm:.0f} WPM). Easy to follow and articulate.")
        elif wpm < 110:
            improvements.append(f"Speaking rate was slow ({wpm:.0f} WPM). Aim for 125-150 WPM to sound more energetic.")
        elif wpm > 175:
            improvements.append(f"Speaking rate was fast ({wpm:.0f} WPM). Slow down and use strategic pauses.")

        if comm_res["filler_count"] <= 2:
            strengths.append("Crisp vocal delivery with minimal filler words.")
        else:
            improvements.append(f"Detected {comm_res['filler_count']} filler words ({comm_res['filler_ratio']*100:.1f}% ratio). Practice replacing 'um' and 'like' with brief silent pauses.")

        # Non-verbal presence (Eye contact & Posture)
        if presence_res:
            if presence_res["eye_contact_score"] >= 80:
                strengths.append(f"Maintained steady eye contact with the camera ({presence_res['eye_contact_ratio']*100:.0f}%).")
            else:
                improvements.append("Gaze wandered away from the camera. Look directly into the webcam lens.")

            if presence_res["posture_score"] >= 80:
                strengths.append("Demonstrated upright, professional interview posture.")
            else:
                improvements.append("Slight slouching or head tilting noticed. Keep your back straight and shoulders relaxed.")

        # Confidence feedback
        if conf_res["score"] >= 75:
            strengths.append(f"Calm, confident, and professional demeanor (dominant emotion: {conf_res['dominant_emotion']}).")
        else:
            if conf_res["stress_ratio"] > 0.25:
                improvements.append("Non-verbal cues showed signs of anxiety or tension. Practice deep breathing and maintain steady eye contact.")
            else:
                improvements.append("Engage more dynamically with subtle smiles and attentive facial expressions.")

        # Ensure at least 1 in each
        if not strengths:
            strengths.append("Demonstrated willingness to tackle the question and completed the recording.")
        if not improvements:
            improvements.append("Outstanding performance! Continue refining concise articulation for executive-level delivery.")

        return strengths, improvements
