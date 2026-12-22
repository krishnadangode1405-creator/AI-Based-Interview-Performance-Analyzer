import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.question_bank import get_5_question_interview_set
from modules.scoring_engine import MultimodalScoringEngine
from modules.vision_analyzer import ComprehensiveVisionAnalyzer
import numpy as np

def test_virtual_flow():
    print("Testing 5-Question Interview Pipeline...")
    questions = get_5_question_interview_set("Software Engineer")
    assert len(questions) == 5, f"Expected 5 questions, got {len(questions)}"
    for idx, q in enumerate(questions):
        print(f"  Q{idx+1}: {q['question'][:50]}... ({q['category']})")

    print("\nTesting Vision Analyzer with synthetic frame...")
    analyzer = ComprehensiveVisionAnalyzer()
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    processed = analyzer.process_frame(dummy_frame, draw_hud=True)
    assert processed.shape == dummy_frame.shape, "Frame dimension mismatch"
    summary = analyzer.get_session_summary()
    print("Vision summary keys:", list(summary.keys()))

    print("\nTesting Full 5-Question Scoring Aggregation...")
    scoring_engine = MultimodalScoringEngine()

    mock_recorded_answers = []
    for q in questions:
        mock_text = q["ideal_summary"]
        mock_speech = {
            "word_count": len(mock_text.split()),
            "speaking_rate_wpm": 136.0,
            "filler_word_count": 1,
            "filler_word_ratio": 0.015,
            "audio_duration_seconds": 25.0,
            "speech_duration_seconds": 22.0,
            "pause_duration_seconds": 3.0
        }
        mock_facial = {
            "happy": 0.30, "neutral": 0.55, "surprise": 0.05,
            "fear": 0.04, "sad": 0.03, "angry": 0.02, "disgust": 0.01
        }
        mock_vision = {
            "eye_contact_score": 86.0,
            "eye_contact_ratio": 0.84,
            "posture_score": 88.0,
            "slouch_ratio": 0.05
        }
        content_res = {
            "word_count": len(mock_text.split()),
            "tfidf_similarity": 0.45,
            "keyword_coverage": 0.80,
            "semantic_similarity": 0.85
        }
        eval_res = scoring_engine.evaluate(
            facial_features=mock_facial,
            speech_features=mock_speech,
            content_features=content_res,
            transcript=mock_text,
            vision_metrics=mock_vision
        )
        mock_recorded_answers.append({
            "question_data": q,
            "transcript": mock_text,
            "speech_features": mock_speech,
            "facial_features": mock_facial,
            "content_features": content_res,
            "vision_metrics": mock_vision,
            "evaluation": eval_res
        })

    final_report = scoring_engine.evaluate_full_interview(mock_recorded_answers)
    print("\n=== FINAL REPORT RESULT ===")
    print(f"Total Score: {final_report['total_score']} / 100")
    print(f"Rating: {final_report['total_rating']} / 5.0")
    print(f"Hiring Recommendation: {final_report['hiring_recommendation']}")
    print(f"Avg Content: {final_report['avg_content']}")
    print(f"Avg Eye Contact: {final_report['avg_eye_contact']}")
    print(f"Avg Posture: {final_report['avg_posture']}")
    print("Strengths:", final_report["strengths"])
    print("Improvements:", final_report["improvements"])

    assert 0 <= final_report["total_score"] <= 100
    assert len(final_report["strengths"]) > 0
    assert len(final_report["improvements"]) > 0
    print("\nALL 5-QUESTION PIPELINE TESTS PASSED!")

if __name__ == "__main__":
    test_virtual_flow()
