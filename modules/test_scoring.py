import sys
import os

# Add root directory to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from modules.scoring_engine import MultimodalScoringEngine
from modules.question_bank import QUESTION_BANK, get_all_categories, get_questions_by_category

def test_scoring():
    print("Testing MultimodalScoringEngine...")
    engine = MultimodalScoringEngine()

    mock_facial = {
        "happy": 0.35,
        "neutral": 0.50,
        "surprise": 0.05,
        "fear": 0.04,
        "sad": 0.03,
        "angry": 0.02,
        "disgust": 0.01
    }

    mock_speech = {
        "word_count": 92,
        "speaking_rate_wpm": 142.5,
        "filler_word_count": 2,
        "filler_word_ratio": 0.021,
        "audio_duration_seconds": 38.7,
        "pause_duration_seconds": 4.2
    }

    mock_content = {
        "content_word_count": 92,
        "tfidf_similarity": 0.52,
        "keyword_coverage": 0.80,
        "semantic_similarity": 0.84
    }

    transcript = "A primary key uniquely identifies each record in a database table. It ensures data integrity and cannot contain NULL."

    result = engine.evaluate(mock_facial, mock_speech, mock_content, transcript)
    
    print(f"Overall Score: {result['overall_score']} / 100")
    print(f"Overall Rating: {result['overall_rating']} / 5.0")
    print(f"Performance Tier: {result['performance_tier']}")
    print(f"Ratings: {result['ratings']}")
    print("Strengths:", result["strengths"])
    print("Improvements:", result["improvements"])
    
    assert 0 <= result["overall_score"] <= 100, "Score out of range"
    assert 1.0 <= result["overall_rating"] <= 5.0, "Rating out of range"
    assert len(result["strengths"]) > 0, "No strengths generated"
    assert len(result["improvements"]) > 0, "No improvements generated"
    print("MultimodalScoringEngine test PASSED!\n")

def test_question_bank():
    print("Testing Question Bank...")
    categories = get_all_categories()
    print("Categories found:", categories)
    assert len(categories) >= 3, "Too few categories"
    
    sql_qs = get_questions_by_category("SQL & Databases")
    assert len(sql_qs) >= 2, "SQL questions missing"
    print(f"Found {len(sql_qs)} SQL questions.")
    print("Question Bank test PASSED!\n")

if __name__ == "__main__":
    test_scoring()
    test_question_bank()
    print("ALL TESTS PASSED SUCCESSFULLY!")
