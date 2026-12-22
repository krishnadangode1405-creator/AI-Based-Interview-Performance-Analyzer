import os
import json
import pandas as pd

from modules.answer_analyzer import analyze_answer
from modules.semantic_analyzer import SemanticAnalyzer
from modules.fusion import MultimodalFusion


class InterviewPipeline:

    def __init__(self):
        print("=" * 60)
        print("INITIALIZING INTERVIEW PIPELINE")
        print("=" * 60)

        self.semantic_analyzer = SemanticAnalyzer()
        self.fusion = MultimodalFusion()

        print("Interview pipeline ready.")


    # ========================================================
    # CONTENT ANALYSIS
    # ========================================================

    def analyze_content(self, question, transcript, reference_answer=None, expected_keywords=None):

        result = analyze_answer(
            question,
            transcript,
            self.semantic_analyzer
        )

        # If a reference/ideal answer is provided, compute similarity against that as well
        semantic_sim = result["semantic_similarity"]
        tfidf_sim = result["tfidf_similarity"]
        keyword_cov = result["keyword_coverage"]

        if reference_answer:
            ref_result = analyze_answer(
                reference_answer,
                transcript,
                self.semantic_analyzer
            )
            # Use the max of question or reference similarity
            semantic_sim = max(semantic_sim, ref_result["semantic_similarity"])
            tfidf_sim = max(tfidf_sim, ref_result["tfidf_similarity"])

        matched_keywords = []
        missing_keywords = []
        if expected_keywords:
            from modules.answer_analyzer import extract_keywords
            answer_words = set(extract_keywords(transcript.lower()))
            matched_keywords = [kw for kw in expected_keywords if any(term in transcript.lower() for term in kw.lower().split())]
            missing_keywords = [kw for kw in expected_keywords if kw not in matched_keywords]
            keyword_cov = len(matched_keywords) / len(expected_keywords) if expected_keywords else keyword_cov

        return {
            "word_count": result["word_count"],
            "content_word_count": result["word_count"],  # alias for scoring_engine compatibility
            "tfidf_similarity": round(float(tfidf_sim), 4),
            "keyword_coverage": round(float(keyword_cov), 4),
            "semantic_similarity": round(float(semantic_sim), 4),
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
        }


    # ========================================================
    # CREATE INTERVIEW RECORD
    # ========================================================

    def create_record(
        self,
        candidate_id,
        question,
        transcript,
        facial_features,
        speech_features,
        ratings=None,
        reference_answer=None,
        expected_keywords=None,
        content_features=None
    ):

        # Analyze answer if not already provided
        if content_features is None:
            content_features = self.analyze_content(
                question,
                transcript,
                reference_answer=reference_answer,
                expected_keywords=expected_keywords
            )

        # Fuse all modalities
        record = self.fusion.fuse(
            facial_features,
            speech_features,
            content_features
        )


        # Add candidate information
        record["candidate_id"] = candidate_id


        # Add ratings if available
        if ratings:

            record.update(ratings)


        return record


    # ========================================================
    # SAVE RECORD
    # ========================================================

    def save_record(
        self,
        record,
        output_file="data/interviews/features.csv"
    ):

        os.makedirs(
            os.path.dirname(output_file),
            exist_ok=True
        )


        new_record = pd.DataFrame([record])


        # If file already exists, append
        if os.path.exists(output_file):

            old_data = pd.read_csv(output_file)

            # Remove old sample/template if necessary
            combined = pd.concat(
                [old_data, new_record],
                ignore_index=True
            )

        else:

            combined = new_record


        combined.to_csv(
            output_file,
            index=False
        )


        print("\nInterview record saved successfully.")
        print("File:", output_file)