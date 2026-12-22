import os
import sys

from modules.speech.real_speech_pipeline import RealSpeechPipeline
from modules.facial.video_emotion_analyzer import VideoEmotionAnalyzer
from modules.interview_pipeline import InterviewPipeline
from modules.scoring_engine import MultimodalScoringEngine


class CompleteInterviewPipeline:

    def __init__(self, model_path="models/emotion_cnn_best.keras"):

        print("=" * 60)
        print("INITIALIZING COMPLETE INTERVIEW PIPELINE")
        print("=" * 60)

        # Speech system
        self.speech_pipeline = RealSpeechPipeline()

        # Facial system
        self.facial_analyzer = VideoEmotionAnalyzer(
            model_path=model_path,
            frame_skip=10
        )

        # Content + fusion system
        self.interview_pipeline = InterviewPipeline()

        # Rubric scoring engine
        self.scoring_engine = MultimodalScoringEngine()

        print("\nComplete pipeline ready.")


    # ========================================================
    # PROCESS COMPLETE INTERVIEW
    # ========================================================

    def process(
        self,
        candidate_id,
        question,
        video_path,
        audio_path,
        ratings=None,
        reference_answer=None,
        expected_keywords=None,
        save=True
    ):

        print("\n" + "=" * 60)
        print("PROCESSING INTERVIEW")
        print("=" * 60)


        # ----------------------------------------------------
        # 1. SPEECH ANALYSIS
        # ----------------------------------------------------

        print("\n[1/3] Processing audio...")

        speech_result = self.speech_pipeline.process(
            audio_path
        )

        transcript = speech_result["transcript"]

        speech_features = speech_result[
            "speech_features"
        ]


        print("\nTranscript:")
        print(transcript)


        # ----------------------------------------------------
        # 2. FACIAL ANALYSIS
        # ----------------------------------------------------

        print("\n[2/3] Processing video...")

        facial_features = (
            self.facial_analyzer.analyze_video(
                video_path
            )
        )


        # ----------------------------------------------------
        # 3. CONTENT + SCORING + FUSION
        # ----------------------------------------------------

        print("\n[3/3] Processing answer content & scoring...")

        content_features = self.interview_pipeline.analyze_content(
            question=question,
            transcript=transcript,
            reference_answer=reference_answer,
            expected_keywords=expected_keywords
        )

        # Evaluate candidate using rubric scoring engine
        evaluation = self.scoring_engine.evaluate(
            facial_features=facial_features,
            speech_features=speech_features,
            content_features=content_features,
            transcript=transcript
        )

        # If human ratings not explicitly provided, use evaluated ratings
        if ratings is None:
            ratings = evaluation["ratings"]

        record = self.interview_pipeline.create_record(
            candidate_id=candidate_id,
            question=question,
            transcript=transcript,
            facial_features=facial_features,
            speech_features=speech_features,
            ratings=ratings,
            content_features=content_features
        )


        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

        if save:
            self.interview_pipeline.save_record(
                record
            )


        return {
            "candidate_id": candidate_id,
            "question": question,
            "transcript": transcript,
            "facial_features": facial_features,
            "speech_features": speech_features,
            "content_features": content_features,
            "evaluation": evaluation,
            "record": record
        }


# ============================================================
# COMMAND-LINE TEST
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) < 4:

        print("\nUsage:")

        print(
            "python modules\\complete_interview_pipeline.py "
            "<model_path> <video_path> <audio_path>"
        )

        sys.exit()


    model_path = sys.argv[1]

    video_path = sys.argv[2]

    audio_path = sys.argv[3]


    # --------------------------------------------------------
    # CHECK FILES
    # --------------------------------------------------------

    if not os.path.exists(model_path):

        print("ERROR: Model not found:")
        print(model_path)

        sys.exit()


    if not os.path.exists(video_path):

        print("ERROR: Video not found:")
        print(video_path)

        sys.exit()


    if not os.path.exists(audio_path):

        print("ERROR: Audio not found:")
        print(audio_path)

        sys.exit()


    # --------------------------------------------------------
    # QUESTION
    # --------------------------------------------------------

    question = input(
        "\nEnter interview question:\n"
    )


    candidate_id = input(
        "\nEnter candidate ID:\n"
    )


    # --------------------------------------------------------
    # RUN
    # --------------------------------------------------------

    pipeline = CompleteInterviewPipeline(
        model_path
    )


    result = pipeline.process(

        candidate_id=candidate_id,

        question=question,

        video_path=video_path,

        audio_path=audio_path
    )


    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("COMPLETE INTERVIEW RESULT")
    print("=" * 60)

    print("\nCandidate:")
    print(result["candidate_id"])

    print("\nTranscript:")
    print(result["transcript"])

    print("\nFacial Features:")

    for key, value in result[
        "facial_features"
    ].items():

        print(
            f"{key}: {value}"
        )

    print("\nSpeech Features:")

    for key, value in result[
        "speech_features"
    ].items():

        print(
            f"{key}: {value}"
        )

    print("\nComplete feature record generated.")