import os
from datetime import datetime


class InterviewRecorder:

    def __init__(self, output_directory="data/interviews/recordings"):
        self.output_directory = output_directory

        os.makedirs(
            self.output_directory,
            exist_ok=True
        )


    def create_session(self, candidate_id):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        session_id = f"{candidate_id}_{timestamp}"

        session_directory = os.path.join(
            self.output_directory,
            session_id
        )

        os.makedirs(
            session_directory,
            exist_ok=True
        )

        print("Interview session created:")
        print(session_directory)

        return session_directory


if __name__ == "__main__":

    recorder = InterviewRecorder()

    session = recorder.create_session(
        "candidate_test"
    )

    print("\nRecording system ready.")