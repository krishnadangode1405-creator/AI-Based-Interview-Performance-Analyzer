import re
import wave


class SpeechAnalyzer:

    def __init__(self):

        self.filler_words = {
            "um",
            "uh",
            "erm",
            "hmm",
            "like",
            "actually",
            "basically",
            "you know"
        }


    # ========================================================
    # WORD COUNT
    # ========================================================

    def count_words(self, transcript):

        words = transcript.split()

        return len(words)


    # ========================================================
    # FILLER WORDS
    # ========================================================

    def count_filler_words(self, transcript):

        text = transcript.lower()

        words = re.findall(
            r"\b[\w']+\b",
            text
        )

        count = 0

        for word in words:

            if word in self.filler_words:
                count += 1

        return count


    # ========================================================
    # AUDIO DURATION
    # ========================================================

    def get_audio_duration(self, audio_path):

        with wave.open(
            audio_path,
            "rb"
        ) as audio:

            frames = audio.getnframes()

            sample_rate = audio.getframerate()

            duration = frames / float(sample_rate)

        return duration


    # ========================================================
    # SPEAKING RATE
    # ========================================================

    def calculate_speaking_rate(
        self,
        word_count,
        duration
    ):

        if duration <= 0:

            return 0.0

        minutes = duration / 60

        return word_count / minutes


    # ========================================================
    # ANALYZE SPEECH
    # ========================================================

    def analyze(
        self,
        transcript,
        audio_path
    ):

        word_count = self.count_words(
            transcript
        )

        filler_word_count = self.count_filler_words(
            transcript
        )

        audio_duration = self.get_audio_duration(
            audio_path
        )

        speaking_rate = self.calculate_speaking_rate(
            word_count,
            audio_duration
        )

        if word_count > 0:

            filler_ratio = (
                filler_word_count /
                word_count
            )

        else:

            filler_ratio = 0.0


        # Simple estimated speech/pause values.
        # These will be improved later using
        # actual audio/VAD analysis.

        estimated_pause = (
            audio_duration * 0.10
        )

        estimated_speech = (
            audio_duration -
            estimated_pause
        )


        return {

            "word_count": word_count,

            "speaking_rate_wpm": round(
                speaking_rate,
                2
            ),

            "filler_word_count": (
                filler_word_count
            ),

            "filler_word_ratio": round(
                filler_ratio,
                4
            ),

            "audio_duration_seconds": round(
                audio_duration,
                2
            ),

            "estimated_speech_duration_seconds":
                round(
                    estimated_speech,
                    2
                ),

            "estimated_pause_duration_seconds":
                round(
                    estimated_pause,
                    2
                )
        }