import os
import cv2
import wave
import threading
import numpy as np
import streamlit as st

from datetime import datetime
from streamlit_webrtc import webrtc_streamer, WebRtcMode


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Interview Recorder",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Interview Recorder")

st.write(
    "Record your interview answer using camera and microphone."
)


# ============================================================
# RECORDER CLASS
# ============================================================

class InterviewRecorder:

    def __init__(self, candidate_id):

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.session_id = f"{candidate_id}_{timestamp}"

        self.output_dir = os.path.join(
            "data",
            "interviews",
            "recordings",
            self.session_id
        )

        os.makedirs(
            self.output_dir,
            exist_ok=True
        )

        self.video_path = os.path.join(
            self.output_dir,
            "interview.mp4"
        )

        self.audio_path = os.path.join(
            self.output_dir,
            "interview.wav"
        )

        self.video_writer = None
        self.audio_frames = []

        self.lock = threading.Lock()

        self.active = True

        print("Recording session:")
        print(self.output_dir)


    # ========================================================
    # VIDEO
    # ========================================================

    def add_video_frame(self, frame):

        if not self.active:
            return

        image = frame.to_ndarray(
            format="bgr24"
        )

        height, width = image.shape[:2]

        with self.lock:

            if self.video_writer is None:

                fourcc = cv2.VideoWriter_fourcc(
                    *"mp4v"
                )

                self.video_writer = cv2.VideoWriter(
                    self.video_path,
                    fourcc,
                    30,
                    (width, height)
                )

            self.video_writer.write(image)


    # ========================================================
    # AUDIO
    # ========================================================

    def add_audio_frame(self, frame):

        if not self.active:
            return

        audio = frame.to_ndarray()

        with self.lock:

            self.audio_frames.append(
                audio.copy()
            )


    # ========================================================
    # STOP
    # ========================================================

    def stop(self):

        self.active = False

        with self.lock:

            if self.video_writer is not None:

                self.video_writer.release()

                self.video_writer = None


            if self.audio_frames:

                audio_data = np.concatenate(
                    self.audio_frames,
                    axis=1
                )

                audio_data = audio_data.T

                audio_data = np.asarray(
                    audio_data
                )

                # Convert floating point audio
                # to 16-bit PCM

                if np.issubdtype(
                    audio_data.dtype,
                    np.floating
                ):

                    audio_data = np.clip(
                        audio_data,
                        -1.0,
                        1.0
                    )

                    audio_data = (
                        audio_data * 32767
                    ).astype(
                        np.int16
                    )

                else:

                    audio_data = audio_data.astype(
                        np.int16
                    )


                # Determine channels

                if len(audio_data.shape) == 1:

                    channels = 1

                else:

                    channels = audio_data.shape[1]


                # Save WAV

                with wave.open(
                    self.audio_path,
                    "wb"
                ) as wav_file:

                    wav_file.setnchannels(
                        channels
                    )

                    wav_file.setsampwidth(
                        2
                    )

                    wav_file.setframerate(
                        48000
                    )

                    wav_file.writeframes(
                        audio_data.tobytes()
                    )


        return {
            "session_id": self.session_id,
            "video": self.video_path,
            "audio": self.audio_path
        }


# ============================================================
# SESSION SETUP
# ============================================================

candidate_id = st.text_input(
    "Candidate ID",
    value="candidate_test"
)


if "recorder" not in st.session_state:

    st.session_state.recorder = None

    st.session_state.recording_started = False

    st.session_state.recording_finished = False


# ============================================================
# CREATE RECORDER
# ============================================================

if st.session_state.recorder is None:

    st.session_state.recorder = InterviewRecorder(
        candidate_id
    )


recorder = st.session_state.recorder


# ============================================================
# VIDEO CALLBACK
# ============================================================

def video_frame_callback(frame):

    recorder.add_video_frame(frame)

    return frame


# ============================================================
# AUDIO CALLBACK
# ============================================================

def audio_frame_callback(frame):

    recorder.add_audio_frame(frame)

    return frame


# ============================================================
# WEBRTC
# ============================================================

ctx = webrtc_streamer(

    key="interview_recorder",

    mode=WebRtcMode.SENDRECV,

    video_frame_callback=video_frame_callback,

    audio_frame_callback=audio_frame_callback,

    media_stream_constraints={
        "video": True,
        "audio": True
    },

    async_processing=True
)


# ============================================================
# RECORDING STATUS
# ============================================================

if ctx.state.playing:

    st.success(
        "🔴 Recording in progress..."
    )

    st.session_state.recording_started = True


else:

    if st.session_state.recording_started:

        if not st.session_state.recording_finished:

            result = recorder.stop()

            st.session_state.recording_finished = True

            st.success(
                "✅ Recording saved successfully."
            )

            st.write(
                "Video:",
                result["video"]
            )

            st.write(
                "Audio:",
                result["audio"]
            )

        else:

            st.info(
                "Recording has finished."
            )

    else:

        st.info(
            "Click START above to begin recording."
        )