import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode
import av


st.set_page_config(
    page_title="Interview Recording Test",
    layout="centered"
)

st.title("🎥 Interview Recording Test")

st.write(
    "Allow camera and microphone permission when your browser asks."
)


def video_frame_callback(frame):
    return frame


webrtc_streamer(
    key="interview_test",
    mode=WebRtcMode.SENDRECV,
    video_frame_callback=video_frame_callback,
    media_stream_constraints={
        "video": True,
        "audio": True
    },
    async_processing=True
)


st.info(
    "If you can see the camera preview and the browser "
    "shows microphone activity, recording access is working."
)