import os
import sys

# Windows UTF-8 stdout/stderr stream reconfiguration
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import re
import html
import time
import json
import wave
import threading
import numpy as np
import pandas as pd
import cv2
import av
import streamlit as st
from datetime import datetime

# Streamlit WebRTC
try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

# Plotly for interactive visual analytics
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

# Local project imports
from modules.question_bank import (
    QUESTION_BANK,
    get_all_categories,
    get_5_question_interview_set
)
from modules.scoring_engine import MultimodalScoringEngine
from modules.vision_analyzer import ComprehensiveVisionAnalyzer
from modules.speech.real_speech_pipeline import RealSpeechPipeline
from modules.interview_pipeline import InterviewPipeline
from modules.database import (
    authenticate_or_register_user,
    save_interview_session,
    get_candidate_history,
    get_all_interviews
)
from modules.pdf_generator import generate_interview_pdf


# ============================================================
# PAGE CONFIGURATION & CORPORATE STYLING
# ============================================================
st.set_page_config(
    page_title="AI Interview Evaluator",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }

    /* ── Background: deep teal-to-indigo gradient ── */
    .stApp {
        background: linear-gradient(135deg, #060d1f 0%, #0a1535 30%, #0d1f3c 60%, #091428 100%) !important;
        background-attachment: fixed;
        min-height: 100vh;
    }

    /* accent glow top-left */
    .stApp::before {
        content: '';
        position: fixed;
        top: -10%;
        left: -8%;
        width: 45vw;
        height: 45vw;
        background: radial-gradient(circle, rgba(99,102,241,0.10) 0%, transparent 60%);
        pointer-events: none;
        z-index: 0;
    }
    /* accent glow bottom-right */
    .stApp::after {
        content: '';
        position: fixed;
        bottom: -10%;
        right: -8%;
        width: 40vw;
        height: 40vw;
        background: radial-gradient(circle, rgba(6,182,212,0.07) 0%, transparent 60%);
        pointer-events: none;
        z-index: 0;
    }

    /* ── All text defaults ── */
    p, span, div, label {
        color: #c8d3e8;
    }
    h1, h2, h3, h4, h5 {
        color: #eef2ff !important;
    }

    /* ── Streamlit label override ── */
    .stTextInput label,
    .stSelectbox label,
    .stTextArea label,
    .stRadio label,
    .stCheckbox label {
        color: #94a3b8 !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.03em !important;
    }

    /* ── Input fields — clearly visible white text ── */
    .stTextInput > div > div > input {
        background: rgba(15,30,60,0.85) !important;
        border: 1px solid rgba(99,102,241,0.50) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        font-size: 0.95rem !important;
        padding: 10px 14px !important;
        caret-color: #818cf8 !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: #4e5f80 !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #6366f1 !important;
        background: rgba(20,40,80,0.95) !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.20) !important;
        outline: none !important;
    }
    .stTextArea > div > textarea {
        background: rgba(15,30,60,0.85) !important;
        border: 1px solid rgba(99,102,241,0.45) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
        caret-color: #818cf8 !important;
        font-size: 0.92rem !important;
        line-height: 1.6 !important;
    }
    .stTextArea > div > textarea::placeholder {
        color: #4e5f80 !important;
    }
    .stTextArea > div > textarea:focus {
        border-color: #6366f1 !important;
        background: rgba(20,40,80,0.95) !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.18) !important;
    }
    .stSelectbox > div > div {
        background: rgba(15,30,60,0.85) !important;
        border: 1px solid rgba(99,102,241,0.45) !important;
        border-radius: 10px !important;
        color: #ffffff !important;
    }
    /* selectbox dropdown arrow and text */
    .stSelectbox svg { fill: #94a3b8 !important; }
    .stSelectbox [data-baseweb="select"] span { color: #ffffff !important; }

    /* ── Selectbox dropdown item text ── */
    [data-baseweb="popover"] li,
    [data-baseweb="menu"] li,
    [role="option"] {
        background: #0e1e3a !important;
        color: #c7d2fe !important;
        font-weight: 600 !important;
    }
    [role="option"]:hover,
    [role="option"][aria-selected="true"] {
        background: rgba(99,102,241,0.28) !important;
        color: #ffffff !important;
    }

    /* ── Expander header always readable ── */
    .streamlit-expanderHeader {
        background: rgba(99,102,241,0.10) !important;
        border: 1px solid rgba(99,102,241,0.28) !important;
        border-radius: 10px !important;
        color: #c7d2fe !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
    }
    .streamlit-expanderHeader:hover {
        background: rgba(99,102,241,0.20) !important;
        color: #ffffff !important;
    }
    .streamlit-expanderHeader p {
        color: #c7d2fe !important;
    }
    /* st.expander new DOM target */
    [data-testid="stExpander"] summary {
        background: rgba(99,102,241,0.10) !important;
        border: 1px solid rgba(99,102,241,0.28) !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary span,
    [data-testid="stExpander"] summary p {
        color: #c7d2fe !important;
        font-weight: 700 !important;
    }
    [data-testid="stExpander"] summary:hover span,
    [data-testid="stExpander"] summary:hover p {
        color: #ffffff !important;
    }

    /* ── Buttons ── */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        letter-spacing: 0.02em !important;
        transition: all 0.2s ease !important;
        border: none !important;
    }
    /* Secondary / plain buttons */
    .stButton > button:not([kind="primary"]) {
        background: rgba(255,255,255,0.10) !important;
        color: #e2e8f0 !important;
        border: 1px solid rgba(255,255,255,0.18) !important;
    }
    .stButton > button:not([kind="primary"]):hover {
        background: rgba(255,255,255,0.16) !important;
        border-color: rgba(99,102,241,0.5) !important;
        color: #f0f4ff !important;
        transform: translateY(-1px) !important;
    }
    /* Primary buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4f46e5, #4338ca) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 16px rgba(79,70,229,0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #5b52f0, #4f46e5) !important;
        box-shadow: 0 6px 22px rgba(79,70,229,0.45) !important;
        transform: translateY(-2px) !important;
    }

    /* ── Navigation stepper bar ── */
    .stepper-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 12px;
        padding: 8px 20px;
        margin-bottom: 20px;
        flex-wrap: wrap;
        gap: 6px;
    }
    .stepper-item {
        display: flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569;
        padding: 5px 14px;
        border-radius: 9999px;
    }
    .stepper-active {
        background: rgba(99,102,241,0.20);
        color: #c7d2fe;
        border: 1px solid rgba(99,102,241,0.45);
    }
    .stepper-done {
        background: rgba(16,185,129,0.12);
        color: #6ee7b7;
        border: 1px solid rgba(16,185,129,0.28);
    }

    /* ── Hero login card ── */
    .hero-card {
        background: rgba(255,255,255,0.05);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 20px;
        padding: 28px 32px;
        box-shadow: 0 16px 48px rgba(0,0,0,0.4);
    }

    /* ── Generic glass card ── */
    .portal-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 16px;
        padding: 22px;
        box-shadow: 0 8px 28px rgba(0,0,0,0.25);
    }
    .portal-card:hover {
        border-color: rgba(99,102,241,0.28);
    }

    /* ── Evaluation pillar cards ── */
    .pillar-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.09);
        border-radius: 12px;
        padding: 14px 18px;
        margin-bottom: 10px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .pillar-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99,102,241,0.38);
    }

    /* ── Stat box ── */
    .summary-stat-box {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 14px;
        padding: 18px 12px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .summary-stat-box:hover {
        transform: translateY(-2px);
        border-color: rgba(99,102,241,0.35);
    }

    /* ── Portal header ── */
    .portal-header {
        background: linear-gradient(135deg, rgba(30,27,75,0.6), rgba(15,31,56,0.8));
        border: 1px solid rgba(99,102,241,0.22);
        padding: 20px 26px;
        border-radius: 16px;
        margin-bottom: 16px;
    }

    /* ── Metric box ── */
    .metric-box {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 14px;
        padding: 20px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-box:hover {
        transform: translateY(-3px);
        border-color: rgba(99,102,241,0.45);
    }

    /* ── Question card ── */
    .question-card {
        background: linear-gradient(120deg, rgba(79,70,229,0.10), rgba(14,165,233,0.06));
        border-left: 4px solid #6366f1;
        padding: 20px 24px;
        border-radius: 0 14px 14px 0;
        margin: 14px 0;
    }

    /* ── Badge pill ── */
    .badge-pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 9999px;
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }

    /* ── Filler word ── */
    .filler-highlight {
        background: rgba(239,68,68,0.22);
        color: #fca5a5;
        padding: 1px 5px;
        border-radius: 4px;
        font-weight: 700;
        border-bottom: 2px solid rgba(239,68,68,0.65);
    }

    /* ── Keyword tags ── */
    .keyword-tag-match {
        display: inline-block;
        background: rgba(16,185,129,0.14);
        color: #6ee7b7;
        border: 1px solid rgba(16,185,129,0.28);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.82rem;
        margin: 3px 2px;
        font-weight: 600;
    }
    .keyword-tag-miss {
        display: inline-block;
        background: rgba(100,116,139,0.12);
        color: #94a3b8;
        border: 1px dashed rgba(100,116,139,0.25);
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.82rem;
        margin: 3px 2px;
    }

    /* ── Live pulse ── */
    @keyframes live-pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50%       { opacity: 0.4; transform: scale(0.9); }
    }
    .pulse-dot {
        display: inline-block;
        width: 9px; height: 9px;
        border-radius: 50%;
        background: #ef4444;
        animation: live-pulse 1.4s infinite ease-in-out;
    }

    /* ── Q-step pills ── */
    .q-step-pill {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 5px 12px; border-radius: 8px;
        font-size: 0.78rem; font-weight: 700; margin-right: 5px;
    }
    .q-step-done  { background: rgba(16,185,129,0.14); color:#6ee7b7; border:1px solid rgba(16,185,129,0.30); }
    .q-step-curr  { background: rgba(99,102,241,0.22);  color:#c7d2fe; border:1px solid rgba(99,102,241,0.6); box-shadow:0 0 12px rgba(99,102,241,0.30); }
    .q-step-next  { background: rgba(255,255,255,0.03); color:#475569;  border:1px solid rgba(255,255,255,0.07); }

    /* ── Responsive / mobile ── */
    @media (max-width: 768px) {
        .stepper-bar { padding: 8px 12px; }
        .stepper-item { font-size: 0.70rem; padding: 4px 8px; }
        .hero-card { padding: 20px 18px; }
        .portal-card { padding: 16px; }
        .pillar-card { padding: 12px 14px; }
        h1 { font-size: 1.7rem !important; }
        h2 { font-size: 1.3rem !important; }
    }

    /* ── Hide Streamlit chrome ── */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SINGLETON MODEL CACHING
# ============================================================
@st.cache_resource(show_spinner=False)
def load_cached_ai_systems():
    """Caches heavy AI pipelines (Whisper, SentenceTransformers, Emotion CNN).
    Every component is individually guarded so the app always starts even if
    a model file or package is missing.
    """
    model_path = "models/emotion_cnn_best.keras"
    if not os.path.exists(model_path):
        model_path = "models/emotion_cnn_final.keras"

    emotion_model = None
    if os.path.exists(model_path):
        try:
            import tensorflow as tf
            emotion_model = tf.keras.models.load_model(model_path)
            print("✅ Emotion CNN loaded.")
        except Exception as e:
            print(f"⚠️  Emotion model load error: {e}")

    speech_pipe = None
    try:
        speech_pipe = RealSpeechPipeline()
        print("✅ Speech pipeline loaded.")
    except Exception as e:
        print(f"⚠️  Speech pipeline load error: {e}")

    interview_pipe = None
    try:
        interview_pipe = InterviewPipeline()
        print("✅ Interview pipeline loaded.")
    except Exception as e:
        print(f"⚠️  Interview pipeline load error: {e}")

    try:
        scoring_engine = MultimodalScoringEngine()
        print("✅ Scoring engine loaded.")
    except Exception as e:
        print(f"⚠️  Scoring engine error: {e}")
        scoring_engine = MultimodalScoringEngine()  # fallback (pure Python)

    return {
        "emotion_model": emotion_model,
        "speech": speech_pipe,
        "interview": interview_pipe,
        "scoring": scoring_engine,
    }


# Lazy loader function - does not block startup
def get_ai_systems():
    return load_cached_ai_systems()


# ============================================================
# LIVE STREAM RECORDER WITH REAL-TIME COMPUTER VISION & STT
# ============================================================
WHISPER_TRANSCRIBE_LOCK = threading.Lock()
LIVE_FILLER_WORDS = {"um", "uh", "erm", "hmm", "like", "actually", "basically", "you know"}


def _audio_frame_to_mono_float32(frame: av.AudioFrame) -> np.ndarray:
    """Convert any PyAV audio frame layout (planar/interleaved, int/float) to 1D float32 mono [-1, 1]."""
    arr = frame.to_ndarray()
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float32) / (max_val if max_val > 0 else 32767.0)
    else:
        arr = arr.astype(np.float32)

    nb_channels = getattr(frame.layout, "nb_channels", 1) or 1
    is_planar = getattr(frame.format, "is_planar", False)

    if is_planar and arr.ndim == 2 and arr.shape[0] > 1:
        mono = np.mean(arr, axis=0)
    elif not is_planar and nb_channels > 1:
        mono = arr.reshape(-1, nb_channels).mean(axis=1)
    else:
        mono = arr.reshape(-1)
    return mono.astype(np.float32)


def _compute_stt_metrics(transcript: str, elapsed_sec: float) -> dict:
    text = (transcript or "").strip()
    words = text.split() if text else []
    word_count = len(words)
    mins = max(elapsed_sec / 60.0, 1.0 / 6.0)
    wpm = int(round(word_count / mins)) if word_count > 0 else 0

    lower = text.lower()
    tokens = re.findall(r"\b[\w']+\b", lower)
    found_fillers = []
    for fw in LIVE_FILLER_WORDS:
        if " " in fw:
            if fw in lower and fw not in found_fillers:
                found_fillers.append(fw)
        elif fw in tokens and fw not in found_fillers:
            found_fillers.append(fw)

    return {
        "transcript": text,
        "word_count": word_count,
        "wpm": wpm,
        "fillers": found_fillers,
    }


class LiveInterviewSessionRecorder:
    def __init__(self, candidate_id: str, q_index: int, emotion_model=None, transcriber=None):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.q_index = q_index
        self.session_id = f"{candidate_id}_Q{q_index+1}_{timestamp}"
        self.output_dir = os.path.join("data", "interviews", "recordings", self.session_id)
        os.makedirs(self.output_dir, exist_ok=True)

        self.video_path = os.path.join(self.output_dir, "interview.mp4")
        self.audio_path = os.path.join(self.output_dir, "interview.wav")

        self.video_writer = None
        self.audio_chunks = []
        self.detected_sample_rate = 48000
        self.lock = threading.Lock()
        self.active = True

        # Live background Whisper speech-to-text state
        self.transcriber = transcriber
        self._stt_lock = threading.Lock()
        self._committed_text = ""
        self._live_tail_text = ""
        self.live_transcript = ""
        self._committed_chunk_idx = 0
        self._audio_start_time = None
        self._stt_thread = None
        self._is_transcribing = False

        # Real-time computer vision engine (MediaPipe Eye Contact + Posture + Emotion)
        self.vision_analyzer = ComprehensiveVisionAnalyzer(emotion_model=emotion_model)

    def process_video_frame(self, frame: av.VideoFrame) -> av.VideoFrame:
        if not self.active:
            return frame

        image = frame.to_ndarray(format="bgr24")
        height, width = image.shape[:2]

        # Apply real-time posture, eye contact, and emotion HUD
        annotated_image = self.vision_analyzer.process_frame(image, draw_hud=True)

        with self.lock:
            if self.video_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.video_writer = cv2.VideoWriter(self.video_path, fourcc, 25, (width, height))
            self.video_writer.write(annotated_image)

        return av.VideoFrame.from_ndarray(annotated_image, format="bgr24")

    def process_audio_frame(self, frame: av.AudioFrame) -> av.AudioFrame:
        if not self.active:
            return frame
        try:
            if hasattr(frame, 'sample_rate') and frame.sample_rate:
                self.detected_sample_rate = frame.sample_rate
        except Exception:
            pass

        mono_chunk = _audio_frame_to_mono_float32(frame)
        should_start_stt = False
        with self.lock:
            self.audio_chunks.append(mono_chunk)
            if self._audio_start_time is None:
                self._audio_start_time = time.time()
            if self.transcriber is not None and self._stt_thread is None:
                should_start_stt = True

        if should_start_stt:
            with self._stt_lock:
                if self._stt_thread is None and self.active:
                    self._stt_thread = threading.Thread(target=self._live_stt_worker, daemon=True)
                    self._stt_thread.start()

        return frame

    def _live_stt_worker(self):
        from scipy.signal import resample

        while self.active:
            # Sleep in small increments so stop() exits promptly
            for _ in range(6):
                if not self.active:
                    return
                time.sleep(0.2)

            with self.lock:
                total_chunks = len(self.audio_chunks)
                if total_chunks <= self._committed_chunk_idx:
                    continue
                chunks = list(self.audio_chunks[self._committed_chunk_idx:])
                sr = self.detected_sample_rate or 48000

            tail = np.concatenate(chunks)
            duration_sec = len(tail) / float(sr)
            if duration_sec < 1.2:
                continue

            raw_rms = float(np.sqrt(np.mean(tail ** 2)))
            if raw_rms < 0.004:
                # Avoid accumulating dead silence in the tail window
                if duration_sec > 4.0:
                    with self.lock:
                        self._committed_chunk_idx = total_chunks
                    with self._stt_lock:
                        self._live_tail_text = ""
                        self.live_transcript = self._committed_text.strip()
                continue

            try:
                with self._stt_lock:
                    self._is_transcribing = True

                target_sr = 16000
                if sr != target_sr:
                    num_target = max(1, int(round(len(tail) * (target_sr / float(sr)))))
                    audio_16k = resample(tail, num_target).astype(np.float32)
                else:
                    audio_16k = tail.astype(np.float32)

                peak = float(np.max(np.abs(audio_16k)))
                if peak > 0.01:
                    audio_16k = (audio_16k / peak) * 0.90

                with WHISPER_TRANSCRIBE_LOCK:
                    result = self.transcriber.model.transcribe(
                        audio_16k,
                        language="en",
                        fp16=False,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        no_speech_threshold=0.6,
                    )

                segments = result.get("segments", [])
                kept_parts = []
                for seg in segments:
                    if seg.get("no_speech_prob", 0.0) < 0.65 and seg.get("avg_logprob", 0.0) > -1.2:
                        txt = (seg.get("text") or "").strip()
                        if txt:
                            kept_parts.append(txt)
                segment_text = " ".join(kept_parts).strip()

                # Commit tail on natural trailing pause (>= 3s spoken) or max 10s rolling window
                trailing_samples = min(len(tail), int(0.6 * sr))
                trailing_rms = float(np.sqrt(np.mean(tail[-trailing_samples:] ** 2))) if trailing_samples > 0 else 0.0
                should_commit = (duration_sec >= 3.0 and trailing_rms < 0.004) or (duration_sec >= 10.0)

                if should_commit and segment_text:
                    with self.lock:
                        self._committed_chunk_idx = total_chunks
                    with self._stt_lock:
                        self._committed_text = (self._committed_text + " " + segment_text).strip()
                        self._live_tail_text = ""
                        self.live_transcript = self._committed_text
                else:
                    with self._stt_lock:
                        self._live_tail_text = segment_text
                        self.live_transcript = (self._committed_text + " " + self._live_tail_text).strip()
            except Exception as stt_err:
                print(f"Live STT worker note: {stt_err}")
            finally:
                with self._stt_lock:
                    self._is_transcribing = False

    def has_audio(self) -> bool:
        with self.lock:
            return len(self.audio_chunks) > 0

    def get_live_stt_state(self) -> dict:
        with self.lock:
            has_audio = len(self.audio_chunks) > 0
            start_t = self._audio_start_time
        with self._stt_lock:
            transcript = self.live_transcript
            is_transcribing = self._is_transcribing

        elapsed_sec = (time.time() - start_t) if start_t else 0.0
        metrics = _compute_stt_metrics(transcript, elapsed_sec)
        metrics["has_audio"] = has_audio
        metrics["is_transcribing"] = is_transcribing
        metrics["elapsed_sec"] = elapsed_sec
        return metrics

    def stop(self):
        self.active = False
        stt_thread = None
        with self._stt_lock:
            stt_thread = self._stt_thread
        if stt_thread is not None and stt_thread.is_alive():
            stt_thread.join(timeout=1.5)

        with self.lock:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None

            elapsed_sec = (time.time() - self._audio_start_time) if self._audio_start_time else 0.0

            if self.audio_chunks:
                try:
                    mono = np.concatenate(self.audio_chunks).astype(np.float32)

                    # Resample to 16,000 Hz if needed for Whisper clarity
                    native_sr = self.detected_sample_rate or 48000
                    target_sr = 16000
                    if native_sr != target_sr and len(mono) > 0:
                        try:
                            from scipy.signal import resample
                            num_target_samples = int(len(mono) * (target_sr / native_sr))
                            mono = resample(mono, num_target_samples).astype(np.float32)
                        except Exception:
                            target_sr = native_sr

                    # Peak audio normalization (clear sound)
                    max_amp = np.max(np.abs(mono))
                    if max_amp > 1e-4:
                        mono = (mono / max_amp) * 0.95

                    # Convert back to 16-bit PCM
                    pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)

                    with wave.open(self.audio_path, "wb") as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(target_sr)
                        wav_file.writeframes(pcm16.tobytes())
                except Exception as audio_err:
                    print(f"Audio save error: {audio_err}")
                    sample_rate = 16000
                    silence = np.zeros(sample_rate, dtype=np.int16)
                    with wave.open(self.audio_path, "wb") as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(sample_rate)
                        wav_file.writeframes(silence.tobytes())
            else:
                sample_rate = 16000
                silence = np.zeros(sample_rate, dtype=np.int16)
                with wave.open(self.audio_path, "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(sample_rate)
                    wav_file.writeframes(silence.tobytes())
                print("Warning: No audio captured — wrote silent placeholder WAV.")

        with self._stt_lock:
            final_live_transcript = self.live_transcript

        vision_metrics = self.vision_analyzer.get_session_summary()
        return {
            "session_id": self.session_id,
            "video_path": self.video_path,
            "audio_path": self.audio_path,
            "vision_metrics": vision_metrics,
            "live_transcript": final_live_transcript,
            "elapsed_sec": elapsed_sec,
        }

# ============================================================
# STATE MACHINE MANAGEMENT
# ============================================================
if "app_state" not in st.session_state:
    st.session_state.app_state = "LOGIN"  # Options: LOGIN, LOBBY, INTERVIEW, FINAL_REPORT

if "candidate_id" not in st.session_state:
    st.session_state.candidate_id = "CAND-2026-001"

if "username" not in st.session_state:
    st.session_state.username = "Alex Rivera"

if "target_role" not in st.session_state:
    st.session_state.target_role = "Software Engineer"

if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = []

if "current_q_index" not in st.session_state:
    st.session_state.current_q_index = 0

if "recorded_answers" not in st.session_state:
    st.session_state.recorded_answers = []

if "final_evaluation" not in st.session_state:
    st.session_state.final_evaluation = None

if "recorder_instance" not in st.session_state:
    st.session_state.recorder_instance = None

if "recording_active" not in st.session_state:
    st.session_state.recording_active = False

if "last_recorded_file" not in st.session_state:
    st.session_state.last_recorded_file = None

if "interview_mode" not in st.session_state:
    st.session_state.interview_mode = "webrtc"


# ============================================================
# TOP INTERACTIVE NAVIGATION STEPPER
# ============================================================
def render_stepper():
    current_state = st.session_state.app_state
    steps = [
        ("LOGIN", "1. Candidate Sign-In"),
        ("LOBBY", "2. Briefing & Setup"),
        ("INTERVIEW", "3. Interview Studio"),
        ("FINAL_REPORT", "4. Report & PDF Dossier")
    ]
    
    state_order = ["LOGIN", "LOBBY", "INTERVIEW", "FINAL_REPORT"]
    curr_idx = state_order.index(current_state) if current_state in state_order else 0

    items_html = []
    for idx, (code, label) in enumerate(steps):
        if idx < curr_idx:
            items_html.append(f'<div class="stepper-item stepper-done">✓ {label}</div>')
        elif idx == curr_idx:
            items_html.append(f'<div class="stepper-item stepper-active">● {label}</div>')
        else:
            items_html.append(f'<div class="stepper-item">○ {label}</div>')

    st.markdown(f"""
    <div class="stepper-bar">
        {''.join(items_html)}
    </div>
    """, unsafe_allow_html=True)


render_stepper()


# ============================================================
# STAGE 1: CANDIDATE AUTHENTICATION & ROLE EXPLORER
# ============================================================
if st.session_state.app_state == "LOGIN":
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

    # ── Hero Banner ──────────────────────────────────────────
    st.markdown("""
    <div style="text-align: center; margin-bottom: 32px;">
        <div style="
            display: inline-flex; align-items: center; gap: 8px;
            background: rgba(99, 102, 241, 0.12);
            border: 1px solid rgba(99, 102, 241, 0.30);
            border-radius: 9999px; padding: 6px 18px;
            font-size: 0.78rem; font-weight: 700; letter-spacing: 0.06em;
            color: #a5b4fc; text-transform: uppercase; margin-bottom: 16px;
            box-shadow: 0 0 18px rgba(99,102,241,0.18);
        ">✦ AI-Powered Interview Platform</div>
        <h1 style="
            color: #f1f5f9; font-size: 2.6rem; font-weight: 800;
            margin: 0 0 10px 0; letter-spacing: -0.03em;
            line-height: 1.15;
        ">
            Virtual Interview
            <span style="background: linear-gradient(90deg, #818cf8, #38bdf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">Evaluation Portal</span>
        </h1>
        <p style="color: #94a3b8; font-size: 0.98rem; max-width: 420px; margin: 0 auto; line-height: 1.6;">
            Real-time multimodal AI assessment — vision, speech fluency &amp; domain knowledge.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_center, col_box, col_right = st.columns([1, 1.7, 1])

    with col_box:
        st.markdown('<div class="hero-card">', unsafe_allow_html=True)

        # Logo / title inside card
        st.markdown("""
        <div style="text-align:center;margin-bottom:22px;">
            <div style="font-size:2rem;margin-bottom:6px;">🎙️</div>
            <h2 style="color:#eef2ff;font-size:1.3rem;font-weight:800;margin:0;">Real-Time Interview Evaluator</h2>
            <p style="color:#64748b;font-size:0.78rem;margin:4px 0 0 0;">Sign in to start your AI-powered interview</p>
        </div>
        """, unsafe_allow_html=True)

        input_cand_id  = st.text_input("Candidate ID",  value="", placeholder="e.g. CAND-2026-001", key="login_cid")
        input_username = st.text_input("Full Name",      value="", placeholder="Your full name",      key="login_name")
        input_password = st.text_input("Password",       value="", placeholder="Enter password",      key="login_pwd", type="password")

        selected_role = st.selectbox(
            "Select Your Role",
            [
                "Software Engineer",
                "Data Scientist / ML Engineer",
                "Backend Developer",
                "Frontend Developer",
                "Product Manager",
                "UI/UX Designer",
                "General / Other",
            ],
            index=0,
            key="login_role"
        )

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        btn_login = st.button("🚀  Sign In & Start Interview", type="primary", use_container_width=True)

        if btn_login:
            if not input_cand_id or not input_username or not input_password:
                st.error("⚠️ Please fill in all fields.")
            else:
                success, message = authenticate_or_register_user(
                    candidate_id=input_cand_id,
                    username=input_username,
                    password=input_password,
                    target_role=selected_role
                )
                if not success:
                    st.error(f"❌ {message}")
                else:
                    st.session_state.candidate_id = input_cand_id
                    st.session_state.username     = input_username
                    st.session_state.target_role  = selected_role
                    st.session_state.interview_questions = get_5_question_interview_set(selected_role)
                    st.session_state.current_q_index  = 0
                    st.session_state.recorded_answers = []
                    st.session_state.app_state = "LOBBY"
                    st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# STAGE 2: INTERVIEW LOBBY & PRE-FLIGHT BRIEFING
# ============================================================
elif st.session_state.app_state == "LOBBY":
    # Warm up AI systems in background while candidate reviews briefing
    ai_systems = get_ai_systems()
    # ── Slim one-row candidate banner ──
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(79,70,229,0.15),rgba(6,182,212,0.10));
                border:1px solid rgba(99,102,241,0.28);border-radius:14px;
                padding:14px 22px;margin-bottom:18px;
                display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;">
        <div style="display:flex;align-items:center;gap:12px;">
            <div style="width:40px;height:40px;border-radius:50%;background:linear-gradient(135deg,#4f46e5,#06b6d4);
                        display:flex;align-items:center;justify-content:center;font-size:1.15rem;font-weight:800;color:#fff;">
                {st.session_state.username[:1].upper()}
            </div>
            <div>
                <div style="color:#eef2ff;font-size:1rem;font-weight:700;">Welcome, {st.session_state.username}</div>
                <div style="color:#64748b;font-size:0.78rem;">
                    Role: <span style="color:#38bdf8;font-weight:600;">{st.session_state.target_role}</span>
                    &nbsp;·&nbsp; ID: <span style="color:#94a3b8;">{st.session_state.candidate_id}</span>
                </div>
            </div>
        </div>
        <div style="color:#6366f1;font-size:0.82rem;font-weight:600;">📝 5 Questions &nbsp;·&nbsp; ~8 min</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("↩ Back to Sign In", key="lobby_back"):
        st.session_state.app_state = "LOGIN"
        st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    col_pillars, col_setup = st.columns([1.1, 1], gap="large")

    with col_pillars:
        st.markdown("<h3 style='color:#eef2ff;font-size:1.0rem;font-weight:700;margin:0 0 10px 0;'>🎯 What the AI Evaluates</h3>", unsafe_allow_html=True)
        for icon, title, tip in [
            ("👁️", "Eye Contact & Composure",  "Look into the camera lens, sit upright."),
            ("🗣️", "Vocal Fluency & Pace",      "Speak clearly; avoid filler words like 'um'."),
            ("💡", "Answer Clarity",           "Be specific, give real examples from your life."),
        ]:
            st.markdown(f"""
            <div class="pillar-card">
                <div style="display:flex;gap:10px;align-items:center;">
                    <span style="font-size:1.1rem;">{icon}</span>
                    <div>
                        <b style="color:#eef2ff;font-size:0.86rem;">{title}</b>
                        <div style="color:#94a3b8;font-size:0.78rem;margin-top:1px;">{tip}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_setup:
        st.markdown("<h3 style='color:#eef2ff;font-size:1.0rem;font-weight:700;margin:0 0 10px 0;'>🎥 Interview Setup</h3>", unsafe_allow_html=True)
        st.markdown('<div class="portal-card">', unsafe_allow_html=True)

        # Webcam-only mode
        st.session_state.interview_mode = "webrtc"
        st.markdown("""
        <div style="background:rgba(99,102,241,0.10);border:1px solid rgba(99,102,241,0.28);
                    border-radius:10px;padding:14px 18px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
                <span style="font-size:1.3rem;">🎥</span>
                <span style="color:#a5b4fc;font-size:0.88rem;font-weight:700;">Live Webcam + Microphone</span>
            </div>
            <div style="color:#64748b;font-size:0.78rem;line-height:1.6;">
                Your camera and mic will be active during the interview.<br>
                Real-time AI tracks <b style="color:#94a3b8;">eye contact</b>, <b style="color:#94a3b8;">posture</b> &amp; <b style="color:#94a3b8;">emotion</b> on every frame.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        btn_start_interview = st.button("🚀 Begin Interview — Question 1 of 5", type="primary", use_container_width=True)
        if btn_start_interview:
            st.session_state.app_state = "INTERVIEW"
            st.session_state.current_q_index = 0
            st.session_state.recorded_answers = []
            st.rerun()

        st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# STAGE 3: 5-QUESTION SEQUENTIAL INTERVIEW STUDIO
# ============================================================
elif st.session_state.app_state == "INTERVIEW":
    ai_systems = get_ai_systems()
    q_idx = st.session_state.current_q_index
    questions = st.session_state.interview_questions
    current_q = questions[q_idx]

    # Top Header & Interactive Question Tracker
    progress_val = float((q_idx) / 5.0)
    st.progress(progress_val)
    
    # 5-Question Step Pills
    q_pills_html = []
    for i in range(5):
        if i < q_idx:
            q_pills_html.append(f'<span class="q-step-pill q-step-done">✓ Q{i+1}</span>')
        elif i == q_idx:
            q_pills_html.append(f'<span class="q-step-pill q-step-curr">● Q{i+1} Active</span>')
        else:
            q_pills_html.append(f'<span class="q-step-pill q-step-next">Q{i+1}</span>')

    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin: 12px 0 18px 0; flex-wrap: wrap; gap: 8px;">
        <div style="display: flex; align-items: center; gap: 6px;">
            {''.join(q_pills_html)}
        </div>
        <div style="color: #94a3b8; font-size: 0.9rem;">
            Candidate: <b style="color: #f8fafc;">{st.session_state.username}</b> ({st.session_state.target_role})
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Ensure recorder instance is initialized before rendering both columns
    if st.session_state.interview_mode == "webrtc" and WEBRTC_AVAILABLE:
        speech_pipe = ai_systems.get("speech")
        whisper_transcriber = speech_pipe.transcriber if speech_pipe is not None else None
        existing_rec = st.session_state.recorder_instance
        if existing_rec is None or getattr(existing_rec, "q_index", None) != q_idx:
            st.session_state.recorder_instance = LiveInterviewSessionRecorder(
                candidate_id=st.session_state.candidate_id,
                q_index=q_idx,
                emotion_model=ai_systems["emotion_model"],
                transcriber=whisper_transcriber,
            )

    @st.fragment(run_every=1.5)
    def render_live_stt_teleprompter():
        if st.session_state.get("app_state") != "INTERVIEW":
            return

        rec = st.session_state.get("recorder_instance")
        last_rec = st.session_state.get("last_recorded_file")
        is_rec_active = st.session_state.get("recording_active", False)

        if rec is not None and (is_rec_active or rec.has_audio()):
            stt_state = rec.get_live_stt_state()
            transcript_text = stt_state["transcript"]
            word_count = stt_state["word_count"]
            wpm = stt_state["wpm"]
            fillers = stt_state["fillers"]
            if stt_state["is_transcribing"]:
                status_text = "● Transcribing speech in real-time..."
                status_color = "#34d399"
            elif stt_state["has_audio"]:
                status_text = "● Listening & transcribing via Whisper..."
                status_color = "#34d399"
            else:
                status_text = "● Active Microphone Listener"
                status_color = "#6ee7b7"
        elif last_rec is not None:
            saved_text = last_rec.get("live_transcript", "")
            saved_elapsed = last_rec.get("elapsed_sec", 0.0)
            stt_state = _compute_stt_metrics(saved_text, saved_elapsed)
            transcript_text = stt_state["transcript"]
            word_count = stt_state["word_count"]
            wpm = stt_state["wpm"]
            fillers = stt_state["fillers"]
            status_text = "✅ Live transcript captured — click Submit below"
            status_color = "#38bdf8"
        else:
            transcript_text = ""
            word_count = 0
            wpm = 0
            fillers = []
            status_text = "● Click START on camera to begin live transcription"
            status_color = "#6ee7b7"

        if transcript_text:
            body_html = f'<span style="color:#ffffff;">{html.escape(transcript_text)}</span>'
        else:
            body_html = '<span style="color: #64748b; font-style: italic;">Listening for spoken answer... Transcribing in real time.</span>'

        filler_html = f"⚠️ Fillers: {html.escape(', '.join(fillers[-2:]))}" if fillers else ""

        st.markdown(f"""
        <div style="background: rgba(15, 23, 42, 0.75); border: 1px solid rgba(99, 102, 241, 0.35); border-radius: 14px; padding: 14px; color: #e2e8f0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #10b981; box-shadow: 0 0 8px #10b981;"></span>
                    <b style="font-size: 0.82rem; color: #a5b4fc; text-transform: uppercase; letter-spacing: 0.05em;">Live Speech-to-Text Teleprompter</b>
                </div>
                <div style="display: flex; gap: 10px; font-size: 0.76rem; color: #94a3b8;">
                    <span>Words: <b style="color: #38bdf8;">{word_count}</b></span>
                    <span>Pace: <b style="color: #34d399;">{wpm} WPM</b></span>
                </div>
            </div>
            <div style="min-height: 95px; max-height: 140px; overflow-y: auto; display: flex; flex-direction: column-reverse; background: rgba(0,0,0,0.35); border-radius: 8px; padding: 10px; font-size: 0.86rem; line-height: 1.5; color: #f1f5f9; border: 1px dashed rgba(255,255,255,0.12);">
                <div>{body_html}</div>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 8px; font-size: 0.74rem;">
                <span style="color: {status_color};">{status_text}</span>
                <span style="color: #fca5a5; font-weight: 600;">{filler_html}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    col_q, col_stream = st.columns([1, 1.25], gap="large")

    with col_q:
        # Question Presentation Card
        st.markdown(f"""
        <div class="question-card">
            <div style="display: flex; gap: 8px; margin-bottom: 8px;">
                <span class="badge-pill" style="background: rgba(99, 102, 241, 0.25); color: #c7d2fe;">{current_q['category']}</span>
                <span class="badge-pill" style="background: rgba(16, 185, 129, 0.2); color: #6ee7b7;">{current_q['difficulty']}</span>
            </div>
            <h3 style="color: #f8fafc; font-size: 1.35rem; font-weight: 700; line-height: 1.4; margin: 10px 0;">
                "{current_q['question']}"
            </h3>
            <div style="margin-top: 14px; font-size: 0.88rem; color: #94a3b8;">
                💡 <i>Suggested answer duration: 45 – 90 seconds. Structure your thoughts clearly, maintain eye contact, and avoid filler words.</i>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Real-time Speech-to-Text teleprompter powered by live Whisper background pipeline
        render_live_stt_teleprompter()

    with col_stream:
        # ── WebRTC Webcam Mode with SENDRECV so Candidate Picture is clearly shown ──
        if st.session_state.interview_mode == "webrtc" and WEBRTC_AVAILABLE:
            st.markdown("<h3 style='color:#eef2ff;font-size:1.0rem;font-weight:700;margin:0 0 8px 0;'>🎥 Live Interview Camera & AI Vision HUD</h3>", unsafe_allow_html=True)

            recorder = st.session_state.recorder_instance

            def v_cb(frame):
                return recorder.process_video_frame(frame)

            def a_cb(frame):
                return recorder.process_audio_frame(frame)

            ctx = webrtc_streamer(
                key=f"interview_stream_q{q_idx}",
                mode=WebRtcMode.SENDRECV,
                video_frame_callback=v_cb,
                audio_frame_callback=a_cb,
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                    "audio": {
                        "echoCancellation": True,
                        "noiseSuppression": True,
                        "autoGainControl": True
                    }
                },
                async_processing=True
            )

            if ctx.state.playing:
                st.session_state.recording_active = True
                st.markdown("""
                <div style="background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; border-radius: 8px; padding: 12px; margin-top: 10px; display: flex; align-items: center; gap: 10px;">
                    <span class="pulse-dot"></span>
                    <span style="color: #fca5a5; font-weight: 700;">ANSWER RECORDING IN PROGRESS... Speak your answer clearly into the camera.</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                if st.session_state.recording_active:
                    st.session_state.recording_active = False
                    saved_data = recorder.stop()
                    st.session_state.last_recorded_file = saved_data
                    st.session_state.recorder_instance = None
                    st.success("✅ Answer recorded! Click Submit below to analyze and continue.")

            # Submit / Next Question Button
            if st.session_state.last_recorded_file is not None:
                st.markdown("---")
                next_label = "⚡ Submit Answer & Proceed to Next Question" if q_idx < 4 else "🏁 Submit Final Answer & Generate Corporate Report"
                btn_submit = st.button(next_label, type="primary", use_container_width=True)

                if btn_submit:
                    with st.status("Analyzing Video, Posture, Eye Contact & Speech...", expanded=True) as status:
                        v_file = st.session_state.last_recorded_file["video_path"]
                        a_file = st.session_state.last_recorded_file["audio_path"]
                        vision_metrics = st.session_state.last_recorded_file["vision_metrics"]

                        # Speech ASR & Metrics
                        st.write("🔊 Transcribing audio with OpenAI Whisper...")
                        if not os.path.exists(a_file):
                            st.warning("⚠️ Audio file not found — microphone may not have been captured. Scoring speech as silent.")
                            transcript = ""
                            speech_features = {}
                        else:
                            try:
                                live_text = st.session_state.last_recorded_file.get("live_transcript", "")
                                speech_res = ai_systems["speech"].process(a_file, live_transcript=live_text)
                                transcript = speech_res["transcript"]
                                speech_features = speech_res["speech_features"]
                            except Exception as speech_err:
                                st.warning(f"⚠️ Audio processing failed ({speech_err}). Continuing without speech score.")
                                transcript = ""
                                speech_features = {}

                        # Facial Emotions (from vision metrics or fallback)
                        facial_features = vision_metrics.get("emotion_distribution", {
                            "happy": 0.2, "neutral": 0.6, "surprise": 0.1, "fear": 0.05, "sad": 0.03, "angry": 0.01, "disgust": 0.01
                        })

                        # Content Relevance
                        st.write("🧠 Scoring answer depth, keywords, and semantic alignment...")
                        content_features = ai_systems["interview"].analyze_content(
                            question=current_q["question"],
                            transcript=transcript,
                            reference_answer=current_q.get("ideal_summary"),
                            expected_keywords=current_q.get("expected_keywords")
                        )

                        # Individual Question Evaluation
                        eval_res = ai_systems["scoring"].evaluate(
                            facial_features=facial_features,
                            speech_features=speech_features,
                            content_features=content_features,
                            transcript=transcript,
                            vision_metrics=vision_metrics
                        )

                        # Save to recorded answers list
                        st.session_state.recorded_answers.append({
                            "question_data": current_q,
                            "transcript": transcript,
                            "speech_features": speech_features,
                            "facial_features": facial_features,
                            "content_features": content_features,
                            "vision_metrics": vision_metrics,
                            "evaluation": eval_res
                        })

                        status.update(label="Answer Analyzed!", state="complete")

                    st.session_state.last_recorded_file = None

                    # Advance or complete
                    if q_idx < 4:
                        st.session_state.current_q_index += 1
                        st.rerun()
                    else:
                        st.session_state.final_evaluation = ai_systems["scoring"].evaluate_full_interview(st.session_state.recorded_answers)
                        session_id = f"{st.session_state.candidate_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        save_interview_session(
                            session_id=session_id,
                            candidate_id=st.session_state.candidate_id,
                            evaluation=st.session_state.final_evaluation,
                            questions_results=st.session_state.recorded_answers
                        )
                        st.session_state.app_state = "FINAL_REPORT"
                        st.rerun()

        else:
            st.error("⚠️ Webcam stream is not active. Click **START** above to enable your camera and microphone.")
            st.info("💡 Make sure you allow camera & microphone access in your browser when prompted.")


# ============================================================
# STAGE 4: COMPREHENSIVE FINAL EVALUATION REPORT & PDF DOSSIER
# ============================================================
elif st.session_state.app_state == "FINAL_REPORT":
    ai_systems = get_ai_systems()
    final_eval = st.session_state.final_evaluation

    if final_eval is None:
        st.error("No evaluation data found. Please start an interview from the lobby.")
        if st.button("Return to Lobby"):
            st.session_state.app_state = "LOBBY"
            st.rerun()
    else:
        tier_color = final_eval["tier_color"]
        total_score = final_eval["total_score"]
        total_rating = final_eval["total_rating"]

        # Celebratory animation for strong performers
        if total_score >= 75:
            st.balloons()

        # Top Executive Score Banner
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #0d1a35 0%, #1a1650 50%, #0a1525 100%); border: 1px solid rgba(99,102,241,0.25); border-radius: 20px; padding: 26px 32px; margin-bottom: 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px;">
            <div>
                <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                    <span class="badge-pill" style="background: {tier_color}22; color: {tier_color}; border: 1px solid {tier_color}55;">
                        ✅ Assessment Complete
                    </span>
                </div>
                <h1 style="margin: 8px 0 0 0; color: #f8fafc; font-size: 2rem; font-weight: 800;">
                    Candidate Evaluation Report: {st.session_state.username}
                </h1>
                <div style="color: #94a3b8; font-size: 0.95rem; margin-top: 6px;">
                    Candidate ID: <b>{st.session_state.candidate_id}</b> | Target Role: <b>{st.session_state.target_role}</b> | Completed: <b>5 / 5 Questions</b>
                </div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 3.2rem; font-weight: 900; color: {tier_color}; line-height: 1;">
                    {total_score}<span style="font-size: 1.4rem; color: #64748b;">/100</span>
                </div>
                <div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc; margin-top: 4px;">
                    {final_eval['tier']} ({total_rating} / 5.0 ⭐)
                </div>
                <div style="color: {tier_color}; font-size: 0.88rem; font-weight: 600; margin-top: 2px;">
                    {final_eval['hiring_recommendation']}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 4 Interactive Report Tabs
        tab_overview, tab_questions, tab_coaching, tab_pdf = st.tabs([
            "📊 Executive Scorecard & Analytics",
            "📝 Question Deep Dive (All 5)",
            "🎯 Coaching & Score Simulator",
            "📥 Official PDF Report Center"
        ])

        # ====================================================
        # TAB 1: EXECUTIVE SCORECARD & VISUAL ANALYTICS
        # ====================================================
        with tab_overview:
            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700; text-transform: uppercase;">1. Technical Content</div>
                    <div style="font-size: 2.1rem; font-weight: 800; color: #60a5fa; margin: 6px 0;">
                        {final_eval['avg_content']}<span style="font-size: 1rem; color: #64748b;">/100</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1;">
                        • Accuracy & Depth<br>
                        • Domain Terminology<br>
                        • 5 Questions Assessed
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700; text-transform: uppercase;">2. Speech & Delivery</div>
                    <div style="font-size: 2.1rem; font-weight: 800; color: #34d399; margin: 6px 0;">
                        {final_eval['avg_communication']}<span style="font-size: 1rem; color: #64748b;">/100</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1;">
                        • Pace: <b>{final_eval['avg_wpm']:.0f} WPM</b><br>
                        • Fillers: <b>{final_eval['total_filler_words']} words</b><br>
                        • Natural Pausing
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with c3:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700; text-transform: uppercase;">3. Eye Contact & Gaze</div>
                    <div style="font-size: 2.1rem; font-weight: 800; color: #f59e0b; margin: 6px 0;">
                        {final_eval['avg_eye_contact']}<span style="font-size: 1rem; color: #64748b;">/100</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1;">
                        • Camera Gaze Index<br>
                        • Focus Stability<br>
                        • Minimal Distraction
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with c4:
                st.markdown(f"""
                <div class="metric-box">
                    <div style="color: #94a3b8; font-size: 0.8rem; font-weight: 700; text-transform: uppercase;">4. Posture & Composure</div>
                    <div style="font-size: 2.1rem; font-weight: 800; color: #a78bfa; margin: 6px 0;">
                        {final_eval['avg_posture']}<span style="font-size: 1rem; color: #64748b;">/100</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1;">
                        • Upright Alignment<br>
                        • Head Tilt Control<br>
                        • Emotional Calmness
                    </div>
                </div>
                """, unsafe_allow_html=True)



        # ====================================================
        # TAB 2: QUESTION DEEP DIVE
        # ====================================================
        with tab_questions:
            st.subheader("📝 Question-by-Question Review")

            for idx, item in enumerate(final_eval["questions_results"]):
                q_info = item["question_data"]
                ev = item["evaluation"]
                pres = ev["presence"]
                comm = ev.get("communication", {})
                content = ev.get("content", {})
                score_val = ev['overall_score']
                score_color = "#34d399" if score_val >= 75 else ("#f59e0b" if score_val >= 50 else "#f87171")

                with st.expander(
                    f"Q{idx+1}: {q_info['question'][:80]}{'...' if len(q_info['question'])>80 else ''}",
                    expanded=(idx == 0)
                ):
                    st.markdown(f"""
                    <div style="background:rgba(99,102,241,0.08);border-left:3px solid {score_color};
                                border-radius:0 10px 10px 0;padding:10px 16px;margin-bottom:14px;">
                        <span style="color:{score_color};font-size:1.3rem;font-weight:800;">{score_val:.1f}</span>
                        <span style="color:#64748b;font-size:0.9rem;">/100 &nbsp;·&nbsp;</span>
                        <span style="color:#c7d2fe;font-size:0.88rem;font-weight:600;">{ev['overall_rating']} ⭐</span>
                    </div>
                    """, unsafe_allow_html=True)

                    col_sub1, col_sub2 = st.columns([1.5, 1])

                    with col_sub1:
                        st.markdown("<b style='color:#c8d3e8;'>Your Answer:</b>", unsafe_allow_html=True)
                        transcript_text = item['transcript'] if item['transcript'] else '[No answer recorded]'
                        st.markdown(f"""
                        <div style="background:rgba(255,255,255,0.04);border:1px solid rgba(99,102,241,0.25);
                                    border-radius:10px;padding:14px;line-height:1.7;color:#d1d9e6;font-size:0.91rem;">
                            {transcript_text}
                        </div>
                        """, unsafe_allow_html=True)

                        matched_kw = content.get("matched_keywords", [])
                        missed_kw  = content.get("missing_keywords", [])
                        if matched_kw or missed_kw:
                            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                            st.markdown("<b style='color:#c8d3e8;'>Keywords:</b>", unsafe_allow_html=True)
                            match_html = "".join([f"<span class='keyword-tag-match'>✓ {kw}</span>" for kw in matched_kw])
                            miss_html  = "".join([f"<span class='keyword-tag-miss'>○ {kw}</span>"  for kw in missed_kw[:6]])
                            st.markdown(f"<div style='margin-top:6px;'>{match_html}{miss_html}</div>", unsafe_allow_html=True)

                    with col_sub2:
                        st.markdown("<b style='color:#c8d3e8;'>Metrics:</b>", unsafe_allow_html=True)
                        for label, val in [
                            ("Content",     f"{content.get('score',0):.0f}/100"),
                            ("Pace",         f"{comm.get('wpm',0):.0f} WPM"),
                            ("Fillers",      f"{comm.get('filler_count',0)}"),
                            ("Eye Contact",  f"{pres.get('eye_contact_score',0):.0f}/100"),
                            ("Posture",      f"{pres.get('posture_score',0):.0f}/100"),
                        ]:
                            st.markdown(f"""
                            <div style="display:flex;justify-content:space-between;
                                        padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.06);">
                                <span style="color:#94a3b8;font-size:0.84rem;">{label}</span>
                                <span style="color:#e2e8f0;font-size:0.84rem;font-weight:700;">{val}</span>
                            </div>
                            """, unsafe_allow_html=True)

        # ====================================================
        # TAB 3: COACHING & SCORE SIMULATOR
        # ====================================================
        with tab_coaching:
            st.markdown("<h3 style='color:#eef2ff;font-size:1.2rem;font-weight:700;margin:0 0 18px 0;'>🎯 Coaching & Improvement Plan</h3>", unsafe_allow_html=True)

            fb_col1, fb_col2 = st.columns(2, gap="large")

            with fb_col1:
                st.markdown("""
                <div style="background:rgba(16,185,129,0.07);border:1px solid rgba(16,185,129,0.22);
                            border-radius:14px;padding:18px;">
                    <div style="color:#34d399;font-size:0.82rem;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.05em;margin-bottom:12px;">🌟 Strengths</div>
                """, unsafe_allow_html=True)
                for s in final_eval["strengths"]:
                    st.markdown(f"<div style='color:#d1d9e6;padding:5px 0;font-size:0.88rem;'>✅ {s}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with fb_col2:
                st.markdown("""
                <div style="background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.20);
                            border-radius:14px;padding:18px;">
                    <div style="color:#f87171;font-size:0.82rem;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.05em;margin-bottom:12px;">💡 Growth Areas</div>
                """, unsafe_allow_html=True)
                for imp in final_eval["improvements"]:
                    st.markdown(f"<div style='color:#d1d9e6;padding:5px 0;font-size:0.88rem;'>⚠️ {imp}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

        # ====================================================
        # TAB 4: OFFICIAL PDF REPORT CENTER
        # ====================================================
        with tab_pdf:
            st.markdown("<h3 style='color:#eef2ff;font-size:1.2rem;font-weight:700;margin:0 0 12px 0;'>📥 Download Evaluation Report</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color:#94a3b8;font-size:0.88rem;margin-bottom:18px;'>Your full interview report including scores, transcript, keywords and coaching feedback.</p>", unsafe_allow_html=True)

            evaluator_remarks = st.text_area(
                "Evaluator Remarks (optional, included in PDF):",
                placeholder="Any additional observations...",
                height=80
            )

            pdf_bytes = generate_interview_pdf(
                candidate_id=st.session_state.candidate_id,
                candidate_name=st.session_state.username,
                target_role=st.session_state.target_role,
                final_eval=final_eval,
                evaluator_notes=evaluator_remarks
            )

            pdf_filename = f"Interview_Report_{st.session_state.candidate_id}.pdf"

            col_pdf_dl, col_reset = st.columns([1.5, 1], gap="medium")

            with col_pdf_dl:
                st.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_bytes,
                    file_name=pdf_filename,
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True
                )

            with col_reset:
                if st.button("🔄 New Interview", use_container_width=True):
                    st.session_state.app_state = "LOGIN"
                    st.session_state.current_q_index = 0
                    st.session_state.recorded_answers = []
                    st.session_state.final_evaluation = None
                    st.rerun()

            st.markdown(f"""
            <div style="background:rgba(99,102,241,0.06);border:1px solid rgba(99,102,241,0.20);
                        border-radius:12px;padding:16px;margin-top:16px;">
                <div style="color:#a5b4fc;font-size:0.82rem;font-weight:700;margin-bottom:6px;">📑 File Details</div>
                <div style="font-size:0.84rem;color:#94a3b8;line-height:1.7;">
                    <span style='color:#c8d3e8;font-weight:600;'>{pdf_filename}</span> &nbsp;·&nbsp; {len(pdf_bytes)/1024:.1f} KB &nbsp;·&nbsp; PDF
                </div>
            </div>
            """, unsafe_allow_html=True)

