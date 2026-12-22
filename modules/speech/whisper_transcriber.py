import os
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as signal
import whisper


def safe_load_audio(audio_source, target_sr=16000):
    """
    Safely loads and resamples audio to 16kHz mono float32 NumPy array
    WITHOUT depending on ffmpeg binary being in Windows PATH.
    """
    if isinstance(audio_source, np.ndarray):
        data = audio_source.astype(np.float32)
        if len(data.shape) > 1:
            data = data.mean(axis=1)
        # Normalize if int16 scale
        max_val = np.max(np.abs(data))
        if max_val > 1.0:
            data = data / max(max_val, 32768.0)
        return data

    if not isinstance(audio_source, str) or not os.path.exists(audio_source):
        raise FileNotFoundError(f"Audio file not found: {audio_source}")

    try:
        sr, data = wavfile.read(audio_source)
    except Exception as e:
        # Fallback to wave module
        import wave
        with wave.open(audio_source, "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
            if sw == 2:
                data = np.frombuffer(frames, dtype=np.int16)
            elif sw == 4:
                data = np.frombuffer(frames, dtype=np.int32)
            else:
                data = np.frombuffer(frames, dtype=np.uint8)
            if n_ch > 1:
                data = data.reshape(-1, n_ch)

    # Convert to float32 in [-1.0, 1.0]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    else:
        data = data.astype(np.float32)

    # Downmix stereo to mono
    if len(data.shape) > 1 and data.shape[1] > 1:
        data = data.mean(axis=1)
    elif len(data.shape) > 1 and data.shape[0] > 1:
        data = data.mean(axis=0)

    data = data.flatten()

    # Resample to 16,000 Hz if necessary
    if sr != target_sr and len(data) > 0:
        num_samples = int(round(len(data) * float(target_sr) / sr))
        data = signal.resample(data, num_samples).astype(np.float32)

    # Peak normalization for clear audio
    peak = np.max(np.abs(data))
    if peak > 0.001:
        data = (data / peak) * 0.95

    return data


class WhisperTranscriber:
    def __init__(self, model_name="base"):
        print("=" * 60)
        print(f"Loading Whisper Model ({model_name})...")
        print("=" * 60)
        self.model = whisper.load_model(model_name)
        print("Whisper model loaded successfully.")

    def transcribe(self, audio_input):
        """
        Transcribes audio input (file path or numpy array) using Whisper.
        Uses pure-Python resampling so ffmpeg is not required.
        """
        if isinstance(audio_input, str):
            if not os.path.exists(audio_input):
                raise FileNotFoundError(f"Audio file not found: {audio_input}")
            audio_array = safe_load_audio(audio_input)
        elif isinstance(audio_input, np.ndarray):
            audio_array = safe_load_audio(audio_input)
        else:
            raise ValueError(f"Unsupported audio input type: {type(audio_input)}")

        if len(audio_array) == 0:
            return ""

        # Check if audio is completely silent
        rms = np.sqrt(np.mean(audio_array ** 2))
        if rms < 0.002:
            print("Audio contains near-total silence; returning empty transcript.")
            return ""

        print(f"\nTranscribing {len(audio_array)/16000:.1f}s audio with Whisper...")
        try:
            result = self.model.transcribe(
                audio_array,
                language="en",
                fp16=False,
                temperature=0.0
            )
            transcript = result["text"].strip()
            print(f"Transcription completed: '{transcript}'")
            return transcript
        except Exception as e:
            print(f"Whisper transcription error: {e}")
            return ""


if __name__ == "__main__":
    audio_path = "data/interviews/recordings/candidate_test/interview.wav"
    if os.path.exists(audio_path):
        transcriber = WhisperTranscriber()
        transcript = transcriber.transcribe(audio_path)
        print("\nTranscript:", transcript)