"""
Baburao 2.0 — Low-Latency Local-First Voice Engine.

Pipeline:
1. Persistent 16 kHz mono float32 microphone capture (`sounddevice.InputStream`) gated by
   stateful offline Silero VAD ONNX (~0.5 ms/frame) with pre-roll & fast silence endpointing.
2. Sub-millisecond DSP preprocessing (DC removal, 85 Hz Butterworth high-pass, noise-gated RMS norm).
3. Cached SpeakerTDNN biometric verification (only when voice lock is enabled).
4. In-memory Faster-Whisper INT8 ASR (`base`, 8 CPU threads, greedy decode, `hotwords`, zero disk I/O),
   with strict-timeout Groq `whisper-large-v3-turbo` fallback.
5. ONNX-tuned Piper VITS neural TTS (`intra_op_num_threads=6`) streamed directly to `sounddevice`
   (~75-80 ms time-to-first-audio), thread-safe barge-in preemption, and 0 ms pre-cached RAM fillers.
"""

from __future__ import annotations

import collections
import io
import json
import os
import queue
import random
import re
import threading
import time
import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from config import (
    VOICE_GROQ_ASR_MODEL,
    VOICE_GROQ_ASR_TIMEOUT,
    VOICE_PIPER_INTRA_THREADS,
    VOICE_PIPER_LENGTH_SCALE,
    VOICE_PRE_ROLL_MS,
    VOICE_SAMPLE_RATE,
    VOICE_SILENCE_MS,
    VOICE_VAD_THRESHOLD,
    VOICE_WHISPER_CPU_THREADS,
    VOICE_WHISPER_MODEL,
)

if TYPE_CHECKING:
    from groq import Groq


def _check_hf_online() -> bool:
    import socket

    original_timeout = socket.getdefaulttimeout()
    try:
        socket.setdefaulttimeout(0.8)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("huggingface.co", 443))
        return True
    except Exception:
        return False
    finally:
        socket.setdefaulttimeout(original_timeout)


# ==================== DSP AUDIO PREPROCESSING (<1 ms) ====================

_HPF_SOS_CACHE: dict[tuple[int, float], np.ndarray] = {}
_HPF_LOCK = threading.Lock()


def _get_highpass_sos(sample_rate: int = 16000, cutoff_hz: float = 85.0) -> np.ndarray | None:
    """Return cached 2nd-order Butterworth high-pass SOS filter coefficients."""
    key = (int(sample_rate), float(cutoff_hz))
    sos = _HPF_SOS_CACHE.get(key)
    if sos is None:
        with _HPF_LOCK:
            sos = _HPF_SOS_CACHE.get(key)
            if sos is None:
                try:
                    from scipy.signal import butter

                    nyq = 0.5 * sample_rate
                    if 0.0 < cutoff_hz < nyq:
                        sos = butter(4, cutoff_hz / nyq, btype="highpass", output="sos")
                        _HPF_SOS_CACHE[key] = sos
                except Exception:
                    return None
    return sos


def preprocess_audio_float32(audio: np.ndarray, sample_rate: int = VOICE_SAMPLE_RATE) -> np.ndarray:
    """Fast (<1 ms) microphone cleanup: DC offset removal, 85 Hz fan/hum HPF, and noise-gated RMS normalization."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    # 1. Remove DC offset
    out = arr - float(np.mean(arr))

    # 2. High-pass filter at 85 Hz to remove laptop fan rumble, AC hum, and desk thumps
    sos = _get_highpass_sos(sample_rate=sample_rate, cutoff_hz=85.0)
    if sos is not None and out.size >= 16:
        try:
            from scipy.signal import sosfilt

            out = sosfilt(sos, out).astype(np.float32, copy=False)
        except Exception:
            pass

    # 3. Noise-floor-gated soft RMS normalization (tuned for quiet digital array mics; never boosts pure silence)
    rms = float(np.sqrt(np.mean(out * out) + 1e-12))
    if rms > 0.0015:
        target_rms = 0.08
        gain = min(12.0, max(0.35, target_rms / rms))
        out = out * gain
        peak = float(np.max(np.abs(out)))
        if peak > 0.92:
            out = out * (0.92 / peak)

    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def float32_to_wav_bytes(audio: np.ndarray, sample_rate: int = VOICE_SAMPLE_RATE) -> bytes:
    """Encode 1D mono float32 [-1.0, 1.0] array into 16-bit PCM WAV bytes in memory."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def denoise_audio_bytes(wav_data: bytes) -> bytes:
    """Apply fast high-pass denoising & soft RMS normalization to WAV bytes."""
    if not wav_data:
        return wav_data
    try:
        from neural.audio_models import audio_to_float32_16k

        pcm = audio_to_float32_16k(wav_data, target_sr=VOICE_SAMPLE_RATE)
        if pcm.size == 0:
            return wav_data
        cleaned = preprocess_audio_float32(pcm, sample_rate=VOICE_SAMPLE_RATE)
        return float32_to_wav_bytes(cleaned, sample_rate=VOICE_SAMPLE_RATE)
    except Exception:
        return wav_data


# ==================== ONNX-TUNED PIPER TTS + STREAMING PLAYBACK ====================

engine = None

_piper_lock = threading.Lock()
_local_piper_voice = None
_local_piper_failed = False

_speech_lock = threading.Lock()
_speech_state_lock = threading.Lock()
_speech_generation = 0
_speech_stop_event = threading.Event()
_is_speaking_event = threading.Event()
_voice_mode_active_event = threading.Event()
_last_speech_end_ts = 0.0
_stop_speech_flag = False

_voice_metrics_lock = threading.Lock()
_voice_metrics: dict[str, object] = {
    "last_dsp_ms": 0.0,
    "last_asr_ms": 0.0,
    "last_tts_ttfa_ms": 0.0,
    "last_tts_total_ms": 0.0,
    "active_whisper_model": VOICE_WHISPER_MODEL,
}


def _record_metric(key: str, value):
    with _voice_metrics_lock:
        _voice_metrics[key] = value


def get_voice_metrics() -> dict[str, object]:
    """Return live voice engine health, loaded model flags, and latest stage latencies."""
    from neural.audio_models import _SILERO_MODEL

    with _voice_metrics_lock:
        snap = dict(_voice_metrics)
    with _filler_cache_lock:
        fillers_cached = len(_filler_pcm_cache)
    snap.update(
        {
            "piper_loaded": _local_piper_voice is not None,
            "whisper_loaded": _local_whisper_model is not None,
            "silero_vad_loaded": _SILERO_MODEL is not None,
            "fillers_cached": fillers_cached,
            "speaking": is_speaking(),
            "voice_mode_active": is_voice_mode_active(),
            "whisper_cpu_threads": VOICE_WHISPER_CPU_THREADS,
            "piper_intra_threads": VOICE_PIPER_INTRA_THREADS,
        }
    )
    return snap


def set_voice_mode_active(active: bool):
    """Mark whether interactive voice loop mode is currently active."""
    if active:
        _voice_mode_active_event.set()
    else:
        _voice_mode_active_event.clear()


def is_voice_mode_active() -> bool:
    return _voice_mode_active_event.is_set()

VOICE_FILLER_PHRASES = (
    "Hmm, let me think about that...",
    "Let me check that for you...",
    "Give me a second to check...",
)
_filler_cache_lock = threading.Lock()
_filler_pcm_cache: dict[str, tuple[np.ndarray, int]] = {}


def _load_piper_voice_optimized(model_path: str):
    """Load Piper ONNX model with tuned CPU threads to prevent spinlock thrashing (~76ms TTFA vs ~818ms)."""
    from piper import PiperVoice

    config_path = f"{model_path}.json"
    try:
        import onnxruntime as ort
        from piper.config import PiperConfig
        from piper.voice import ESPEAK_DATA_DIR

        with open(config_path, "r", encoding="utf-8") as cf:
            config_dict = json.load(cf)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(VOICE_PIPER_INTRA_THREADS))
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        # Disable busy-wait spinning so Piper never burns laptop CPU or fights CTranslate2/Whisper threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        return PiperVoice(
            config=PiperConfig.from_dict(config_dict),
            session=session,
            espeak_data_dir=Path(ESPEAK_DATA_DIR),
            download_dir=Path.cwd(),
        )
    except Exception:
        return PiperVoice.load(model_path)


def get_piper_voice():
    """Lazily load the local Piper neural VITS (CNN+Flow+HiFi-GAN) voice model offline-first."""
    global _local_piper_voice, _local_piper_failed
    if _local_piper_failed:
        raise RuntimeError("Local Piper voice previously failed to load. Skipping retry.")

    if _local_piper_voice is None:
        with _piper_lock:
            if _local_piper_failed:
                raise RuntimeError("Local Piper voice previously failed to load. Skipping retry.")
            if _local_piper_voice is None:
                try:
                    import logging

                    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
                    from huggingface_hub import hf_hub_download

                    direct_onnx = os.path.join("models", "en", "en_US", "ryan", "medium", "en_US-ryan-medium.onnx")
                    direct_json = direct_onnx + ".json"

                    # Offline-First Loading Rule: check direct local_dir cache first, then hf_hub_download(local_files_only=True)
                    if os.path.exists(direct_onnx) and os.path.exists(direct_json):
                        model_path = direct_onnx
                    else:
                        try:
                            model_path = hf_hub_download(
                                repo_id="rhasspy/piper-voices",
                                filename="en/en_US/ryan/medium/en_US-ryan-medium.onnx",
                                local_dir="models",
                                local_files_only=True,
                            )
                            hf_hub_download(
                                repo_id="rhasspy/piper-voices",
                                filename="en/en_US/ryan/medium/en_US-ryan-medium.onnx.json",
                                local_dir="models",
                                local_files_only=True,
                            )
                        except Exception as offline_err:
                            if os.environ.get("HF_HUB_OFFLINE") == "1" or not _check_hf_online():
                                os.environ["HF_HUB_OFFLINE"] = "1"
                                raise RuntimeError(
                                    "Hugging Face is offline and local cached Piper model was not found."
                                ) from offline_err
                            model_path = hf_hub_download(
                                repo_id="rhasspy/piper-voices",
                                filename="en/en_US/ryan/medium/en_US-ryan-medium.onnx",
                                local_dir="models",
                                local_files_only=False,
                            )
                            hf_hub_download(
                                repo_id="rhasspy/piper-voices",
                                filename="en/en_US/ryan/medium/en_US-ryan-medium.onnx.json",
                                local_dir="models",
                                local_files_only=False,
                            )

                    _local_piper_voice = _load_piper_voice_optimized(model_path)
                except Exception as e:
                    _local_piper_failed = True
                    raise e
    return _local_piper_voice


def _get_piper_syn_config():
    try:
        from piper.config import SynthesisConfig

        return SynthesisConfig(length_scale=VOICE_PIPER_LENGTH_SCALE)
    except Exception:
        return None


def precache_voice_fillers() -> int:
    """Pre-synthesize Tier 4 filler phrases into RAM once for 0 ms playback & zero CPU contention."""
    cached_count = 0
    try:
        voice = get_piper_voice()
        syn_cfg = _get_piper_syn_config()
        for phrase in VOICE_FILLER_PHRASES:
            with _filler_cache_lock:
                if phrase in _filler_pcm_cache:
                    cached_count += 1
                    continue
            chunks = []
            sr = 22050
            for ch in voice.synthesize(phrase, syn_config=syn_cfg):
                sr = int(ch.sample_rate)
                chunks.append(np.asarray(ch.audio_float_array, dtype=np.float32))
            if chunks:
                pcm = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
                with _filler_cache_lock:
                    _filler_pcm_cache[phrase] = (pcm, sr)
                cached_count += 1
    except Exception:
        pass
    return cached_count


def clean_text_for_speech(text: str) -> str:
    """Clean markdown, code blocks, links, URLs, emojis, and long logs before TTS synthesis."""
    from config import normalize_emojis

    if "Window:" in text and "Process ID:" in text:
        windows_count = text.count("Window:")
        return f"I have listed the {windows_count} open windows on the screen."

    text = re.sub(r"```[a-zA-Z0-9_-]*\n.*?```", " Here is the code block. ", text, flags=re.DOTALL)
    text = re.sub(r"\|.*?\|", " ", text)
    # Convert markdown links [label](url) -> label and strip bare URLs without swallowing trailing punctuation
    text = re.sub(r"\[([^\]]+)\]\((?:https?://|file://)[^)]+\)", r"\1", text)
    text = re.sub(r"https?://[^\s]+?(?=[.!?,;:]*(?:\s|$))", "", text)
    text = re.sub(r"(?m)^\s*[-•*]\s+", "", text)
    text = re.sub(r"\[(OK|FAIL|WARN|INFO|STOP)\]", "", text)
    text = text.replace("°C", " degrees Celsius").replace("°F", " degrees Fahrenheit")
    text = re.sub(r"\*+", "", text)
    text = re.sub(r"#+", "", text)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"_+", "", text)
    text = normalize_emojis(text, strip_all=True)
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) > 300:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        shortened = ""
        for s in sentences:
            candidate = f"{shortened} {s}".strip() if shortened else s
            if len(candidate) < 250:
                shortened = candidate
            else:
                break
        if not shortened:
            shortened = text[:250].rstrip() + "..."
        text = f"{shortened} I have printed the full details in the terminal."

    return text.strip()


def is_speaking() -> bool:
    """Return True while TTS audio is actively playing."""
    return _is_speaking_event.is_set()


def stop_speaking():
    """Immediately halt ongoing TTS playback (streaming sounddevice & winsound fallback)."""
    global _speech_generation, _stop_speech_flag
    with _speech_state_lock:
        _speech_generation += 1
        _stop_speech_flag = True
        _speech_stop_event.set()
    try:
        import winsound

        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        pass


def _is_speech_cancelled(my_gen: int) -> bool:
    return _speech_stop_event.is_set() or _stop_speech_flag or my_gen != _speech_generation


class PersistentAudioPlayer:
    """Reusable sounddevice OutputStream eliminating ~350 ms WASAPI open/close overhead per turn."""

    SLICE_SAMPLES = 1024  # ~46 ms at 22.05 kHz -> <50 ms barge-in stop responsiveness

    def __init__(self):
        self._stream = None
        self._sample_rate: int | None = None
        self._lock = threading.RLock()

    def _close_unlocked(self):
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self._sample_rate = None

    def _ensure_stream(self, sample_rate: int):
        import sounddevice as sd

        sr = int(sample_rate)
        if self._stream is not None and self._sample_rate == sr and self._stream.active:
            return self._stream
        self._close_unlocked()
        self._stream = sd.OutputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            blocksize=0,
        )
        self._stream.start()
        self._sample_rate = sr
        return self._stream

    def play_chunks(self, chunk_iter, my_gen: int, track_metrics: bool = False) -> bool:
        t0 = time.perf_counter()
        first_chunk_logged = False
        with self._lock:
            try:
                for pcm_chunk, sr in chunk_iter:
                    if _is_speech_cancelled(my_gen):
                        self._abort_stream()
                        return True

                    if track_metrics and not first_chunk_logged:
                        _record_metric("last_tts_ttfa_ms", round((time.perf_counter() - t0) * 1000.0, 1))
                        first_chunk_logged = True

                    arr = np.asarray(pcm_chunk, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue

                    stream = self._ensure_stream(int(sr))
                    for offset in range(0, arr.size, self.SLICE_SAMPLES):
                        if _is_speech_cancelled(my_gen):
                            self._abort_stream()
                            return True
                        block = arr[offset : offset + self.SLICE_SAMPLES]
                        stream.write(block[:, None])

                if track_metrics:
                    _record_metric("last_tts_total_ms", round((time.perf_counter() - t0) * 1000.0, 1))
                return True
            except Exception:
                self._abort_stream()
                raise

    def _abort_stream(self):
        if self._stream is not None:
            try:
                self._stream.abort()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
            self._sample_rate = None

    def close(self):
        with self._lock:
            self._close_unlocked()


_audio_player = PersistentAudioPlayer()


def close_audio_player():
    """Close the persistent TTS output stream cleanly on shutdown."""
    _audio_player.close()


def _stream_float_chunks_sounddevice(chunk_iter, my_gen: int, track_metrics: bool = False) -> bool:
    """Stream Piper float32 chunks straight to the persistent speaker stream (<50 ms stop latency)."""
    return _audio_player.play_chunks(chunk_iter, my_gen, track_metrics=track_metrics)


def _play_cached_pcm(pcm: np.ndarray, sr: int, my_gen: int) -> bool:
    """Play an in-memory float32 PCM buffer via sounddevice (or winsound fallback)."""
    try:
        return _stream_float_chunks_sounddevice(iter([(pcm, sr)]), my_gen)
    except Exception:
        try:
            import winsound

            wav_bytes = float32_to_wav_bytes(pcm, sample_rate=sr)
            if _is_speech_cancelled(my_gen):
                return True
            winsound.PlaySound(wav_bytes, winsound.SND_MEMORY)
            return True
        except Exception:
            return False


def _speak_pyttsx3_fallback(spoken_text: str):
    """Windows SAPI5 fallback when Piper ONNX is unavailable."""
    import ctypes
    import pyttsx3

    ctypes.windll.ole32.CoInitialize(None)
    try:
        local_engine = pyttsx3.init(driverName="sapi5")
        voices = local_engine.getProperty("voices")
        is_urgent = any(
            w in spoken_text.lower()
            for w in ("warning", "urgent", "danger", "quick", "immediately", "notice", "alert")
        )
        if voices:
            local_engine.setProperty("voice", voices[0].id)
        local_engine.setProperty("rate", 215 if is_urgent else 175)
        local_engine.setProperty("volume", 1.0)
        local_engine.say(spoken_text)
        local_engine.runAndWait()
        del local_engine
    finally:
        ctypes.windll.ole32.CoUninitialize()


def speak_async(text: str):
    """Speak text aloud in a background daemon thread."""
    threading.Thread(target=speak, args=(text,), daemon=True).start()


def speak_filler_async(phrase: str | None = None):
    """Play a pre-cached Tier 4 filler clip from RAM (0 ms synthesis) without interrupting active speech."""
    chosen = phrase or random.choice(VOICE_FILLER_PHRASES)

    def _run_filler():
        global _speech_generation, _stop_speech_flag, _last_speech_end_ts
        if _is_speaking_event.is_set():
            return

        with _filler_cache_lock:
            cached = _filler_pcm_cache.get(chosen)

        if not _speech_lock.acquire(blocking=False):
            return
        my_gen = -1
        try:
            with _speech_state_lock:
                _speech_generation += 1
                my_gen = _speech_generation
                _stop_speech_flag = False
                _speech_stop_event.clear()

            from tools.visualizer import vis_state

            _is_speaking_event.set()
            vis_state.set_state("speaking")

            if cached is not None:
                pcm, sr = cached
                _play_cached_pcm(pcm, sr, my_gen)
            else:
                try:
                    voice = get_piper_voice()
                    syn_cfg = _get_piper_syn_config()
                    chunks = []
                    sr = 22050

                    def _gen():
                        nonlocal sr
                        for ch in voice.synthesize(chosen, syn_config=syn_cfg):
                            sr = int(ch.sample_rate)
                            arr = np.asarray(ch.audio_float_array, dtype=np.float32)
                            chunks.append(arr)
                            yield arr, sr

                    _stream_float_chunks_sounddevice(_gen(), my_gen)
                    if chunks and not _is_speech_cancelled(my_gen):
                        with _filler_cache_lock:
                            _filler_pcm_cache[chosen] = (np.ascontiguousarray(np.concatenate(chunks)), sr)
                except Exception:
                    pass
        finally:
            _last_speech_end_ts = time.monotonic()
            _is_speaking_event.clear()
            with _speech_state_lock:
                still_current = my_gen == _speech_generation
            if still_current:
                try:
                    from tools.visualizer import vis_state

                    vis_state.set_state("thinking")
                except Exception:
                    pass
            _speech_lock.release()

    threading.Thread(target=_run_filler, daemon=True).start()


def speak(text: str):
    """Speak text aloud using streaming ONNX-tuned Piper TTS, with winsound/pyttsx3 fallback."""
    global _speech_generation, _stop_speech_flag, _last_speech_end_ts
    if not text:
        return
    print(f"Agent (Speaking): {text}")

    spoken_text = clean_text_for_speech(text)
    if not spoken_text:
        return

    # Preempt any stale filler or prior speech cleanly before taking playback lock
    with _speech_state_lock:
        _speech_generation += 1
        my_gen = _speech_generation
        _stop_speech_flag = True
        _speech_stop_event.set()
    try:
        import winsound

        winsound.PlaySound(None, winsound.SND_PURGE)
    except Exception:
        pass

    with _speech_lock:
        with _speech_state_lock:
            if my_gen != _speech_generation:
                return
            _stop_speech_flag = False
            _speech_stop_event.clear()

        from tools.visualizer import vis_state

        _is_speaking_event.set()
        vis_state.set_state("speaking")
        try:
            # 1. Streaming local Piper VITS neural TTS (zero temp files, ~75 ms TTFA)
            try:
                voice = get_piper_voice()
                syn_cfg = _get_piper_syn_config()

                def _piper_chunks():
                    for ch in voice.synthesize(spoken_text, syn_config=syn_cfg):
                        yield ch.audio_float_array, int(ch.sample_rate)

                try:
                    _stream_float_chunks_sounddevice(_piper_chunks(), my_gen, track_metrics=True)
                    return
                except Exception:
                    # Fallback to in-memory WAV playback via winsound if sounddevice output fails
                    import winsound

                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wav_file:
                        voice.synthesize_wav(spoken_text, wav_file, syn_config=syn_cfg)
                    if _is_speech_cancelled(my_gen):
                        return
                    winsound.PlaySound(buf.getvalue(), winsound.SND_MEMORY)
                    return
            except Exception as piper_err:
                print(f"Piper TTS failed/unavailable ({piper_err}). Falling back to pyttsx3...")

            # 2. Windows SAPI5 fallback
            try:
                if not _is_speech_cancelled(my_gen):
                    _speak_pyttsx3_fallback(spoken_text)
            except Exception as e:
                print(f"Local pyttsx3 speaking failed: {e}")
        finally:
            _last_speech_end_ts = time.monotonic()
            _is_speaking_event.clear()
            with _speech_state_lock:
                still_current = my_gen == _speech_generation
            if still_current:
                vis_state.set_state("listening")


# ==================== PERSISTENT 16 kHz AUDIO CAPTURE + SILERO VAD ====================


class PersistentAudioCapture:
    """Persistent 16 kHz mono float32 sounddevice capture gated by stateful offline Silero VAD."""

    def __init__(self, sample_rate: int = VOICE_SAMPLE_RATE, frame_samples: int = 512):
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
        self._stream = None
        self._stream_lock = threading.Lock()
        self._vad = None

    def _callback(self, indata, frames, time_info, status):
        frame = np.ascontiguousarray(indata[:, 0], dtype=np.float32).copy()
        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                pass

    def _ensure_started(self) -> bool:
        with self._stream_lock:
            if self._vad is None:
                from neural.audio_models import StreamingSileroVAD

                self._vad = StreamingSileroVAD()
            if not self._vad.is_available():
                return False

            if self._stream is None:
                import sounddevice as sd

                self._stream = sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=self.frame_samples,
                    callback=self._callback,
                )
                self._stream.start()
            elif not self._stream.active:
                self._stream.start()
            return True

    def _drain_queue(self):
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def capture_utterance(
        self,
        timeout: float = 10.0,
        phrase_time_limit: float = 15.0,
        vad_threshold: float = VOICE_VAD_THRESHOLD,
        silence_ms: int = VOICE_SILENCE_MS,
        pre_roll_ms: int = VOICE_PRE_ROLL_MS,
        stop_event: threading.Event | None = None,
    ) -> np.ndarray | None:
        """Capture one spoken utterance at 16 kHz float32 using stateful Silero VAD endpointing."""
        if stop_event is not None and stop_event.is_set():
            return None
        if not self._ensure_started():
            raise RuntimeError("Persistent sounddevice + Silero VAD stream unavailable.")

        # Echo suppression: wait while TTS is speaking + brief room reverb cooldown (150 ms)
        while is_speaking() or (time.monotonic() - _last_speech_end_ts) < 0.15:
            if stop_event is not None and stop_event.is_set():
                return None
            self._drain_queue()
            time.sleep(0.03)

        self._drain_queue()
        self._vad.reset()

        frame_ms = (self.frame_samples * 1000.0) / self.sample_rate  # 32.0 ms
        pre_roll_frames = max(2, int(round(pre_roll_ms / frame_ms)))
        silence_frames_limit = max(6, int(round(silence_ms / frame_ms)))
        max_utterance_frames = max(16, int(round((phrase_time_limit * 1000.0) / frame_ms)))
        min_onset_frames = 4  # ~128 ms sustained speech rejects breathing, keyboard taps, and mouse clicks
        min_speech_frames = 6  # ~192 ms minimum valid utterance

        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=pre_roll_frames)
        recorded: list[np.ndarray] = []
        speech_started = False
        onset_streak = 0
        silence_streak = 0
        voiced_frames = 0
        noise_rms_ema = 0.0003  # Adapts automatically from quiet digital mics (0.00003) to fan noise (0.005)
        start_wait_ts = time.monotonic()

        while True:
            if stop_event is not None and stop_event.is_set():
                return None

            # If TTS starts asynchronously (e.g. proactive alert), pause cleanly without self-hearing
            if is_speaking():
                if speech_started:
                    break
                self._drain_queue()
                self._vad.reset()
                pre_roll.clear()
                onset_streak = 0
                time.sleep(0.03)
                continue

            if not speech_started and (time.monotonic() - start_wait_ts) >= timeout:
                return None

            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            prob = self._vad.score_frame(frame)
            adaptive_floor = max(0.0006, min(0.012, noise_rms_ema * 2.2))
            is_speech_frame = prob >= vad_threshold and rms >= adaptive_floor

            if not speech_started:
                pre_roll.append(frame)
                if is_speech_frame:
                    onset_streak += 1
                    if onset_streak >= min_onset_frames:
                        speech_started = True
                        recorded.extend(pre_roll)
                        pre_roll.clear()
                        voiced_frames = onset_streak
                        silence_streak = 0
                else:
                    onset_streak = 0
                    if prob < 0.25:
                        noise_rms_ema = 0.92 * noise_rms_ema + 0.08 * rms
            else:
                recorded.append(frame)
                if is_speech_frame:
                    voiced_frames += 1
                    silence_streak = 0
                else:
                    silence_streak += 1

                # Adaptive trailing silence: allow slightly longer mid-sentence thinking pause on short starts (<1.0s)
                eff_silence_limit = (
                    int(round(silence_frames_limit * 1.25)) if voiced_frames < 32 else silence_frames_limit
                )
                if silence_streak >= eff_silence_limit or len(recorded) >= max_utterance_frames:
                    break

        if voiced_frames < min_speech_frames or not recorded:
            return None

        # Trim excess trailing silence while keeping ~160 ms natural tail padding for Whisper
        keep_tail = 5
        trim_count = max(0, silence_streak - keep_tail)
        if trim_count > 0 and trim_count < len(recorded):
            recorded = recorded[:-trim_count]

        out_arr = np.ascontiguousarray(np.concatenate(recorded), dtype=np.float32)
        if float(np.sqrt(np.mean(out_arr * out_arr) + 1e-12)) < 0.0012:
            return None
        return out_arr

    def close(self):
        with self._stream_lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self._drain_queue()


_audio_capture: PersistentAudioCapture | None = None
_capture_lock = threading.Lock()
_fallback_recognizer = None
_fallback_calibrated = False


def get_audio_capture() -> PersistentAudioCapture:
    global _audio_capture
    if _audio_capture is None:
        with _capture_lock:
            if _audio_capture is None:
                _audio_capture = PersistentAudioCapture(sample_rate=VOICE_SAMPLE_RATE, frame_samples=512)
    return _audio_capture


def close_audio_capture():
    """Stop and close the persistent microphone stream cleanly on voice-mode shutdown."""
    global _audio_capture
    with _capture_lock:
        if _audio_capture is not None:
            _audio_capture.close()
            _audio_capture = None


def close_voice_engines():
    """Cleanly stop and release both persistent microphone input and speaker output streams."""
    stop_speaking()
    close_audio_capture()
    close_audio_player()


def _capture_with_sr_fallback(timeout: float = 10.0, phrase_time_limit: float = 15.0) -> np.ndarray | None:
    """Fallback microphone capture via SpeechRecognition with cached Recognizer (no per-turn calibration)."""
    global _fallback_recognizer, _fallback_calibrated
    import speech_recognition as sr
    from neural.audio_models import audio_to_float32_16k

    if _fallback_recognizer is None:
        rec = sr.Recognizer()
        rec.energy_threshold = 150
        rec.dynamic_energy_threshold = True
        rec.dynamic_energy_adjustment_damping = 0.12
        rec.dynamic_energy_adjustment_ratio = 1.3
        rec.pause_threshold = max(0.55, VOICE_SILENCE_MS / 1000.0)
        rec.phrase_threshold = 0.25
        _fallback_recognizer = rec

    try:
        with sr.Microphone(sample_rate=VOICE_SAMPLE_RATE) as source:
            if not _fallback_calibrated:
                _fallback_recognizer.adjust_for_ambient_noise(source, duration=0.25)
                _fallback_calibrated = True
            audio = _fallback_recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
        return audio_to_float32_16k(audio.get_wav_data(), target_sr=VOICE_SAMPLE_RATE)
    except sr.WaitTimeoutError:
        return None


# ==================== FAST LOCAL WHISPER ASR (IN-MEMORY FLOAT32) ====================

_whisper_lock = threading.Lock()
_local_whisper_model = None
_local_whisper_failed = False

VOICE_ASR_HOTWORDS = "Baburao Pratik Brave YouTube Marathi Chrome WhatsApp Bluetooth WiFi"
VOICE_ASR_INITIAL_PROMPT = "Open WhatsApp. Send hi to Uday on WhatsApp. Open Brave. Open Chrome. YouTube."

WHISPER_HALLUCINATIONS = {
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subscribe to my channel",
    "like and subscribe",
    "see you in the next video",
    "bye bye",
    "you",
    "the end",
    "thank you",
    "thanks",
    "unusual noise",
    "music",
    "applause",
    "subtitles by amara.org",
    "subtitles by",
    "subscribe",
    "hmm",
    "uh",
    "um",
    "okay",
}


def get_whisper_model():
    """Lazily load local Faster-Whisper Transformer ASR model offline-first with optimal CPU threading."""
    global _local_whisper_model, _local_whisper_failed
    if _local_whisper_failed:
        raise RuntimeError("Local Whisper model previously failed to load. Skipping retry.")

    if _local_whisper_model is None:
        with _whisper_lock:
            if _local_whisper_failed:
                raise RuntimeError("Local Whisper model previously failed to load. Skipping retry.")
            if _local_whisper_model is None:
                try:
                    from faster_whisper import WhisperModel

                    candidates = [VOICE_WHISPER_MODEL]
                    for alt in ("base", "small"):
                        if alt not in candidates:
                            candidates.append(alt)

                    # Offline-First Loading Rule: always try local_files_only=True across cached candidates first
                    last_offline_err = None
                    for model_name in candidates:
                        try:
                            _local_whisper_model = WhisperModel(
                                model_name,
                                device="cpu",
                                compute_type="int8",
                                cpu_threads=VOICE_WHISPER_CPU_THREADS,
                                local_files_only=True,
                            )
                            _record_metric("active_whisper_model", model_name)
                            break
                        except Exception as err:
                            last_offline_err = err

                    if _local_whisper_model is None:
                        if os.environ.get("HF_HUB_OFFLINE") == "1" or not _check_hf_online():
                            os.environ["HF_HUB_OFFLINE"] = "1"
                            raise RuntimeError(
                                "Hugging Face is offline and local cached Whisper model was not found."
                            ) from last_offline_err
                        _local_whisper_model = WhisperModel(
                            VOICE_WHISPER_MODEL,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=VOICE_WHISPER_CPU_THREADS,
                            local_files_only=False,
                        )
                except Exception as e:
                    _local_whisper_failed = True
                    raise e
    return _local_whisper_model


_HALLUCINATION_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "at", "by", "is", "are",
    "was", "were", "be", "it", "my", "your", "you", "i", "me", "this", "that", "with", "from",
}


def _is_repetitive_hallucination(text: str) -> bool:
    """Detect degenerate Whisper repetition/keyword-salad hallucinations (e.g. 'Chrome WhatsApp ... Chrome WhatsApp')."""
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    if len(words) < 6:
        return False
    unique_ratio = len(set(words)) / len(words)
    if unique_ratio < 0.55:
        return True
    # Catch repeated non-stopword bigrams (classic Whisper prompt/loop hallucination)
    content_bigrams: dict[tuple[str, str], int] = {}
    for a, b in zip(words, words[1:]):
        if a not in _HALLUCINATION_STOPWORDS and b not in _HALLUCINATION_STOPWORDS:
            pair = (a, b)
            content_bigrams[pair] = content_bigrams.get(pair, 0) + 1
            if content_bigrams[pair] >= 2:
                return True
    return False


def transcribe_audio_array(audio_16k: np.ndarray, groq_client: Groq | None = None) -> str:
    """Transcribe a preprocessed 16 kHz mono float32 array in memory using Faster-Whisper (or Groq turbo fallback)."""
    if audio_16k is None or audio_16k.size < 800:
        return ""

    try:
        model = get_whisper_model()
        t0 = time.perf_counter()
        # Note: Do NOT pass hotwords= here — Whisper 'base' echoes hotwords verbatim on quiet frames.
        # A brief sentence initial_prompt improves WhatsApp/app/contact spelling with zero tone/noise hallucination.
        segments, _ = model.transcribe(
            audio_16k,
            beam_size=1,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            word_timestamps=False,
            without_timestamps=False,
            vad_filter=False,
            no_speech_threshold=0.55,
            max_new_tokens=64,
            no_repeat_ngram_size=3,
            initial_prompt=VOICE_ASR_INITIAL_PROMPT,
        )

        kept_parts = []
        for seg in segments:
            no_speech_prob = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
            if no_speech_prob > 0.65 or (no_speech_prob > 0.45 and avg_logprob < -1.0):
                continue
            kept_parts.append(seg.text)

        text = "".join(kept_parts).strip()
        asr_ms = (time.perf_counter() - t0) * 1000.0
        _record_metric("last_asr_ms", round(asr_ms, 1))

        text_check = re.sub(r"[.?!,]+$", "", text.lower().strip())
        if not text_check or text_check in WHISPER_HALLUCINATIONS or _is_repetitive_hallucination(text_check):
            return ""

        print(f"You (Spoken - Local Whisper {asr_ms:.0f}ms): {text}")
        return text
    except Exception as local_err:
        print(f"Local transcription unavailable ({local_err}). Falling back to Groq Whisper API...")
        if not groq_client:
            return ""
        audio_file = io.BytesIO(float32_to_wav_bytes(audio_16k, sample_rate=VOICE_SAMPLE_RATE))
        audio_file.name = "speech.wav"
        t0 = time.perf_counter()
        transcription = groq_client.audio.transcriptions.create(
            file=audio_file,
            model=VOICE_GROQ_ASR_MODEL,
            language="en",
            response_format="json",
            timeout=VOICE_GROQ_ASR_TIMEOUT,
        )
        asr_ms = (time.perf_counter() - t0) * 1000.0
        text = transcription.text.strip()
        text_check = re.sub(r"[.?!,]+$", "", text.lower().strip())
        if not text_check or text_check in WHISPER_HALLUCINATIONS:
            return ""
        print(f"You (Spoken - Groq Cloud {asr_ms:.0f}ms): {text}")
        return text


def listen_and_transcribe(
    groq_client: Groq | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Listen via persistent 16 kHz Silero-VAD stream, denoise, verify biometrics, and transcribe in memory."""
    if stop_event is not None and stop_event.is_set():
        return ""
    from tools.visualizer import vis_state

    vis_state.set_state("listening")
    print("\nListening... (Speak now)")

    used_streaming_vad = False
    try:
        try:
            audio_16k = get_audio_capture().capture_utterance(
                timeout=10.0,
                phrase_time_limit=15.0,
                stop_event=stop_event,
            )
            used_streaming_vad = True
        except Exception as stream_err:
            if stop_event is not None and stop_event.is_set():
                return ""
            print(f"[Voice Capture Fallback] Streaming mic unavailable ({stream_err}); using SpeechRecognition.")
            audio_16k = _capture_with_sr_fallback(timeout=10.0, phrase_time_limit=15.0)
    except Exception as e:
        print(f"Microphone error: {e}")
        return ""

    if (stop_event is not None and stop_event.is_set()) or audio_16k is None or audio_16k.size < 800:
        return ""

    vis_state.set_state("thinking")
    try:
        t_dsp = time.perf_counter()
        audio_16k = preprocess_audio_float32(audio_16k, sample_rate=VOICE_SAMPLE_RATE)
        _record_metric("last_dsp_ms", round((time.perf_counter() - t_dsp) * 1000.0, 2))

        # 1. Offline speech activity check if fallback capture was used (streaming capture already ran Silero VAD)
        if not used_streaming_vad:
            from neural.audio_models import check_speech_activity

            if not check_speech_activity(audio_16k, sample_rate=VOICE_SAMPLE_RATE, threshold=VOICE_VAD_THRESHOLD):
                print("[Silero/Neural VAD] Ignored non-speech ambient noise frame.")
                return ""

        # 2. Neural SpeakerTDNN 1D-CNN Biometric Verification (fast no-op when voice_lock is off)
        if not verify_speaker(audio_16k):
            print("\033[91m[Security Warning] SpeakerTDNN identity verification failed. Command ignored.\033[0m")
            return ""

        # 3. In-memory Faster-Whisper ASR (or strict-timeout Groq Turbo fallback)
        return transcribe_audio_array(audio_16k, groq_client=groq_client)
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


# ==================== PARALLEL INDEPENDENT ENGINE WARM-UP ====================


def preload_voice_engines_parallel():
    """Warm-load Piper (+RAM fillers), Faster-Whisper (+warmup pass), and Silero VAD in separate decoupled threads."""
    print("[Voice Engine] Parallel warm-loading Piper, Whisper, and Silero VAD in background...")

    def _load_piper_task():
        try:
            get_piper_voice()
            precache_voice_fillers()
        except Exception as err:
            print(f"[Warning] Failed to pre-load Piper model in background: {err}")

    def _load_whisper_task():
        try:
            model = get_whisper_model()
            # Tiny silent warmup pass avoids first-command CTranslate2 allocation/JIT spike
            silence = np.zeros(int(VOICE_SAMPLE_RATE * 0.25), dtype=np.float32)
            list(
                model.transcribe(
                    silence,
                    beam_size=1,
                    language="en",
                    temperature=0.0,
                    condition_on_previous_text=False,
                    without_timestamps=False,
                    max_new_tokens=8,
                )[0]
            )
        except Exception as err:
            print(f"[Warning] Failed to pre-load Whisper model in background: {err}")

    def _load_vad_task():
        try:
            from neural.audio_models import get_silero_vad_model

            get_silero_vad_model()
        except Exception as err:
            print(f"[Warning] Failed to pre-load Silero VAD in background: {err}")

    threading.Thread(target=_load_piper_task, daemon=True, name="voice-preload-piper").start()
    threading.Thread(target=_load_whisper_task, daemon=True, name="voice-preload-whisper").start()
    threading.Thread(target=_load_vad_task, daemon=True, name="voice-preload-vad").start()


# ==================== SPEAKER BIOMETRICS & WAKE-WORD ====================

_voice_profile_cache_lock = threading.Lock()
_voice_profile_cache: dict[str, object] = {
    "ts": 0.0,
    "locked": False,
    "profile": None,
}
_VOICE_PROFILE_CACHE_TTL_SEC = 5.0


def invalidate_voice_profile_cache():
    """Force verify_speaker() to reload voice_lock/voice_profile from SQLite on next check."""
    with _voice_profile_cache_lock:
        _voice_profile_cache["ts"] = 0.0


def record_voice_sample() -> bytes | None:
    """Record a short 16 kHz voice sample from the microphone and return denoised WAV bytes."""
    try:
        audio_16k = get_audio_capture().capture_utterance(timeout=5.0, phrase_time_limit=5.0)
        if audio_16k is not None and audio_16k.size >= 800:
            cleaned = preprocess_audio_float32(audio_16k, sample_rate=VOICE_SAMPLE_RATE)
            return float32_to_wav_bytes(cleaned, sample_rate=VOICE_SAMPLE_RATE)
    except Exception:
        pass

    try:
        import speech_recognition as sr

        recognizer = sr.Recognizer()
        with sr.Microphone(sample_rate=VOICE_SAMPLE_RATE) as source:
            print("\nRecording voice sample... Please speak for 3-4 seconds.")
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)
            return denoise_audio_bytes(audio.get_wav_data())
    except Exception as e:
        print(f"Error recording voice sample: {e}")
        return None


def compute_mfcc_profile(wav_data: bytes | np.ndarray) -> list[float] | None:
    """Extract normalized 128-D speaker d-vector using PyTorch SpeakerTDNN (1D-CNN) in <10ms on CPU."""
    from neural.audio_models import extract_speaker_embedding

    return extract_speaker_embedding(wav_data, sample_rate=VOICE_SAMPLE_RATE)


def enroll_voice() -> str:
    """Record a voice sample, extract SpeakerTDNN d-vector, and store in SQLite."""
    from tools.database import set_voice_setting

    speak("Please get ready to record your voice. Speak clearly for 4 seconds.")
    time.sleep(0.4)

    wav_data = record_voice_sample()
    if not wav_data:
        err = "Failed to capture microphone input."
        speak(err)
        return err

    profile = compute_mfcc_profile(wav_data)
    if not profile:
        err = "Failed to extract neural voice embedding."
        speak(err)
        return err

    set_voice_setting("voice_profile", json.dumps(profile))
    set_voice_setting("voice_lock", "true")
    invalidate_voice_profile_cache()
    msg = "Voice enrolled successfully using SpeakerTDNN neural biometrics!"
    speak(msg)
    return msg


def verify_speaker(wav_data: bytes | np.ndarray) -> bool:
    """Compare incoming audio with enrolled SpeakerTDNN embedding using cached SQLite settings."""
    now = time.monotonic()
    with _voice_profile_cache_lock:
        if (now - float(_voice_profile_cache["ts"])) > _VOICE_PROFILE_CACHE_TTL_SEC:
            from tools.database import get_voice_setting

            locked = get_voice_setting("voice_lock") == "true"
            profile_arr = None
            if locked:
                profile_str = get_voice_setting("voice_profile")
                if profile_str:
                    try:
                        profile_arr = np.array(json.loads(profile_str), dtype=np.float32)
                    except Exception:
                        profile_arr = None
            _voice_profile_cache["locked"] = locked
            _voice_profile_cache["profile"] = profile_arr
            _voice_profile_cache["ts"] = now

        locked = bool(_voice_profile_cache["locked"])
        profile = _voice_profile_cache["profile"]

    if not locked or profile is None:
        return True

    try:
        curr = compute_mfcc_profile(wav_data)
        if not curr:
            return False
        curr_arr = np.array(curr, dtype=np.float32)
        if profile.shape != curr_arr.shape:
            return True

        norm_a = np.linalg.norm(profile)
        norm_b = np.linalg.norm(curr_arr)
        if norm_a == 0 or norm_b == 0:
            return False
        similarity = float(np.dot(profile, curr_arr) / (norm_a * norm_b))
        print(f"[SpeakerTDNN Biometrics] Cosine Similarity: {similarity:.4f}")
        return similarity >= 0.72
    except Exception as e:
        print(f"[Voice Biometrics Error] {e}")
        return True


def detect_wake_word_neural(wav_data: bytes | np.ndarray) -> float:
    """Score WAV audio buffer or float32 array using WakeWordConvGRU (1D-CNN + BiGRU)."""
    try:
        import torch
        from neural.audio_models import compute_log_mel, get_wakeword_model, wav_bytes_to_float_tensor

        model = get_wakeword_model()
        if model is None:
            return 0.0
        wf = wav_bytes_to_float_tensor(wav_data, target_sr=16000)
        mel = compute_log_mel(wf, sample_rate=16000, n_mels=40)
        with torch.no_grad():
            return float(model(mel).item())
    except Exception:
        return 0.0


def listen_for_wake_word(groq_client: Groq | None = None) -> bool:
    """Fast short-window wake-word listener ('baburao', 'hey baburao', 'wake up')."""
    try:
        audio_16k = get_audio_capture().capture_utterance(
            timeout=8.0,
            phrase_time_limit=3.0,
            silence_ms=350,
        )
        if audio_16k is None or audio_16k.size < 800:
            return False
        audio_16k = preprocess_audio_float32(audio_16k, sample_rate=VOICE_SAMPLE_RATE)
        sp = transcribe_audio_array(audio_16k, groq_client=groq_client)
    except Exception:
        sp = listen_and_transcribe(groq_client)
    if not sp:
        return False
    sp_clean = sp.lower().strip()
    wake_triggers = ("baburao", "hey baburao", "hi baburao", "wake up", "hello baburao", "agent", "babu rao")
    return any(w in sp_clean for w in wake_triggers)
