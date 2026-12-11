"""
Module 4: Neural Voice & Audio Models (RNN + 1D-CNN / TDNN) on CPU using PyTorch & Torchaudio:
1. StreamingVAD_RNN: Stateful 2-layer GRU RNN Voice Activity Detector over 40-bin Log-Mel frames.
2. WakeWordConvGRU: 1D-CNN + BiGRU Wake-Word Detector ('Baburao' / 'Hey Baburao').
3. SpeakerTDNN: 1D Dilated Time-Delay CNN + Statistical Pooling producing 128-D speaker d-vectors
   (replaces slow TensorFlow MFCC import in <10ms on CPU).
"""

import os
import io
import math
import wave
import threading
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from neural import WEIGHTS_DIR

VAD_RNN_PATH = os.path.join(WEIGHTS_DIR, "streaming_vad_rnn.pt")
WAKEWORD_PATH = os.path.join(WEIGHTS_DIR, "wakeword_conv_gru.pt")
SPEAKER_TDNN_PATH = os.path.join(WEIGHTS_DIR, "speaker_tdnn.pt")

_MEL_LOCK = threading.Lock()
_MEL_TRANSFORMS: dict[tuple[int, int], object] = {}


def _resample_float32(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Fast polyphase resampling to target_sr on CPU using SciPy (with torchaudio fallback)."""
    if orig_sr == target_sr or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    try:
        from scipy.signal import resample_poly
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        return np.ascontiguousarray(resample_poly(pcm, up, down), dtype=np.float32)
    except Exception:
        import torchaudio
        wf = torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32)).unsqueeze(0)
        return torchaudio.functional.resample(wf, orig_freq=orig_sr, new_freq=target_sr).squeeze(0).numpy()


def audio_to_float32_16k(
    audio: bytes | np.ndarray,
    sample_rate: int = 16000,
    target_sr: int = 16000,
) -> np.ndarray:
    """Convert WAV bytes or float32/int16 NumPy audio into contiguous 1D mono float32 at target_sr."""
    if isinstance(audio, np.ndarray):
        arr = audio
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if arr.dtype == np.int16:
            pcm = arr.astype(np.float32) / 32768.0
        elif arr.dtype == np.int32:
            pcm = arr.astype(np.float32) / 2147483648.0
        else:
            pcm = np.ascontiguousarray(arr, dtype=np.float32)
        return _resample_float32(pcm, sample_rate, target_sr)

    with wave.open(io.BytesIO(audio), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0

    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)

    return _resample_float32(pcm, sr, target_sr)


def wav_bytes_to_float_tensor(wav_data: bytes | np.ndarray, target_sr: int = 16000, sample_rate: int = 16000) -> torch.Tensor:
    """Decode WAV PCM bytes (or float32 array) into mono float32 waveform tensor (1, N) at target_sr."""
    pcm = audio_to_float32_16k(wav_data, sample_rate=sample_rate, target_sr=target_sr)
    return torch.from_numpy(pcm).unsqueeze(0)  # (1, N)


def compute_log_mel(waveform: torch.Tensor, sample_rate: int = 16000, n_mels: int = 40) -> torch.Tensor:
    """Compute (B, n_mels, T_frames) Log-Mel Spectrogram using a cached Torchaudio transform."""
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    key = (int(sample_rate), int(n_mels))
    mel_transform = _MEL_TRANSFORMS.get(key)
    if mel_transform is None:
        with _MEL_LOCK:
            mel_transform = _MEL_TRANSFORMS.get(key)
            if mel_transform is None:
                import torchaudio
                mel_transform = torchaudio.transforms.MelSpectrogram(
                    sample_rate=sample_rate,
                    n_fft=512,
                    win_length=400,
                    hop_length=160,
                    n_mels=n_mels,
                )
                _MEL_TRANSFORMS[key] = mel_transform
    mel_spec = mel_transform(waveform)
    return torch.log(mel_spec.clamp(min=1e-6))


class StreamingVAD_RNN(nn.Module):
    """Stateful 2-Layer GRU Recurrent Neural Network for real-time frame-level speech detection."""

    def __init__(self, n_mels: int = 40, hidden_dim: int = 48):
        super().__init__()
        self.norm = nn.LayerNorm(n_mels)
        self.gru = nn.GRU(n_mels, hidden_dim, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self, log_mel_seq: torch.Tensor, h_prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # log_mel_seq: (B, T_frames, n_mels)
        x = self.norm(log_mel_seq)
        out, h_next = self.gru(x, h_prev)
        probs = torch.sigmoid(self.head(out)).squeeze(-1)
        return probs, h_next


class WakeWordConvGRU(nn.Module):
    """1D-CNN + BiGRU Wake-Word Detector ('Baburao' / 'Hey Baburao') over Log-Mel Spectrograms."""

    def __init__(self, n_mels: int = 40):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_mels, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.gru = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(128, 1)
        self.head = nn.Sequential(
            nn.Linear(128, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: (B, n_mels=40, T_frames)
        feat = self.cnn(log_mel).transpose(1, 2)  # (B, T', 64)
        seq, _ = self.gru(feat)                   # (B, T', 128)
        weights = torch.softmax(self.attn(seq), dim=1)
        pooled = (seq * weights).sum(dim=1)
        return torch.sigmoid(self.head(pooled)).squeeze(-1)


class SpeakerTDNN(nn.Module):
    """1D Dilated Time-Delay CNN (TDNN) + Statistical Pooling + L2-Normalized Speaker d-Vector."""

    def __init__(self, in_mels: int = 40, emb_dim: int = 128):
        super().__init__()
        self.tdnn1 = nn.Conv1d(in_mels, 128, kernel_size=5, dilation=1, padding=2)
        self.bn1 = nn.BatchNorm1d(128)
        self.tdnn2 = nn.Conv1d(128, 128, kernel_size=3, dilation=2, padding=2)
        self.bn2 = nn.BatchNorm1d(128)
        self.tdnn3 = nn.Conv1d(128, 192, kernel_size=3, dilation=3, padding=3)
        self.bn3 = nn.BatchNorm1d(192)
        self.proj = nn.Sequential(
            nn.Linear(192 * 2, 192),
            nn.GELU(),
            nn.Linear(192, emb_dim),
        )

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        # log_mel: (B, 40, T)
        x = F.silu(self.bn1(self.tdnn1(log_mel)))
        x = F.silu(self.bn2(self.tdnn2(x)))
        x = F.silu(self.bn3(self.tdnn3(x)))  # (B, 192, T)

        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False).clamp(min=1e-5)
        stats = torch.cat([mean, std], dim=-1)  # (B, 384)
        emb = self.proj(stats)
        return F.normalize(emb, p=2, dim=-1)


_VAD_MODEL: StreamingVAD_RNN | None = None
_WAKE_MODEL: WakeWordConvGRU | None = None
_SPEAKER_MODEL: SpeakerTDNN | None = None

_SILERO_LOCK = threading.Lock()
_SILERO_MODEL = None
_SILERO_FAILED = False


def get_silero_vad_model():
    """Lazily load the offline pretrained Silero VAD ONNX model bundled in faster-whisper (<1ms/frame)."""
    global _SILERO_MODEL, _SILERO_FAILED
    if _SILERO_FAILED:
        return None
    if _SILERO_MODEL is None:
        with _SILERO_LOCK:
            if _SILERO_MODEL is None and not _SILERO_FAILED:
                try:
                    from faster_whisper.vad import get_vad_model
                    _SILERO_MODEL = get_vad_model()
                except Exception as e:
                    _SILERO_FAILED = True
                    print(f"[Silero VAD Warning] Offline Silero VAD unavailable: {e}")
    return _SILERO_MODEL


class StreamingSileroVAD:
    """Stateful real-time 16 kHz Silero VAD scorer over 512-sample (32 ms) frames (~0.5 ms/frame on CPU)."""

    FRAME_SAMPLES = 512
    CONTEXT_SAMPLES = 64

    def __init__(self):
        self._model = get_silero_vad_model()
        self.reset()

    def is_available(self) -> bool:
        return self._model is not None

    def reset(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((self.CONTEXT_SAMPLES,), dtype=np.float32)

    def score_frame(self, frame: np.ndarray) -> float:
        """Score a single 512-sample float32 16 kHz audio frame and advance recurrent state."""
        if self._model is None:
            return 1.0
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if arr.size < self.FRAME_SAMPLES:
            padded = np.zeros(self.FRAME_SAMPLES, dtype=np.float32)
            padded[: arr.size] = arr
            arr = padded
        elif arr.size > self.FRAME_SAMPLES:
            arr = arr[: self.FRAME_SAMPLES]

        window = np.concatenate([self._context, arr])[None, :]  # (1, 576)
        self._context = arr[-self.CONTEXT_SAMPLES :].copy()
        probs, self._h, self._c = self._model.session.run(
            None,
            {"input": window, "h": self._h, "c": self._c},
        )
        return float(np.asarray(probs).reshape(-1)[0])


def get_vad_rnn() -> StreamingVAD_RNN | None:
    global _VAD_MODEL
    if _VAD_MODEL is None and os.path.exists(VAD_RNN_PATH):
        try:
            m = StreamingVAD_RNN()
            m.load_state_dict(torch.load(VAD_RNN_PATH, map_location="cpu", weights_only=True))
            m.eval()
            _VAD_MODEL = m
        except Exception as e:
            print(f"[VAD RNN Warning] {e}")
    return _VAD_MODEL


def get_wakeword_model() -> WakeWordConvGRU | None:
    global _WAKE_MODEL
    if _WAKE_MODEL is None and os.path.exists(WAKEWORD_PATH):
        try:
            m = WakeWordConvGRU()
            m.load_state_dict(torch.load(WAKEWORD_PATH, map_location="cpu", weights_only=True))
            m.eval()
            _WAKE_MODEL = m
        except Exception as e:
            print(f"[WakeWord CNN-GRU Warning] {e}")
    return _WAKE_MODEL


def get_speaker_tdnn() -> SpeakerTDNN | None:
    global _SPEAKER_MODEL
    if _SPEAKER_MODEL is None and os.path.exists(SPEAKER_TDNN_PATH):
        try:
            m = SpeakerTDNN()
            m.load_state_dict(torch.load(SPEAKER_TDNN_PATH, map_location="cpu", weights_only=True))
            m.eval()
            _SPEAKER_MODEL = m
        except Exception as e:
            print(f"[Speaker TDNN Warning] {e}")
    return _SPEAKER_MODEL


def extract_speaker_embedding(wav_data: bytes | np.ndarray, sample_rate: int = 16000) -> list[float] | None:
    """Compute normalized 128-D speaker d-vector from WAV bytes or float32 array using SpeakerTDNN on CPU (<10ms)."""
    try:
        waveform = wav_bytes_to_float_tensor(wav_data, target_sr=16000, sample_rate=sample_rate)
        if waveform.shape[-1] < 800:
            return None
        log_mel = compute_log_mel(waveform, sample_rate=16000, n_mels=40)
        # Cepstral mean normalization for microphone distance invariance
        log_mel = log_mel - log_mel.mean(dim=-1, keepdim=True)

        model = get_speaker_tdnn()
        if model is not None:
            with torch.no_grad():
                vec = model(log_mel).squeeze(0)
                return vec.tolist()

        # Fallback: normalized mean+std Log-Mel summary vector if weights missing
        mean = log_mel.squeeze(0).mean(dim=-1)
        std = log_mel.squeeze(0).std(dim=-1, unbiased=False)
        stat = F.normalize(torch.cat([mean, std], dim=-1), p=2, dim=-1)
        return stat.tolist()
    except Exception as e:
        print(f"[Speaker TDNN Error] {e}")
        return None


def check_speech_activity_silero(
    audio: bytes | np.ndarray,
    sample_rate: int = 16000,
    threshold: float = 0.45,
) -> bool | None:
    """Run offline pretrained Silero VAD ONNX over audio bytes or float32 array. Returns None if unavailable."""
    model = get_silero_vad_model()
    if model is None:
        return None
    try:
        pcm = audio_to_float32_16k(audio, sample_rate=sample_rate, target_sr=16000)
        if pcm.size < 800:
            return False
        frame_size = StreamingSileroVAD.FRAME_SAMPLES
        rem = pcm.size % frame_size
        if rem:
            pcm = np.pad(pcm, (0, frame_size - rem), mode="constant")
        probs = np.asarray(model(pcm), dtype=np.float32).reshape(-1)
        if probs.size == 0:
            return False
        max_prob = float(probs.max())
        active_frames = int((probs >= threshold).sum())
        return max_prob >= threshold and active_frames >= 2
    except Exception:
        return None


def check_speech_activity_rnn(
    wav_data: bytes | np.ndarray,
    threshold: float = 0.35,
    sample_rate: int = 16000,
) -> bool:
    """Run StreamingVAD_RNN over recorded WAV bytes or float32 array to filter pure ambient noise."""
    try:
        model = get_vad_rnn()
        if model is None:
            return True
        waveform = wav_bytes_to_float_tensor(wav_data, target_sr=16000, sample_rate=sample_rate)
        if waveform.shape[-1] < 800:
            return False
        log_mel = compute_log_mel(waveform, sample_rate=16000, n_mels=40).transpose(1, 2)  # (1, T, 40)
        with torch.no_grad():
            frame_probs, _ = model(log_mel)
            active_ratio = float((frame_probs > 0.5).float().mean().item())
            max_prob = float(frame_probs.max().item())
        return max_prob >= threshold or active_ratio >= 0.08
    except Exception:
        return True


def check_speech_activity(
    audio: bytes | np.ndarray,
    sample_rate: int = 16000,
    threshold: float = 0.45,
) -> bool:
    """Primary speech activity gate: pretrained offline Silero VAD first, with StreamingVAD_RNN fallback."""
    silero_res = check_speech_activity_silero(audio, sample_rate=sample_rate, threshold=threshold)
    if silero_res is not None:
        return silero_res
    return check_speech_activity_rnn(audio, threshold=min(threshold, 0.35), sample_rate=sample_rate)
