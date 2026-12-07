"""Audio input, preprocessing, resampling, and Voice Activity Detection (VAD)."""

from dataclasses import dataclass
from math import gcd
import os
import subprocess
import wave
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from . import config


@dataclass
class AudioData:
    """Normalized mono audio signal plus VAD mask and framing metadata."""

    samples: np.ndarray            # Analysis-rate mono float32 in [-1.0, 1.0]
    sample_rate: int               # Analysis sample rate (e.g., 16000 Hz)
    native_samples: np.ndarray     # Native-rate mono float32 (for full-band spectral checks)
    native_sample_rate: int        # Original file/mic sample rate
    duration_sec: float
    frame_times: np.ndarray        # Center timestamp (s) for each analysis frame
    frame_rms: np.ndarray          # RMS energy per analysis frame
    frame_dbfs: np.ndarray         # dBFS per analysis frame
    speech_mask: np.ndarray        # Boolean mask of active speech frames
    noise_floor_dbfs: float
    source_path: str = ""


def _to_mono_float32(data: np.ndarray) -> np.ndarray:
    """Converts integer or multi-channel audio array to mono float32 in [-1.0, 1.0]."""
    arr = np.asarray(data)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        # uint8 WAV is unsigned centered at 128
        if arr.dtype == np.uint8:
            arr = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            scale = float(max(abs(info.min), info.max))
            arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32)

    return np.clip(arr, -1.0, 1.0)


def _read_24bit_wav(filepath: str) -> tuple[int, np.ndarray]:
    """Reads 24-bit PCM WAV files cleanly using stdlib wave + numpy."""
    with wave.open(filepath, "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    bytes_arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    # Sign-extend 24-bit little-endian integers to int32
    padded = np.zeros((bytes_arr.shape[0], 4), dtype=np.uint8)
    padded[:, :3] = bytes_arr
    padded[:, 3] = np.where((bytes_arr[:, 2] & 0x80) != 0, 0xFF, 0x00)
    int32_vals = padded.view(np.int32).reshape(-1)
    if n_channels > 1:
        int32_vals = int32_vals.reshape(-1, n_channels)
    samples = int32_vals.astype(np.float32) / 8388608.0
    return sr, _to_mono_float32(samples)


def load_audio_file(filepath: str) -> tuple[np.ndarray, int]:
    """
    Loads an audio file as mono float32 samples and sample rate.
    WAV files are loaded natively via scipy/wave; other formats fall back
    to soundfile or ffmpeg if available.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Audio file not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".wav":
        try:
            sr, data = wavfile.read(filepath)
            return _to_mono_float32(data), int(sr)
        except ValueError:
            # Handle 24-bit PCM WAV which older/certain wavfile readers reject
            with wave.open(filepath, "rb") as wf:
                sampwidth = wf.getsampwidth()
            if sampwidth == 3:
                sr, samples = _read_24bit_wav(filepath)
                return samples, int(sr)
            raise

    # Optional multi-format support via soundfile
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(filepath, dtype="float32")
        return _to_mono_float32(data), int(sr)
    except ImportError:
        pass
    except Exception:
        pass

    # Optional fallback via ffmpeg -> temporary PCM WAV bytes in stdout
    try:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            filepath,
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            str(config.ANALYSIS_SAMPLE_RATE),
            "-",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if res.returncode == 0 and res.stdout:
            pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, config.ANALYSIS_SAMPLE_RATE
    except FileNotFoundError:
        pass

    raise RuntimeError(
        f"Could not load '{filepath}'. Native loader supports .wav; "
        "install 'soundfile' or 'ffmpeg' for compressed audio formats."
    )


def record_microphone(
    duration_sec: float = config.DEFAULT_RECORD_DURATION,
    sample_rate: int = config.DEFAULT_RECORD_SAMPLE_RATE,
    device_index: int | None = config.DEFAULT_AUDIO_DEVICE_INDEX,
    save_path: str | None = None,
) -> tuple[np.ndarray, int]:
    """
    Captures live mono audio from a microphone using sounddevice.
    Optionally writes a 16-bit PCM WAV file if save_path is provided.
    """
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Live microphone capture requires 'sounddevice'. "
            "Install it with: pip install sounddevice"
        ) from exc

    n_samples = int(round(duration_sec * sample_rate))
    try:
        recording = sd.rec(
            n_samples,
            samplerate=sample_rate,
            channels=config.DEFAULT_RECORD_CHANNELS,
            device=device_index,
            dtype="int16",
        )
        sd.wait()
    except Exception:
        # Fall back to system default device if explicit device_index fails
        recording = sd.rec(
            n_samples,
            samplerate=sample_rate,
            channels=config.DEFAULT_RECORD_CHANNELS,
            device=None,
            dtype="int16",
        )
        sd.wait()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with wave.open(save_path, "wb") as wf:
            wf.setnchannels(config.DEFAULT_RECORD_CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(recording.tobytes())

    samples = _to_mono_float32(recording)
    return samples, sample_rate


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resamples 1D float audio cleanly using polyphase filtering."""
    if orig_sr == target_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = resample_poly(samples, up, down)
    return np.clip(resampled, -1.0, 1.0).astype(np.float32)


def remove_dc_and_rumble(samples: np.ndarray, sample_rate: int, cutoff_hz: float = 35.0) -> np.ndarray:
    """Removes DC offset and sub-35 Hz mic handling rumble while preserving vocal range."""
    if len(samples) == 0:
        return samples
    centered = samples - float(np.mean(samples))
    # Need enough samples for filtfilt padding
    if len(centered) > 32 and sample_rate > cutoff_hz * 4:
        sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
        centered = sosfiltfilt(sos, centered)
    return centered.astype(np.float32)


def frame_signal(
    samples: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """Slices a 1D signal into overlapping (n_frames, frame_length) windows."""
    if len(samples) == 0:
        return np.empty((0, frame_length), dtype=np.float32)
    if len(samples) < frame_length:
        padded = np.pad(samples, (0, frame_length - len(samples)))
        return padded[np.newaxis, :]
    return np.lib.stride_tricks.sliding_window_view(samples, frame_length)[::hop_length].copy()


def prepare_audio(
    samples: np.ndarray,
    sample_rate: int,
    target_sr: int = config.ANALYSIS_SAMPLE_RATE,
    source_path: str = "",
) -> AudioData:
    """
    Normalizes, removes DC/sub-vocal rumble, resamples to analysis rate,
    and computes frame-level RMS/dBFS and adaptive VAD speech mask.
    """
    native_clean = remove_dc_and_rumble(_to_mono_float32(samples), sample_rate)
    analysis_samples = resample_audio(native_clean, sample_rate, target_sr)
    duration_sec = float(len(analysis_samples) / target_sr) if target_sr > 0 else 0.0

    frame_len = max(16, int(round(config.FRAME_DURATION_SEC * target_sr)))
    hop_len = max(8, int(round(config.HOP_DURATION_SEC * target_sr)))
    frames = frame_signal(analysis_samples, frame_len, hop_len)

    if len(frames) == 0:
        empty = np.array([], dtype=np.float32)
        return AudioData(
            samples=analysis_samples,
            sample_rate=target_sr,
            native_samples=native_clean,
            native_sample_rate=sample_rate,
            duration_sec=duration_sec,
            frame_times=empty,
            frame_rms=empty,
            frame_dbfs=empty,
            speech_mask=np.array([], dtype=bool),
            noise_floor_dbfs=-100.0,
            source_path=source_path,
        )

    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-10))
    frame_times = (np.arange(len(frames)) * hop_len + frame_len / 2.0) / float(target_sr)

    noise_floor_dbfs = float(np.percentile(frame_dbfs, 15))
    max_frame_dbfs = float(np.max(frame_dbfs))

    if max_frame_dbfs < config.VAD_ABS_SILENCE_DBFS:
        speech_mask = np.zeros(len(frame_dbfs), dtype=bool)
    else:
        rel_threshold = max_frame_dbfs - config.VAD_TOP_DB
        if (max_frame_dbfs - noise_floor_dbfs) > (config.VAD_NOISE_MARGIN_DB + 2.0):
            noise_gate = min(
                noise_floor_dbfs + config.VAD_NOISE_MARGIN_DB * 0.6,
                max_frame_dbfs - 4.0,
            )
            adaptive_threshold = max(config.VAD_ABS_SILENCE_DBFS, rel_threshold, noise_gate)
        else:
            adaptive_threshold = max(config.VAD_ABS_SILENCE_DBFS, rel_threshold)
        speech_mask = frame_dbfs >= adaptive_threshold

    return AudioData(
        samples=analysis_samples,
        sample_rate=target_sr,
        native_samples=native_clean,
        native_sample_rate=sample_rate,
        duration_sec=duration_sec,
        frame_times=frame_times,
        frame_rms=frame_rms,
        frame_dbfs=frame_dbfs,
        speech_mask=speech_mask,
        noise_floor_dbfs=noise_floor_dbfs,
        source_path=source_path,
    )
