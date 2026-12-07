"""Voice pattern analyzer: temporal cadence, jitter/shimmer, MFCC voiceprint, and pattern matching."""

from dataclasses import dataclass
import json
import numpy as np
from scipy.fft import dct
from scipy.ndimage import binary_closing, binary_opening
from scipy.signal import find_peaks

from . import config
from .audio_input import AudioData, frame_signal
from .frequency_analyzer import FrequencyResult
from .loudness_detector import LoudnessResult
from .pitch_detector import PitchResult


@dataclass
class VoicePatternResult:
    """Temporal speaking pattern + acoustic MFCC timbral signature."""

    has_pattern: bool
    pattern_summary: str
    cadence_label: str
    rhythm_label: str
    total_duration_sec: float
    active_speech_sec: float
    silence_sec: float
    speech_activity_pct: float
    speech_burst_count: int
    pause_count: int
    mean_burst_duration_sec: float
    mean_pause_duration_sec: float
    cadence_bursts_per_sec: float
    jitter_pct: float                   # Frame-to-frame voiced pitch perturbation (%)
    shimmer_pct: float                  # Frame-to-frame voiced amplitude perturbation (%)
    mfcc_mean: list[float]              # 13-dim mean MFCCs over active speech
    mfcc_std: list[float]               # 13-dim std MFCCs over active speech
    delta_mfcc_mean: list[float]        # 13-dim mean delta MFCCs
    timbral_signature: list[float]      # L2-normalized voiceprint vector for comparison

    def to_dict(self, include_vectors: bool = True) -> dict:
        data = {
            "has_pattern": self.has_pattern,
            "pattern_summary": self.pattern_summary,
            "cadence_label": self.cadence_label,
            "rhythm_label": self.rhythm_label,
            "total_duration_sec": round(self.total_duration_sec, 3),
            "active_speech_sec": round(self.active_speech_sec, 3),
            "silence_sec": round(self.silence_sec, 3),
            "speech_activity_pct": round(self.speech_activity_pct, 1),
            "speech_burst_count": self.speech_burst_count,
            "pause_count": self.pause_count,
            "mean_burst_duration_sec": round(self.mean_burst_duration_sec, 3),
            "mean_pause_duration_sec": round(self.mean_pause_duration_sec, 3),
            "cadence_bursts_per_sec": round(self.cadence_bursts_per_sec, 2),
            "jitter_pct": round(self.jitter_pct, 2),
            "shimmer_pct": round(self.shimmer_pct, 2),
        }
        if include_vectors:
            data["mfcc_mean"] = [round(x, 4) for x in self.mfcc_mean]
            data["mfcc_std"] = [round(x, 4) for x in self.mfcc_std]
            data["delta_mfcc_mean"] = [round(x, 4) for x in self.delta_mfcc_mean]
            data["timbral_signature"] = [round(x, 6) for x in self.timbral_signature]
        return data


def _extract_segments(mask: np.ndarray, hop_sec: float, min_len_sec: float, target_val: bool) -> list[float]:
    """Finds contiguous runs equal to target_val and returns their durations in seconds."""
    durations: list[float] = []
    n = len(mask)
    i = 0
    while i < n:
        if bool(mask[i]) != target_val:
            i += 1
            continue
        j = i
        while j < n and bool(mask[j]) == target_val:
            j += 1
        dur = (j - i) * hop_sec
        if dur >= min_len_sec:
            durations.append(dur)
        i = j
    return durations


def _compute_cadence_rate(audio: AudioData, smoothed_mask: np.ndarray) -> float:
    """Estimates syllable/energy-burst cadence (peaks per active speech second)."""
    active_sec = float(np.sum(smoothed_mask) * config.HOP_DURATION_SEC)
    if active_sec < config.MIN_ACTIVE_SPEECH_SEC or len(audio.frame_rms) < 5:
        return 0.0

    # Smooth RMS envelope (~50 ms box filter) to track syllabic energy pulses
    kernel_len = max(3, int(round(0.05 / config.HOP_DURATION_SEC)))
    kernel = np.ones(kernel_len, dtype=np.float32) / kernel_len
    env = np.convolve(audio.frame_rms, kernel, mode="same")
    env_active = env * smoothed_mask.astype(np.float32)

    peak_max = float(np.max(env_active))
    if peak_max <= 1e-8:
        return 0.0

    min_peak_dist = max(2, int(round(0.12 / config.HOP_DURATION_SEC)))
    peaks, _ = find_peaks(
        env_active,
        distance=min_peak_dist,
        height=peak_max * 0.12,
        prominence=peak_max * 0.10,
    )
    return float(len(peaks) / active_sec)


def _compute_jitter_and_shimmer(audio: AudioData, pitch: PitchResult) -> tuple[float, float]:
    """Computes relative frame-to-frame pitch jitter (%) and amplitude shimmer (%) on voiced runs."""
    if not pitch.has_pitch or len(pitch.f0_contour_hz) < 4:
        return 0.0, 0.0

    contour = pitch.f0_contour_hz
    # Map loudness RMS onto pitch frame timestamps
    if len(audio.frame_times) > 0 and len(audio.frame_rms) > 0:
        rms_at_pitch = np.interp(pitch.frame_times, audio.frame_times, audio.frame_rms)
    else:
        rms_at_pitch = np.zeros_like(contour)

    period_diffs: list[float] = []
    periods_all: list[float] = []
    amp_diffs: list[float] = []
    amps_all: list[float] = []

    for i in range(len(contour) - 1):
        f0_a, f0_b = float(contour[i]), float(contour[i + 1])
        if f0_a > 0.0 and f0_b > 0.0:
            t_a, t_b = 1.0 / f0_a, 1.0 / f0_b
            period_diffs.append(abs(t_a - t_b))
            periods_all.append(t_a)
            a_a, a_b = float(rms_at_pitch[i]), float(rms_at_pitch[i + 1])
            if a_a > 1e-8 and a_b > 1e-8:
                amp_diffs.append(abs(a_a - a_b))
                amps_all.append(a_a)

    jitter_pct = (
        float(np.mean(period_diffs) / np.mean(periods_all) * 100.0)
        if period_diffs and np.mean(periods_all) > 0
        else 0.0
    )
    shimmer_pct = (
        float(np.mean(amp_diffs) / np.mean(amps_all) * 100.0)
        if amp_diffs and np.mean(amps_all) > 0
        else 0.0
    )
    return jitter_pct, shimmer_pct


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int, nfft: int, n_mels: int, fmin: float = 50.0) -> np.ndarray:
    """Constructs triangular Mel filterbank matrix of shape (n_mels, nfft // 2 + 1)."""
    fmax = sr / 2.0
    mel_points = np.linspace(_hz_to_mel(np.array([fmin]))[0], _hz_to_mel(np.array([fmax]))[0], n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((nfft + 1) * hz_points / sr).astype(int)

    n_freqs = nfft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fbank[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fbank[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fbank


def _compute_mfcc_features(audio: AudioData) -> tuple[list[float], list[float], list[float], list[float]]:
    """Extracts 13 MFCCs + Deltas over active speech frames and builds L2-normalized voiceprint."""
    n_mfcc = config.N_MFCC
    zeros = [0.0] * n_mfcc
    if len(audio.samples) == 0 or not np.any(audio.speech_mask):
        return zeros, zeros, zeros, [0.0] * (n_mfcc * 2 + (n_mfcc - 1))

    sr = audio.sample_rate
    frame_len = max(32, int(round(config.FRAME_DURATION_SEC * sr)))
    hop_len = max(16, int(round(config.HOP_DURATION_SEC * sr)))
    frames = frame_signal(audio.samples, frame_len, hop_len)

    n = min(len(frames), len(audio.speech_mask))
    active_frames = frames[:n][audio.speech_mask[:n]]
    if len(active_frames) == 0:
        return zeros, zeros, zeros, [0.0] * (n_mfcc * 2 + (n_mfcc - 1))

    # Pre-emphasis improves high-formant clarity in MFCCs
    pre_emph = np.concatenate(
        [active_frames[:, :1], active_frames[:, 1:] - 0.97 * active_frames[:, :-1]],
        axis=1,
    )
    nfft = max(512, 1 << (frame_len - 1).bit_length())
    window = np.hanning(frame_len).astype(np.float32)
    power_spec = (np.abs(np.fft.rfft(pre_emph * window[np.newaxis, :], n=nfft, axis=1)) ** 2) / nfft

    fbank = _mel_filterbank(sr, nfft, config.N_MELS, fmin=50.0)
    mel_energy = np.dot(power_spec, fbank.T)
    log_mel = np.log(np.maximum(mel_energy, 1e-10))
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]

    # Frame-to-frame delta MFCCs
    if len(mfccs) >= 3:
        deltas = np.gradient(mfccs, axis=0)
    else:
        deltas = np.zeros_like(mfccs)

    mfcc_mean = np.mean(mfccs, axis=0)
    mfcc_std = np.std(mfccs, axis=0)
    delta_mean = np.mean(deltas, axis=0)

    # Loudness-invariant timbral vector: exclude MFCC[0] (overall log-energy), keep shape MFCC[1:] + std + delta
    raw_sig = np.concatenate([mfcc_mean[1:], mfcc_std, delta_mean]).astype(np.float64)
    norm = float(np.linalg.norm(raw_sig))
    timbral_sig = (raw_sig / norm) if norm > 1e-12 else raw_sig

    return (
        mfcc_mean.astype(float).tolist(),
        mfcc_std.astype(float).tolist(),
        delta_mean.astype(float).tolist(),
        timbral_sig.astype(float).tolist(),
    )


def _classify_cadence(rate: float, burst_count: int, active_sec: float) -> str:
    if active_sec < config.MIN_ACTIVE_SPEECH_SEC:
        return "Insufficient Speech"
    if burst_count <= 1 and active_sec < 0.8:
        return "Single Short Utterance"
    if rate < 2.2:
        return "Slow / Deliberate"
    if rate < 4.0:
        return "Moderate / Conversational"
    return "Fast / Rapid"


def _classify_rhythm(
    speech_pct: float,
    burst_durs: list[float],
    pause_durs: list[float],
) -> str:
    if speech_pct < 12.0 or not burst_durs:
        return "Sparse / Mostly Silent"
    if not pause_durs:
        return "Continuous Flow"
    burst_cv = float(np.std(burst_durs) / max(np.mean(burst_durs), 1e-4))
    pause_cv = float(np.std(pause_durs) / max(np.mean(pause_durs), 1e-4))
    if burst_cv < 0.45 and pause_cv < 0.45:
        return "Steady / Regular Cadence"
    return "Varied / Phrased Cadence"


def analyze_voice_pattern(
    audio: AudioData,
    loudness: LoudnessResult,
    pitch: PitchResult,
    frequency: FrequencyResult,
) -> VoicePatternResult:
    """Identifies speaking rhythm, cadence, vocal perturbations, and MFCC voiceprint."""
    if loudness.is_silent or len(audio.speech_mask) == 0:
        n_mfcc = config.N_MFCC
        return VoicePatternResult(
            has_pattern=False,
            pattern_summary="No detectable speech pattern (signal silent).",
            cadence_label="None",
            rhythm_label="Silent",
            total_duration_sec=audio.duration_sec,
            active_speech_sec=0.0,
            silence_sec=audio.duration_sec,
            speech_activity_pct=0.0,
            speech_burst_count=0,
            pause_count=0,
            mean_burst_duration_sec=0.0,
            mean_pause_duration_sec=0.0,
            cadence_bursts_per_sec=0.0,
            jitter_pct=0.0,
            shimmer_pct=0.0,
            mfcc_mean=[0.0] * n_mfcc,
            mfcc_std=[0.0] * n_mfcc,
            delta_mfcc_mean=[0.0] * n_mfcc,
            timbral_signature=[0.0] * (n_mfcc * 2 + (n_mfcc - 1)),
        )

    # Smooth micro-gaps (< 60 ms) and tiny noise blips (< 40 ms) in VAD mask
    gap_frames = max(1, int(round(0.06 / config.HOP_DURATION_SEC)))
    blip_frames = max(1, int(round(0.04 / config.HOP_DURATION_SEC)))
    smoothed = binary_closing(audio.speech_mask, structure=np.ones(gap_frames, dtype=bool))
    smoothed = binary_opening(smoothed, structure=np.ones(blip_frames, dtype=bool))
    if not np.any(smoothed):
        smoothed = audio.speech_mask

    active_sec = float(np.sum(smoothed) * config.HOP_DURATION_SEC)
    total_sec = max(audio.duration_sec, active_sec)
    silence_sec = max(0.0, total_sec - active_sec)
    speech_pct = float(active_sec / max(total_sec, 1e-6) * 100.0)

    burst_durs = _extract_segments(smoothed, config.HOP_DURATION_SEC, config.MIN_BURST_DURATION_SEC, True)
    # Only count pauses between/around speech (trim leading/trailing mask silence if speech starts/ends mid-clip)
    active_indices = np.where(smoothed)[0]
    inner_mask = smoothed[active_indices[0] : active_indices[-1] + 1] if len(active_indices) > 0 else smoothed
    pause_durs = _extract_segments(inner_mask, config.HOP_DURATION_SEC, config.MIN_PAUSE_DURATION_SEC, False)

    cadence_rate = _compute_cadence_rate(audio, smoothed)
    cadence_label = _classify_cadence(cadence_rate, len(burst_durs), active_sec)
    rhythm_label = _classify_rhythm(speech_pct, burst_durs, pause_durs)
    jitter_pct, shimmer_pct = _compute_jitter_and_shimmer(audio, pitch)
    mfcc_mean, mfcc_std, delta_mean, timbral_sig = _compute_mfcc_features(audio)

    tone_desc = "harmonic/tonal" if frequency.spectral_flatness < 0.15 else "breathy/textured"
    summary = (
        f"{rhythm_label} ({cadence_label.lower()}), "
        f"{pitch.intonation_label.lower() if pitch.has_pitch else 'unpitched'} pitch, "
        f"{tone_desc} {frequency.frequency_profile.split('(')[0].strip().lower()} timbre."
    )

    return VoicePatternResult(
        has_pattern=True,
        pattern_summary=summary,
        cadence_label=cadence_label,
        rhythm_label=rhythm_label,
        total_duration_sec=total_sec,
        active_speech_sec=active_sec,
        silence_sec=silence_sec,
        speech_activity_pct=speech_pct,
        speech_burst_count=len(burst_durs),
        pause_count=len(pause_durs),
        mean_burst_duration_sec=float(np.mean(burst_durs)) if burst_durs else 0.0,
        mean_pause_duration_sec=float(np.mean(pause_durs)) if pause_durs else 0.0,
        cadence_bursts_per_sec=cadence_rate,
        jitter_pct=jitter_pct,
        shimmer_pct=shimmer_pct,
        mfcc_mean=mfcc_mean,
        mfcc_std=mfcc_std,
        delta_mfcc_mean=delta_mean,
        timbral_signature=timbral_sig,
    )


def compare_voice_patterns(result_a: dict, result_b: dict) -> dict:
    """
    Compares two full analysis dictionaries across loudness, pitch, frequency,
    and acoustic MFCC voice pattern similarity (0-100%).
    """
    pat_a = result_a.get("voice_pattern", result_a)
    pat_b = result_b.get("voice_pattern", result_b)

    vec_a = np.asarray(pat_a.get("timbral_signature", []), dtype=np.float64)
    vec_b = np.asarray(pat_b.get("timbral_signature", []), dtype=np.float64)

    if len(vec_a) == 0 or len(vec_a) != len(vec_b) or np.linalg.norm(vec_a) == 0 or np.linalg.norm(vec_b) == 0:
        timbral_sim = 0.0
    else:
        cos = float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))
        timbral_sim = float(np.clip(cos, 0.0, 1.0) * 100.0)

    pitch_a = result_a.get("pitch", {}).get("median_pitch_hz", 0.0)
    pitch_b = result_b.get("pitch", {}).get("median_pitch_hz", 0.0)
    if pitch_a > 0 and pitch_b > 0:
        semitone_diff = abs(12.0 * np.log2(pitch_a / pitch_b))
        pitch_sim = float(np.clip(100.0 * np.exp(-0.18 * semitone_diff), 0.0, 100.0))
    else:
        semitone_diff = None
        pitch_sim = 0.0

    cent_a = result_a.get("frequency", {}).get("spectral_centroid_hz", 0.0)
    cent_b = result_b.get("frequency", {}).get("spectral_centroid_hz", 0.0)
    if cent_a > 0 and cent_b > 0:
        cent_ratio = min(cent_a, cent_b) / max(cent_a, cent_b)
        freq_sim = float(cent_ratio * 100.0)
    else:
        freq_sim = 0.0

    db_a = result_a.get("loudness", {}).get("active_dbfs", -100.0)
    db_b = result_b.get("loudness", {}).get("active_dbfs", -100.0)
    loudness_diff_db = abs(db_a - db_b)

    overall_pattern_sim = float(0.60 * timbral_sim + 0.25 * pitch_sim + 0.15 * freq_sim)

    if overall_pattern_sim >= 85.0:
        verdict = "Very Similar Voice Pattern"
    elif overall_pattern_sim >= 70.0:
        verdict = "Moderately Similar Voice Pattern"
    else:
        verdict = "Different Voice Pattern"

    return {
        "overall_pattern_similarity_pct": round(overall_pattern_sim, 1),
        "verdict": verdict,
        "timbral_mfcc_similarity_pct": round(timbral_sim, 1),
        "pitch_similarity_pct": round(pitch_sim, 1),
        "frequency_similarity_pct": round(freq_sim, 1),
        "pitch_difference_semitones": round(semitone_diff, 2) if semitone_diff is not None else None,
        "loudness_difference_db": round(loudness_diff_db, 2),
    }


def save_pattern_profile(result: dict, filepath: str) -> None:
    """Saves an analyzed voice pattern dict to JSON for later comparison."""
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)


def load_pattern_profile(filepath: str) -> dict:
    """Loads a saved voice pattern JSON file."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)
