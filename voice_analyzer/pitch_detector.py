"""Voice pitch (Fundamental Frequency F0) estimation via pure-NumPy YIN."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import medfilt

from . import config
from .audio_input import AudioData, frame_signal


@dataclass
class PitchResult:
    """Fundamental frequency (F0) statistics, contour trend, and register labels."""

    has_pitch: bool
    pitch_level: str
    intonation_label: str
    pitch_trend: str
    mean_pitch_hz: float
    median_pitch_hz: float
    min_pitch_hz: float
    max_pitch_hz: float
    pitch_range_hz: float
    pitch_range_semitones: float
    pitch_std_hz: float
    pitch_std_semitones: float
    pitch_iqr_hz: float
    voiced_frame_count: int
    active_frame_count: int
    voiced_ratio: float
    pitch_clarity: float        # 0.0 to 1.0 (1 - mean aperiodicity)
    frame_times: np.ndarray     # Pitch frame timestamps (s)
    f0_contour_hz: np.ndarray   # Frame-level F0 (0.0 for unvoiced frames)

    def to_dict(self, include_contour: bool = False) -> dict:
        data = {
            "has_pitch": self.has_pitch,
            "pitch_level": self.pitch_level,
            "intonation_label": self.intonation_label,
            "pitch_trend": self.pitch_trend,
            "mean_pitch_hz": round(self.mean_pitch_hz, 2),
            "median_pitch_hz": round(self.median_pitch_hz, 2),
            "min_pitch_hz": round(self.min_pitch_hz, 2),
            "max_pitch_hz": round(self.max_pitch_hz, 2),
            "pitch_range_hz": round(self.pitch_range_hz, 2),
            "pitch_range_semitones": round(self.pitch_range_semitones, 2),
            "pitch_std_hz": round(self.pitch_std_hz, 2),
            "pitch_std_semitones": round(self.pitch_std_semitones, 2),
            "pitch_iqr_hz": round(self.pitch_iqr_hz, 2),
            "voiced_frame_count": self.voiced_frame_count,
            "active_frame_count": self.active_frame_count,
            "voiced_ratio": round(self.voiced_ratio, 3),
            "pitch_clarity": round(self.pitch_clarity, 3),
        }
        if include_contour:
            data["frame_times"] = [round(float(t), 4) for t in self.frame_times]
            data["f0_contour_hz"] = [round(float(f), 2) for f in self.f0_contour_hz]
        return data


def _yin_frame_pitch(
    frame: np.ndarray,
    sample_rate: int,
    fmin: float = config.PITCH_FMIN_HZ,
    fmax: float = config.PITCH_FMAX_HZ,
    threshold: float = config.YIN_THRESHOLD,
    fallback_aperiodicity: float = config.YIN_FALLBACK_APERIODICITY,
) -> tuple[float, float]:
    """
    Estimates frame F0 (Hz) and aperiodicity using the YIN algorithm with
    FFT-accelerated difference function and parabolic lag interpolation.
    Returns (0.0, aperiodicity) for unvoiced frames.
    """
    n_samples = len(frame)
    tau_min = max(2, int(sample_rate / fmax))
    tau_max = min(n_samples // 2, int(sample_rate / fmin))
    if tau_max <= tau_min + 2:
        return 0.0, 1.0

    centered = frame - float(np.mean(frame))
    energy = float(np.sum(centered ** 2))
    if energy < 1e-10:
        return 0.0, 1.0

    window_len = n_samples - tau_max
    if window_len < tau_min:
        return 0.0, 1.0

    nfft = 1 << (2 * n_samples - 1).bit_length()
    spec_short = np.fft.rfft(centered[:window_len], n=nfft)
    spec_full = np.fft.rfft(centered, n=nfft)
    cross = np.fft.irfft(spec_full * np.conj(spec_short), n=nfft)[: tau_max + 1]

    sq_cumsum = np.concatenate(([0.0], np.cumsum(centered.astype(np.float64) ** 2)))
    s1 = sq_cumsum[window_len]
    s2 = sq_cumsum[window_len : window_len + tau_max + 1] - sq_cumsum[: tau_max + 1]

    diff = np.maximum(0.0, s1 + s2 - 2.0 * cross)
    diff[0] = 0.0

    # Cumulative Mean Normalized Difference Function (CMNDF)
    taus = np.arange(1, tau_max + 1, dtype=np.float64)
    running_sum = np.cumsum(diff[1:])
    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    valid = running_sum > 1e-12
    cmndf[1:][valid] = diff[1:][valid] * taus[valid] / running_sum[valid]

    # Step 4: Absolute threshold search for first dip below threshold
    best_tau = -1
    tau = tau_min
    while tau <= tau_max:
        if cmndf[tau] < threshold:
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            best_tau = tau
            break
        tau += 1

    if best_tau == -1:
        local_idx = int(np.argmin(cmndf[tau_min : tau_max + 1]))
        best_tau = tau_min + local_idx
        if cmndf[best_tau] > fallback_aperiodicity:
            return 0.0, float(cmndf[best_tau])

    aperiodicity = float(cmndf[best_tau])

    # Step 5: Parabolic interpolation for sub-sample lag accuracy
    if 1 <= best_tau < tau_max:
        y0, y1, y2 = cmndf[best_tau - 1], cmndf[best_tau], cmndf[best_tau + 1]
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            shift = np.clip((y0 - y2) / denom, -0.5, 0.5)
            refined_tau = float(best_tau + shift)
        else:
            refined_tau = float(best_tau)
    else:
        refined_tau = float(best_tau)

    f0_hz = float(sample_rate / refined_tau)
    if not (fmin <= f0_hz <= fmax):
        return 0.0, 1.0
    return f0_hz, aperiodicity


def _map_active_mask(audio: AudioData, pitch_times: np.ndarray) -> np.ndarray:
    """Maps VAD speech_mask timestamps onto pitch frame timestamps."""
    if len(audio.frame_times) == 0 or len(audio.speech_mask) == 0:
        return np.zeros(len(pitch_times), dtype=bool)
    idx = np.searchsorted(audio.frame_times, pitch_times, side="left")
    idx = np.clip(idx, 0, len(audio.speech_mask) - 1)
    return audio.speech_mask[idx]


def _smooth_contiguous_voiced(contour: np.ndarray) -> np.ndarray:
    """Applies a 3-point median filter within contiguous voiced islands to remove single-frame glitches."""
    smoothed = contour.copy()
    n = len(smoothed)
    i = 0
    while i < n:
        if smoothed[i] <= 0.0:
            i += 1
            continue
        j = i
        while j < n and smoothed[j] > 0.0:
            j += 1
        if j - i >= 3:
            smoothed[i:j] = medfilt(smoothed[i:j], kernel_size=3)
        i = j
    return smoothed


def _classify_pitch_level(median_hz: float, has_pitch: bool) -> str:
    if not has_pitch:
        return "Unvoiced / None Detected"
    for upper_hz, label in config.PITCH_REGISTER_BANDS_HZ:
        if median_hz < upper_hz:
            return label
    return config.PITCH_REGISTER_BANDS_HZ[-1][1]


def _classify_intonation(std_semitones: float, has_pitch: bool) -> str:
    if not has_pitch:
        return "Not Applicable"
    if std_semitones < 0.7:
        return "Monotone / Flat"
    if std_semitones < 1.6:
        return "Steady / Controlled"
    if std_semitones < 3.0:
        return "Moderately Expressive"
    return "Dynamic / Expressive"


def _classify_trend(voiced_times: np.ndarray, voiced_f0: np.ndarray, std_st: float) -> str:
    if len(voiced_f0) < 4 or (voiced_times[-1] - voiced_times[0]) < 0.15:
        return "Insufficient Duration"
    ref = float(np.median(voiced_f0))
    semitones = 12.0 * np.log2(np.maximum(voiced_f0, 1e-6) / max(ref, 1e-6))
    slope_st_per_sec = float(np.polyfit(voiced_times, semitones, 1)[0])
    if slope_st_per_sec > 1.5:
        return "Rising"
    if slope_st_per_sec < -1.5:
        return "Falling"
    if std_st >= 2.0:
        return "Varied / Contoured"
    return "Steady / Level"


def analyze_pitch(audio: AudioData) -> PitchResult:
    """Extracts F0 pitch contour, register, and intonation metrics from AudioData."""
    sr = audio.sample_rate
    frame_len = max(64, int(round(config.PITCH_FRAME_DURATION_SEC * sr)))
    hop_len = max(16, int(round(config.PITCH_HOP_DURATION_SEC * sr)))
    frames = frame_signal(audio.samples, frame_len, hop_len)

    if len(frames) == 0 or not np.any(audio.speech_mask):
        empty = np.array([], dtype=np.float32)
        return PitchResult(
            has_pitch=False,
            pitch_level="Unvoiced / None Detected",
            intonation_label="Not Applicable",
            pitch_trend="Not Applicable",
            mean_pitch_hz=0.0,
            median_pitch_hz=0.0,
            min_pitch_hz=0.0,
            max_pitch_hz=0.0,
            pitch_range_hz=0.0,
            pitch_range_semitones=0.0,
            pitch_std_hz=0.0,
            pitch_std_semitones=0.0,
            pitch_iqr_hz=0.0,
            voiced_frame_count=0,
            active_frame_count=0,
            voiced_ratio=0.0,
            pitch_clarity=0.0,
            frame_times=empty,
            f0_contour_hz=empty,
        )

    pitch_times = (np.arange(len(frames)) * hop_len + frame_len / 2.0) / float(sr)
    active_mask = _map_active_mask(audio, pitch_times)

    contour = np.zeros(len(frames), dtype=np.float32)
    aperiodicities = []

    for idx in np.where(active_mask)[0]:
        f0, aper = _yin_frame_pitch(frames[idx], sr)
        if f0 > 0.0:
            contour[idx] = f0
            aperiodicities.append(aper)

    contour = _smooth_contiguous_voiced(contour)
    voiced_idx = np.where(contour > 0.0)[0]
    active_count = int(np.sum(active_mask))
    voiced_count = int(len(voiced_idx))

    if voiced_count < 3:
        return PitchResult(
            has_pitch=False,
            pitch_level="Unvoiced / None Detected",
            intonation_label="Not Applicable",
            pitch_trend="Not Applicable",
            mean_pitch_hz=0.0,
            median_pitch_hz=0.0,
            min_pitch_hz=0.0,
            max_pitch_hz=0.0,
            pitch_range_hz=0.0,
            pitch_range_semitones=0.0,
            pitch_std_hz=0.0,
            pitch_std_semitones=0.0,
            pitch_iqr_hz=0.0,
            voiced_frame_count=voiced_count,
            active_frame_count=active_count,
            voiced_ratio=float(voiced_count / max(active_count, 1)),
            pitch_clarity=0.0,
            frame_times=pitch_times,
            f0_contour_hz=contour,
        )

    voiced_f0 = contour[voiced_idx].astype(np.float64)
    voiced_t = pitch_times[voiced_idx].astype(np.float64)

    mean_hz = float(np.mean(voiced_f0))
    median_hz = float(np.median(voiced_f0))
    p5_hz, p25_hz, p75_hz, p95_hz = np.percentile(voiced_f0, [5, 25, 75, 95])
    min_hz = float(p5_hz)
    max_hz = float(p95_hz)
    range_hz = float(max(0.0, max_hz - min_hz))
    range_st = float(12.0 * np.log2(max_hz / max(min_hz, 1e-6))) if min_hz > 0 else 0.0

    std_hz = float(np.std(voiced_f0))
    std_st = float(np.std(12.0 * np.log2(voiced_f0 / max(median_hz, 1e-6))))
    iqr_hz = float(p75_hz - p25_hz)
    clarity = float(np.clip(1.0 - np.mean(aperiodicities), 0.0, 1.0)) if aperiodicities else 0.0

    return PitchResult(
        has_pitch=True,
        pitch_level=_classify_pitch_level(median_hz, True),
        intonation_label=_classify_intonation(std_st, True),
        pitch_trend=_classify_trend(voiced_t, voiced_f0, std_st),
        mean_pitch_hz=mean_hz,
        median_pitch_hz=median_hz,
        min_pitch_hz=min_hz,
        max_pitch_hz=max_hz,
        pitch_range_hz=range_hz,
        pitch_range_semitones=range_st,
        pitch_std_hz=std_hz,
        pitch_std_semitones=std_st,
        pitch_iqr_hz=iqr_hz,
        voiced_frame_count=voiced_count,
        active_frame_count=active_count,
        voiced_ratio=float(voiced_count / max(active_count, 1)),
        pitch_clarity=clarity,
        frame_times=pitch_times,
        f0_contour_hz=contour,
    )
