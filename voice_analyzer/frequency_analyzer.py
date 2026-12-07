"""Frequency-domain spectral profile, dominant frequencies, and bandwidth analysis."""

from dataclasses import dataclass
import numpy as np
from scipy.signal import find_peaks

from . import config
from .audio_input import AudioData, frame_signal


@dataclass
class FrequencyResult:
    """Spectral characteristics, frequency band distribution, and profile labels."""

    has_signal: bool
    frequency_profile: str
    bandwidth_type: str
    dominant_freq_hz: float
    top_frequencies_hz: list[float]
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_rolloff_85_hz: float
    spectral_rolloff_95_hz: float
    spectral_flatness: float
    zcr_mean: float
    zcr_std: float
    high_freq_ratio_gt_7500hz: float | None
    band_energy_pct: dict[str, float]
    spectrum_freqs_hz: np.ndarray     # Averaged spectrum frequency axis (for plotting)
    spectrum_db: np.ndarray           # Averaged speech magnitude spectrum in dB

    def to_dict(self) -> dict:
        return {
            "has_signal": self.has_signal,
            "frequency_profile": self.frequency_profile,
            "bandwidth_type": self.bandwidth_type,
            "dominant_freq_hz": round(self.dominant_freq_hz, 2),
            "top_frequencies_hz": [round(f, 2) for f in self.top_frequencies_hz],
            "spectral_centroid_hz": round(self.spectral_centroid_hz, 2),
            "spectral_bandwidth_hz": round(self.spectral_bandwidth_hz, 2),
            "spectral_rolloff_85_hz": round(self.spectral_rolloff_85_hz, 2),
            "spectral_rolloff_95_hz": round(self.spectral_rolloff_95_hz, 2),
            "spectral_flatness": round(self.spectral_flatness, 4),
            "zcr_mean": round(self.zcr_mean, 4),
            "zcr_std": round(self.zcr_std, 4),
            "high_freq_ratio_gt_7500hz": (
                round(self.high_freq_ratio_gt_7500hz, 5)
                if self.high_freq_ratio_gt_7500hz is not None
                else None
            ),
            "band_energy_pct": {k: round(v, 2) for k, v in self.band_energy_pct.items()},
        }


def _classify_frequency_profile(centroid_hz: float, has_signal: bool) -> str:
    if not has_signal:
        return "No Active Signal"
    if centroid_hz < 650.0:
        return "Deep / Warm (Low-Frequency Dominant)"
    if centroid_hz < 1200.0:
        return "Warm / Balanced Mid-Low"
    if centroid_hz < 2000.0:
        return "Balanced Midrange"
    if centroid_hz < 3000.0:
        return "Bright / Clear Articulation"
    return "Crisp / High-Frequency Rich"


def _classify_bandwidth(
    rolloff_95_hz: float,
    high_freq_ratio: float | None,
    native_sr: int,
    has_signal: bool,
) -> str:
    if not has_signal:
        return "No Active Signal"
    if native_sr <= 9000:
        return "Narrowband / Telephony-like (< 4 kHz)"
    if high_freq_ratio is not None:
        if high_freq_ratio >= config.HIGH_FREQ_MIN_ENERGY_RATIO:
            return "Full-Band Natural Voice"
        if rolloff_95_hz < 3200.0:
            return "Narrowband / Telephony-like (< 3.5 kHz)"
        return "Band-Limited / Playback-like (< 7.5 kHz)"
    if rolloff_95_hz < 3200.0:
        return "Narrowband / Telephony-like (< 3.5 kHz)"
    return "Full-Band Voice (up to Nyquist)"


def _extract_top_peaks(freqs: np.ndarray, power: np.ndarray, max_peaks: int = 3) -> list[float]:
    """Finds up to max_peaks dominant distinct frequency peaks spaced by >= 50 Hz."""
    if len(power) < 3 or np.max(power) <= 0:
        return []
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 15.0
    min_dist = max(1, int(round(50.0 / max(df, 1e-3))))
    peaks, props = find_peaks(power, distance=min_dist, prominence=np.max(power) * 0.05)
    if len(peaks) == 0:
        return [float(freqs[int(np.argmax(power))])]
    order = np.argsort(power[peaks])[::-1]
    return [float(freqs[peaks[i]]) for i in order[:max_peaks]]


def _native_high_freq_check(audio: AudioData) -> tuple[dict[str, float], float | None]:
    """
    Computes 6-band spectral energy percentages and >7500 Hz energy ratio
    using native sample rate audio so high-frequency content isn't truncated at 8 kHz.
    """
    sr = audio.native_sample_rate
    frame_len = max(32, int(round(config.FRAME_DURATION_SEC * sr)))
    hop_len = max(16, int(round(config.HOP_DURATION_SEC * sr)))
    frames = frame_signal(audio.native_samples, frame_len, hop_len)

    if len(frames) == 0:
        return {k: 0.0 for k in config.FREQUENCY_BANDS_HZ}, None

    # Align native frames to analysis VAD speech mask length
    n = min(len(frames), len(audio.speech_mask))
    active_frames = frames[:n][audio.speech_mask[:n]]
    if len(active_frames) == 0:
        active_frames = frames

    nfft = max(1024, 1 << (frame_len - 1).bit_length())
    window = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(active_frames * window[np.newaxis, :], n=nfft, axis=1))
    power = spec ** 2
    mean_power = np.mean(power, axis=0)
    mean_mag = np.mean(spec, axis=0)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)

    total_power = float(np.sum(mean_power))
    band_pct: dict[str, float] = {}
    for band_name, (lo, hi) in config.FREQUENCY_BANDS_HZ.items():
        mask = (freqs >= lo) & (freqs < hi)
        if total_power > 0 and np.any(mask):
            band_pct[band_name] = float(np.sum(mean_power[mask]) / total_power * 100.0)
        else:
            band_pct[band_name] = 0.0

    high_ratio: float | None = None
    if sr / 2.0 > config.HIGH_FREQ_CUTOFF_HZ + 500.0:
        total_mag = float(np.sum(mean_mag))
        hi_mask = freqs > config.HIGH_FREQ_CUTOFF_HZ
        if total_mag > 0 and np.any(hi_mask):
            high_ratio = float(np.sum(mean_mag[hi_mask]) / total_mag)
        else:
            high_ratio = 0.0

    return band_pct, high_ratio


def analyze_frequency(audio: AudioData) -> FrequencyResult:
    """Extracts dominant frequency, spectral shape, ZCR, and band distribution."""
    empty_bands = {k: 0.0 for k in config.FREQUENCY_BANDS_HZ}
    empty_arr = np.array([], dtype=np.float32)

    if len(audio.samples) == 0 or not np.any(audio.speech_mask):
        return FrequencyResult(
            has_signal=False,
            frequency_profile="No Active Signal",
            bandwidth_type="No Active Signal",
            dominant_freq_hz=0.0,
            top_frequencies_hz=[],
            spectral_centroid_hz=0.0,
            spectral_bandwidth_hz=0.0,
            spectral_rolloff_85_hz=0.0,
            spectral_rolloff_95_hz=0.0,
            spectral_flatness=0.0,
            zcr_mean=0.0,
            zcr_std=0.0,
            high_freq_ratio_gt_7500hz=None,
            band_energy_pct=empty_bands,
            spectrum_freqs_hz=empty_arr,
            spectrum_db=empty_arr,
        )

    sr = audio.sample_rate
    frame_len = max(32, int(round(config.FRAME_DURATION_SEC * sr)))
    hop_len = max(16, int(round(config.HOP_DURATION_SEC * sr)))
    frames = frame_signal(audio.samples, frame_len, hop_len)

    n = min(len(frames), len(audio.speech_mask))
    active_frames = frames[:n][audio.speech_mask[:n]]

    # Zero-crossing rate across active frames
    signs = np.signbit(active_frames)
    zcr_per_frame = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    zcr_mean = float(np.mean(zcr_per_frame))
    zcr_std = float(np.std(zcr_per_frame))

    # STFT magnitude & power on active speech frames
    nfft = max(1024, 1 << (frame_len - 1).bit_length())
    window = np.hanning(frame_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(active_frames * window[np.newaxis, :], n=nfft, axis=1))
    power = mag ** 2
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)

    mag_sum = np.sum(mag, axis=1, keepdims=True)
    valid_rows = (mag_sum[:, 0] > 1e-9)
    mag_v = mag[valid_rows]
    power_v = power[valid_rows]

    if len(mag_v) == 0:
        return FrequencyResult(
            has_signal=False,
            frequency_profile="No Active Signal",
            bandwidth_type="No Active Signal",
            dominant_freq_hz=0.0,
            top_frequencies_hz=[],
            spectral_centroid_hz=0.0,
            spectral_bandwidth_hz=0.0,
            spectral_rolloff_85_hz=0.0,
            spectral_rolloff_95_hz=0.0,
            spectral_flatness=0.0,
            zcr_mean=zcr_mean,
            zcr_std=zcr_std,
            high_freq_ratio_gt_7500hz=None,
            band_energy_pct=empty_bands,
            spectrum_freqs_hz=freqs.astype(np.float32),
            spectrum_db=np.full_like(freqs, -100.0, dtype=np.float32),
        )

    # Frame-level spectral centroid & bandwidth
    norm_mag = mag_v / np.sum(mag_v, axis=1, keepdims=True)
    centroids = np.sum(norm_mag * freqs[np.newaxis, :], axis=1)
    bandwidths = np.sqrt(np.sum(norm_mag * (freqs[np.newaxis, :] - centroids[:, np.newaxis]) ** 2, axis=1))

    # Spectral rolloff (85% and 95% cumulative magnitude, matching standard audio convention)
    cum_mag = np.cumsum(mag_v, axis=1)
    tot_mag = cum_mag[:, -1:]
    rolloff_85 = freqs[np.argmax(cum_mag >= 0.85 * tot_mag, axis=1)]
    rolloff_95 = freqs[np.argmax(cum_mag >= 0.95 * tot_mag, axis=1)]

    # Spectral flatness: geometric mean / arithmetic mean of power spectrum
    eps = 1e-12
    geom_mean = np.exp(np.mean(np.log(power_v + eps), axis=1))
    arith_mean = np.mean(power_v + eps, axis=1)
    flatness = geom_mean / arith_mean

    # Average speech power spectrum
    mean_power_spec = np.mean(power_v, axis=0)
    spectrum_db = 10.0 * np.log10(np.maximum(mean_power_spec, 1e-14))
    top_peaks = _extract_top_peaks(freqs, mean_power_spec, max_peaks=3)
    dominant_freq = top_peaks[0] if top_peaks else float(freqs[int(np.argmax(mean_power_spec))])

    centroid_hz = float(np.mean(centroids))
    rolloff_95_hz = float(np.mean(rolloff_95))

    band_pct, high_freq_ratio = _native_high_freq_check(audio)

    return FrequencyResult(
        has_signal=True,
        frequency_profile=_classify_frequency_profile(centroid_hz, True),
        bandwidth_type=_classify_bandwidth(
            rolloff_95_hz, high_freq_ratio, audio.native_sample_rate, True
        ),
        dominant_freq_hz=dominant_freq,
        top_frequencies_hz=top_peaks,
        spectral_centroid_hz=centroid_hz,
        spectral_bandwidth_hz=float(np.mean(bandwidths)),
        spectral_rolloff_85_hz=float(np.mean(rolloff_85)),
        spectral_rolloff_95_hz=rolloff_95_hz,
        spectral_flatness=float(np.mean(flatness)),
        zcr_mean=zcr_mean,
        zcr_std=zcr_std,
        high_freq_ratio_gt_7500hz=high_freq_ratio,
        band_energy_pct=band_pct,
        spectrum_freqs_hz=freqs.astype(np.float32),
        spectrum_db=spectrum_db.astype(np.float32),
    )
