"""Voice loudness detection and amplitude dynamics analysis."""

from dataclasses import dataclass
import numpy as np

from . import config
from .audio_input import AudioData


@dataclass
class LoudnessResult:
    """Structured voice loudness metrics and qualitative classification."""

    is_silent: bool
    loudness_label: str
    loudness_score: float       # 0.0 to 100.0 normalized scale
    stability_label: str
    active_rms: float           # RMS over active speech frames
    active_dbfs: float          # Loudness in dBFS over active speech
    overall_rms: float          # RMS over full clip
    overall_dbfs: float         # Loudness in dBFS over full clip
    peak_amplitude: float       # Peak normalized amplitude [0.0, 1.0]
    peak_int16: int             # Equivalent 16-bit PCM peak [0, 32767]
    peak_dbfs: float
    dynamic_range_db: float     # P95 - P10 of active frame dBFS
    crest_factor_db: float      # Peak dBFS - Active dBFS
    loudness_std_db: float      # Frame-to-frame loudness variation in active speech

    def to_dict(self) -> dict:
        return {
            "is_silent": self.is_silent,
            "loudness_label": self.loudness_label,
            "loudness_score": round(self.loudness_score, 1),
            "stability_label": self.stability_label,
            "active_rms": round(self.active_rms, 6),
            "active_dbfs": round(self.active_dbfs, 2),
            "overall_rms": round(self.overall_rms, 6),
            "overall_dbfs": round(self.overall_dbfs, 2),
            "peak_amplitude": round(self.peak_amplitude, 5),
            "peak_int16": self.peak_int16,
            "peak_dbfs": round(self.peak_dbfs, 2),
            "dynamic_range_db": round(self.dynamic_range_db, 2),
            "crest_factor_db": round(self.crest_factor_db, 2),
            "loudness_std_db": round(self.loudness_std_db, 2),
        }


def _classify_loudness(active_dbfs: float, is_silent: bool) -> str:
    if is_silent:
        return "Silent"
    for upper_db, label in config.LOUDNESS_BANDS_DBFS:
        if active_dbfs < upper_db:
            return label
    return config.LOUDNESS_BANDS_DBFS[-1][1]


def _classify_stability(std_db: float, is_silent: bool) -> str:
    if is_silent:
        return "No Active Signal"
    if std_db < 3.0:
        return "Steady / Consistent"
    if std_db < 6.5:
        return "Moderate Variation"
    if std_db < 10.5:
        return "Dynamic / Expressive"
    return "Highly Variable / Spiking"


def _dbfs_to_score(dbfs: float, is_silent: bool) -> float:
    """Maps [-65.0 dBFS, -5.0 dBFS] linearly to [0.0, 100.0]."""
    if is_silent:
        return 0.0
    score = (dbfs - (-65.0)) / (-5.0 - (-65.0)) * 100.0
    return float(np.clip(score, 0.0, 100.0))


def analyze_loudness(audio: AudioData) -> LoudnessResult:
    """Extracts voice loudness metrics and classifications from prepared AudioData."""
    if len(audio.samples) == 0 or len(audio.frame_rms) == 0:
        return LoudnessResult(
            is_silent=True,
            loudness_label="Silent",
            loudness_score=0.0,
            stability_label="No Active Signal",
            active_rms=0.0,
            active_dbfs=-100.0,
            overall_rms=0.0,
            overall_dbfs=-100.0,
            peak_amplitude=0.0,
            peak_int16=0,
            peak_dbfs=-100.0,
            dynamic_range_db=0.0,
            crest_factor_db=0.0,
            loudness_std_db=0.0,
        )

    peak_amp = float(np.max(np.abs(audio.samples)))
    peak_int16 = int(round(peak_amp * 32767.0))
    peak_dbfs = float(20.0 * np.log10(max(peak_amp, 1e-10)))

    overall_rms = float(np.sqrt(np.mean(audio.samples ** 2)))
    overall_dbfs = float(20.0 * np.log10(max(overall_rms, 1e-10)))

    has_speech = bool(np.any(audio.speech_mask))
    is_silent = (not has_speech) or (peak_dbfs < config.VAD_ABS_SILENCE_DBFS)

    if has_speech:
        active_frame_rms = audio.frame_rms[audio.speech_mask]
        active_frame_db = audio.frame_dbfs[audio.speech_mask]
        active_rms = float(np.sqrt(np.mean(active_frame_rms ** 2)))
        active_dbfs = float(20.0 * np.log10(max(active_rms, 1e-10)))
        loudness_std_db = float(np.std(active_frame_db))
        if len(active_frame_db) >= 2:
            p95, p10 = np.percentile(active_frame_db, [95, 10])
            dynamic_range_db = float(max(0.0, p95 - p10))
        else:
            dynamic_range_db = 0.0
    else:
        active_rms = overall_rms
        active_dbfs = overall_dbfs
        loudness_std_db = 0.0
        dynamic_range_db = 0.0

    crest_factor_db = float(max(0.0, peak_dbfs - active_dbfs)) if not is_silent else 0.0

    return LoudnessResult(
        is_silent=is_silent,
        loudness_label=_classify_loudness(active_dbfs, is_silent),
        loudness_score=_dbfs_to_score(active_dbfs, is_silent),
        stability_label=_classify_stability(loudness_std_db, is_silent),
        active_rms=active_rms,
        active_dbfs=active_dbfs,
        overall_rms=overall_rms,
        overall_dbfs=overall_dbfs,
        peak_amplitude=peak_amp,
        peak_int16=peak_int16,
        peak_dbfs=peak_dbfs,
        dynamic_range_db=dynamic_range_db,
        crest_factor_db=crest_factor_db,
        loudness_std_db=loudness_std_db,
    )
