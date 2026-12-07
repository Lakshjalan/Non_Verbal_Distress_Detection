"""Unified VoiceAnalyzer pipeline combining loudness, pitch, frequency, and voice pattern."""

from dataclasses import dataclass
import os
import numpy as np

from . import config
from .audio_input import AudioData, load_audio_file, prepare_audio, record_microphone
from .frequency_analyzer import FrequencyResult, analyze_frequency
from .loudness_detector import LoudnessResult, analyze_loudness
from .pitch_detector import PitchResult, analyze_pitch
from .voice_pattern import VoicePatternResult, analyze_voice_pattern, compare_voice_patterns


@dataclass
class VoiceAnalysisResult:
    """Complete analysis output across loudness, pitch, frequency, and voice pattern."""

    audio: AudioData
    loudness: LoudnessResult
    pitch: PitchResult
    frequency: FrequencyResult
    voice_pattern: VoicePatternResult

    def to_dict(self, include_contours: bool = False, include_vectors: bool = True) -> dict:
        return {
            "metadata": {
                "source_path": self.audio.source_path,
                "duration_sec": round(self.audio.duration_sec, 3),
                "native_sample_rate_hz": self.audio.native_sample_rate,
                "analysis_sample_rate_hz": self.audio.sample_rate,
                "noise_floor_dbfs": round(self.audio.noise_floor_dbfs, 2),
            },
            "summary": {
                "loudness": self.loudness.loudness_label,
                "pitch": (
                    f"{self.pitch.median_pitch_hz:.1f} Hz ({self.pitch.pitch_level})"
                    if self.pitch.has_pitch
                    else self.pitch.pitch_level
                ),
                "frequency": (
                    f"Dominant {self.frequency.dominant_freq_hz:.1f} Hz | "
                    f"Centroid {self.frequency.spectral_centroid_hz:.0f} Hz ({self.frequency.frequency_profile})"
                    if self.frequency.has_signal
                    else self.frequency.frequency_profile
                ),
                "voice_pattern": self.voice_pattern.pattern_summary,
            },
            "loudness": self.loudness.to_dict(),
            "pitch": self.pitch.to_dict(include_contour=include_contours),
            "frequency": self.frequency.to_dict(),
            "voice_pattern": self.voice_pattern.to_dict(include_vectors=include_vectors),
        }


class VoiceAnalyzer:
    """High-level interface to identify voice loudness, pitch, frequency, and pattern."""

    def __init__(self, target_sample_rate: int = config.ANALYSIS_SAMPLE_RATE):
        self.target_sample_rate = target_sample_rate

    def analyze_array(
        self,
        samples: np.ndarray,
        sample_rate: int,
        source_path: str = "<array>",
    ) -> VoiceAnalysisResult:
        """Runs all four voice feature detectors on a raw numpy audio array."""
        audio = prepare_audio(
            samples,
            sample_rate=sample_rate,
            target_sr=self.target_sample_rate,
            source_path=source_path,
        )
        loudness = analyze_loudness(audio)
        pitch = analyze_pitch(audio)
        frequency = analyze_frequency(audio)
        voice_pattern = analyze_voice_pattern(audio, loudness, pitch, frequency)

        return VoiceAnalysisResult(
            audio=audio,
            loudness=loudness,
            pitch=pitch,
            frequency=frequency,
            voice_pattern=voice_pattern,
        )

    def analyze_file(self, filepath: str) -> VoiceAnalysisResult:
        """Loads an audio file and identifies loudness, pitch, frequency, and pattern."""
        samples, sr = load_audio_file(filepath)
        return self.analyze_array(samples, sr, source_path=os.path.abspath(filepath))

    def analyze_microphone(
        self,
        duration_sec: float = config.DEFAULT_RECORD_DURATION,
        sample_rate: int = config.DEFAULT_RECORD_SAMPLE_RATE,
        device_index: int | None = config.DEFAULT_AUDIO_DEVICE_INDEX,
        save_path: str | None = None,
    ) -> VoiceAnalysisResult:
        """Records from the microphone and immediately analyzes the captured voice."""
        samples, sr = record_microphone(
            duration_sec=duration_sec,
            sample_rate=sample_rate,
            device_index=device_index,
            save_path=save_path,
        )
        src = os.path.abspath(save_path) if save_path else "<microphone>"
        return self.analyze_array(samples, sr, source_path=src)

    def compare_files(self, file_a: str, file_b: str) -> dict:
        """Analyzes two audio files and compares their voice characteristics & patterns."""
        res_a = self.analyze_file(file_a)
        res_b = self.analyze_file(file_b)
        comparison = compare_voice_patterns(res_a.to_dict(), res_b.to_dict())
        return {
            "file_a": file_a,
            "file_b": file_b,
            "comparison": comparison,
            "summary_a": res_a.to_dict(include_vectors=False)["summary"],
            "summary_b": res_b.to_dict(include_vectors=False)["summary"],
        }


def analyze_voice(filepath: str) -> dict:
    """Convenience function returning a JSON-ready dict for a single audio file."""
    return VoiceAnalyzer().analyze_file(filepath).to_dict(include_vectors=False)


def format_report(result: VoiceAnalysisResult) -> str:
    """Formats a VoiceAnalysisResult into a clean, readable terminal report."""
    l = result.loudness
    p = result.pitch
    f = result.frequency
    vp = result.voice_pattern

    lines = [
        "=" * 68,
        f"  VOICE ANALYSIS REPORT : {os.path.basename(result.audio.source_path) or result.audio.source_path}",
        f"  Duration: {result.audio.duration_sec:.2f}s | Native SR: {result.audio.native_sample_rate} Hz | Noise Floor: {result.audio.noise_floor_dbfs:.1f} dBFS",
        "=" * 68,
        "",
        "[1] VOICE LOUDNESS",
        f"  Level Classification : {l.loudness_label} (Score: {l.loudness_score:.1f}/100)",
        f"  Active Speech dBFS   : {l.active_dbfs:.1f} dBFS (RMS: {l.active_rms:.5f})",
        f"  Overall Clip dBFS    : {l.overall_dbfs:.1f} dBFS (RMS: {l.overall_rms:.5f})",
        f"  Peak Amplitude       : {l.peak_dbfs:.1f} dBFS ({l.peak_amplitude:.4f} | int16={l.peak_int16})",
        f"  Dynamic Range        : {l.dynamic_range_db:.1f} dB | Crest Factor: {l.crest_factor_db:.1f} dB",
        f"  Volume Stability     : {l.stability_label} (Std: {l.loudness_std_db:.1f} dB)",
        "",
        "[2] VOICE PITCH (Fundamental Frequency F0)",
        f"  Pitch Register       : {p.pitch_level}",
    ]

    if p.has_pitch:
        lines.extend([
            f"  Median / Mean Pitch  : {p.median_pitch_hz:.1f} Hz / {p.mean_pitch_hz:.1f} Hz",
            f"  Pitch Range (P5-P95) : {p.min_pitch_hz:.1f} - {p.max_pitch_hz:.1f} Hz ({p.pitch_range_semitones:.1f} semitones)",
            f"  Intonation / Trend   : {p.intonation_label} (Std: {p.pitch_std_semitones:.2f} st) | Trend: {p.pitch_trend}",
            f"  Voiced Coverage      : {p.voiced_ratio*100:.1f}% ({p.voiced_frame_count}/{p.active_frame_count} active frames) | Clarity: {p.pitch_clarity*100:.1f}%",
        ])
    else:
        lines.append("  Pitch Metrics        : No sustained voiced pitch detected.")

    lines.extend([
        "",
        "[3] VOICE FREQUENCY (Spectral Profile)",
        f"  Spectral Profile     : {f.frequency_profile}",
        f"  Bandwidth Class      : {f.bandwidth_type}",
        f"  Dominant Frequency   : {f.dominant_freq_hz:.1f} Hz (Top peaks: {', '.join(f'{pk:.0f} Hz' for pk in f.top_frequencies_hz) or 'N/A'})",
        f"  Spectral Centroid    : {f.spectral_centroid_hz:.1f} Hz | Bandwidth: {f.spectral_bandwidth_hz:.1f} Hz",
        f"  Spectral Rolloff     : 85% @ {f.spectral_rolloff_85_hz:.0f} Hz | 95% @ {f.spectral_rolloff_95_hz:.0f} Hz",
        f"  Flatness / ZCR       : {f.spectral_flatness:.4f} | ZCR: {f.zcr_mean:.4f}",
        "  Band Energy Split    : "
        + ", ".join([
            f"<85Hz {f.band_energy_pct['sub_vocal_lt_85hz']:.1f}%",
            f"85-300Hz {f.band_energy_pct['fundamental_85_300hz']:.1f}%",
            f"300-1kHz {f.band_energy_pct['low_mid_300_1000hz']:.1f}%",
            f"1k-3kHz {f.band_energy_pct['upper_mid_1000_3000hz']:.1f}%",
            f"3k-6kHz {f.band_energy_pct['presence_3000_6000hz']:.1f}%",
            f">6kHz {f.band_energy_pct['brilliance_gt_6000hz']:.1f}%",
        ]),
        "",
        "[4] VOICE PATTERN (Cadence, Perturbation & Timbral Voiceprint)",
        f"  Pattern Summary      : {vp.pattern_summary}",
        f"  Cadence & Rhythm     : {vp.cadence_label} ({vp.cadence_bursts_per_sec:.2f} bursts/s) | {vp.rhythm_label}",
        f"  Speech vs Silence    : {vp.active_speech_sec:.2f}s active ({vp.speech_activity_pct:.1f}%) / {vp.silence_sec:.2f}s silent",
        f"  Bursts & Pauses      : {vp.speech_burst_count} bursts (avg {vp.mean_burst_duration_sec:.2f}s) | {vp.pause_count} pauses (avg {vp.mean_pause_duration_sec:.2f}s)",
        f"  Jitter / Shimmer     : {vp.jitter_pct:.2f}% / {vp.shimmer_pct:.2f}%",
        f"  MFCC Signature (1-5) : [{', '.join(f'{v:.2f}' for v in vp.mfcc_mean[:5])} ...]",
        "=" * 68,
    ])
    return "\n".join(lines)
