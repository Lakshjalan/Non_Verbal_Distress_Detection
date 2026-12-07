"""Standalone components to identify voice loudness, pitch, frequency, and voice pattern."""

from .analyzer import VoiceAnalysisResult, VoiceAnalyzer, analyze_voice, format_report
from .audio_input import AudioData, load_audio_file, prepare_audio, record_microphone
from .frequency_analyzer import FrequencyResult, analyze_frequency
from .loudness_detector import LoudnessResult, analyze_loudness
from .pitch_detector import PitchResult, analyze_pitch
from .visualizer import save_analysis_plot
from .voice_pattern import (
    VoicePatternResult,
    analyze_voice_pattern,
    compare_voice_patterns,
    load_pattern_profile,
    save_pattern_profile,
)

__all__ = [
    "AudioData",
    "FrequencyResult",
    "LoudnessResult",
    "PitchResult",
    "VoiceAnalysisResult",
    "VoiceAnalyzer",
    "VoicePatternResult",
    "analyze_frequency",
    "analyze_loudness",
    "analyze_pitch",
    "analyze_voice",
    "analyze_voice_pattern",
    "compare_voice_patterns",
    "format_report",
    "load_audio_file",
    "load_pattern_profile",
    "prepare_audio",
    "record_microphone",
    "save_analysis_plot",
    "save_pattern_profile",
]
