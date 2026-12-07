"""Automated verification suite for voice_analyzer components."""

import os
import tempfile
import unittest
import wave
import numpy as np

from voice_analyzer import (
    VoiceAnalyzer,
    compare_voice_patterns,
    format_report,
    load_pattern_profile,
    save_analysis_plot,
    save_pattern_profile,
)


def _make_harmonic_tone(
    f0: float,
    duration_sec: float = 1.5,
    sr: int = 16000,
    amp: float = 0.2,
    harmonics: tuple[float, ...] = (1.0, 0.5, 0.25),
) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    sig = np.zeros_like(t)
    for idx, weight in enumerate(harmonics, start=1):
        sig += weight * np.sin(2.0 * np.pi * (f0 * idx) * t)
    peak = float(np.max(np.abs(sig)))
    if peak > 0:
        sig = sig / peak * amp
    return sig.astype(np.float32)


def _write_16bit_wav(path: str, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _write_24bit_stereo_wav(path: str, samples: np.ndarray, sr: int = 44100) -> None:
    scaled = np.clip(samples, -1.0, 0.9999)
    int32 = (scaled * 8388607.0).astype(np.int32)
    stereo = np.column_stack([int32, int32]).reshape(-1)
    raw_bytes = stereo.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(raw_bytes)


class TestVoiceAnalyzer(unittest.TestCase):
    def setUp(self):
        self.analyzer = VoiceAnalyzer()

    def test_silence_detection(self):
        silence = np.zeros(16000, dtype=np.float32)
        res = self.analyzer.analyze_array(silence, 16000)
        self.assertTrue(res.loudness.is_silent)
        self.assertEqual(res.loudness.loudness_label, "Silent")
        self.assertEqual(res.loudness.loudness_score, 0.0)
        self.assertFalse(res.pitch.has_pitch)
        self.assertFalse(res.frequency.has_signal)
        self.assertFalse(res.voice_pattern.has_pattern)

    def test_loudness_calibration(self):
        # 0.25 amplitude sine wave -> RMS ~ 0.1768 -> ~ -15.05 dBFS -> "Loud"
        loud_sig = _make_harmonic_tone(180.0, duration_sec=1.0, amp=0.25, harmonics=(1.0,))
        res_loud = self.analyzer.analyze_array(loud_sig, 16000)
        self.assertFalse(res_loud.loudness.is_silent)
        self.assertAlmostEqual(res_loud.loudness.active_dbfs, -15.05, delta=0.8)
        self.assertEqual(res_loud.loudness.loudness_label, "Loud")

        # 0.005 amplitude sine wave -> RMS ~ 0.0035 -> ~ -49.0 dBFS -> "Very Quiet (Whisper)"
        quiet_sig = _make_harmonic_tone(180.0, duration_sec=1.0, amp=0.005, harmonics=(1.0,))
        res_quiet = self.analyzer.analyze_array(quiet_sig, 16000)
        self.assertFalse(res_quiet.loudness.is_silent)
        self.assertAlmostEqual(res_quiet.loudness.active_dbfs, -49.0, delta=0.8)
        self.assertEqual(res_quiet.loudness.loudness_label, "Very Quiet (Whisper)")

    def test_pitch_accuracy_and_trend(self):
        low_tone = _make_harmonic_tone(130.0, duration_sec=1.5, amp=0.15)
        res_low = self.analyzer.analyze_array(low_tone, 16000)
        self.assertTrue(res_low.pitch.has_pitch)
        self.assertAlmostEqual(res_low.pitch.median_pitch_hz, 130.0, delta=1.5)
        self.assertIn("Medium-Low", res_low.pitch.pitch_level)

        high_tone = _make_harmonic_tone(245.0, duration_sec=1.5, amp=0.15)
        res_high = self.analyzer.analyze_array(high_tone, 16000)
        self.assertTrue(res_high.pitch.has_pitch)
        self.assertAlmostEqual(res_high.pitch.median_pitch_hz, 245.0, delta=2.0)
        self.assertIn("Medium-High", res_high.pitch.pitch_level)

        # Rising pitch chirp: 120 Hz -> 220 Hz over 1.5s
        sr = 16000
        t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
        inst_freq = np.linspace(120.0, 220.0, len(t))
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
        chirp = 0.2 * (np.sin(phase) + 0.4 * np.sin(2.0 * phase)).astype(np.float32)
        res_chirp = self.analyzer.analyze_array(chirp, sr)
        self.assertTrue(res_chirp.pitch.has_pitch)
        self.assertEqual(res_chirp.pitch.pitch_trend, "Rising")

    def test_unvoiced_white_noise(self):
        rng = np.random.default_rng(42)
        noise = (0.05 * rng.standard_normal(16000)).astype(np.float32)
        res = self.analyzer.analyze_array(noise, 16000)
        self.assertFalse(res.pitch.has_pitch)
        self.assertTrue(res.frequency.has_signal)
        self.assertGreater(res.frequency.spectral_flatness, 0.45)

    def test_frequency_and_bandwidth_detection(self):
        tone_440 = _make_harmonic_tone(440.0, duration_sec=1.2, sr=44100, amp=0.18, harmonics=(1.0, 0.2))
        res_nb = self.analyzer.analyze_array(tone_440, 44100)
        self.assertTrue(res_nb.frequency.has_signal)
        self.assertAlmostEqual(res_nb.frequency.dominant_freq_hz, 440.0, delta=16.0)
        self.assertLess(res_nb.frequency.spectral_flatness, 0.05)
        self.assertIn("Narrowband", res_nb.frequency.bandwidth_type)

        # Add broadband high-frequency breath/fricative component above 7.5 kHz
        rng = np.random.default_rng(7)
        t = np.linspace(0.0, 1.2, int(1.2 * 44100), endpoint=False)
        bright = tone_440 + (0.04 * np.sin(2.0 * np.pi * 8500.0 * t)).astype(np.float32)
        bright += (0.005 * rng.standard_normal(len(t))).astype(np.float32)
        res_fb = self.analyzer.analyze_array(bright, 44100)
        self.assertIsNotNone(res_fb.frequency.high_freq_ratio_gt_7500hz)
        self.assertGreater(res_fb.frequency.high_freq_ratio_gt_7500hz, 0.002)
        self.assertEqual(res_fb.frequency.bandwidth_type, "Full-Band Natural Voice")

    def test_voice_pattern_bursts_and_comparison(self):
        sr = 16000
        burst = _make_harmonic_tone(145.0, duration_sec=0.45, sr=sr, amp=0.2, harmonics=(1.0, 0.6, 0.4, 0.2))
        pause = np.zeros(int(0.30 * sr), dtype=np.float32)
        pulsed = np.concatenate([pause, burst, pause, burst, pause, burst, pause])

        res_a = self.analyzer.analyze_array(pulsed, sr)
        self.assertTrue(res_a.voice_pattern.has_pattern)
        self.assertEqual(res_a.voice_pattern.speech_burst_count, 3)
        self.assertEqual(res_a.voice_pattern.pause_count, 2)

        # Same voice pattern recorded softer (1/3 amplitude) should still strongly match
        res_softer = self.analyzer.analyze_array(pulsed * 0.33, sr)
        same_comp = compare_voice_patterns(res_a.to_dict(), res_softer.to_dict())
        self.assertGreater(same_comp["overall_pattern_similarity_pct"], 88.0)

        # Different pitch + different harmonic timbre should score lower
        bright_other = _make_harmonic_tone(275.0, duration_sec=1.5, sr=sr, amp=0.2, harmonics=(0.3, 0.5, 1.0, 0.9, 0.7))
        res_other = self.analyzer.analyze_array(bright_other, sr)
        diff_comp = compare_voice_patterns(res_a.to_dict(), res_other.to_dict())
        self.assertLess(
            diff_comp["overall_pattern_similarity_pct"],
            same_comp["overall_pattern_similarity_pct"],
        )

    def test_wav_io_24bit_profile_and_plot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            wav16 = os.path.join(tmpdir, "tone16.wav")
            wav24 = os.path.join(tmpdir, "tone24_stereo.wav")
            plot_path = os.path.join(tmpdir, "diag.png")
            profile_path = os.path.join(tmpdir, "profile.json")

            sig16 = _make_harmonic_tone(160.0, duration_sec=1.0, sr=16000, amp=0.15)
            _write_16bit_wav(wav16, sig16, 16000)

            sig24 = _make_harmonic_tone(160.0, duration_sec=1.0, sr=44100, amp=0.15)
            _write_24bit_stereo_wav(wav24, sig24, 44100)

            res16 = self.analyzer.analyze_file(wav16)
            res24 = self.analyzer.analyze_file(wav24)
            self.assertAlmostEqual(res16.pitch.median_pitch_hz, 160.0, delta=1.5)
            self.assertAlmostEqual(res24.pitch.median_pitch_hz, 160.0, delta=1.5)
            self.assertIn("VOICE ANALYSIS REPORT", format_report(res24))

            save_pattern_profile(res16.to_dict(), profile_path)
            loaded = load_pattern_profile(profile_path)
            self.assertEqual(loaded["pitch"]["median_pitch_hz"], res16.to_dict()["pitch"]["median_pitch_hz"])

            saved_png = save_analysis_plot(res24, plot_path)
            self.assertTrue(os.path.exists(saved_png))
            self.assertGreater(os.path.getsize(saved_png), 5000)


if __name__ == "__main__":
    unittest.main()
