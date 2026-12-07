# Voice Analyzer

A self-contained, modular Python package containing all components needed to identify **just** the four core acoustic dimensions of a voice signal:

1. **Voice Loudness** (`loudness_detector.py`)
2. **Voice Pitch** (`pitch_detector.py`)
3. **Voice Frequency** (`frequency_analyzer.py`)
4. **Voice Pattern** (`voice_pattern.py`)

It is completely decoupled from speaker attendance databases, hardware sensors, or external deep-learning models, and runs out-of-the-box with only `numpy` and `scipy` (with optional extras for live microphone capture and visual charts).

---

## Folder Components

| Component | Responsibility |
|---|---|
| `config.py` | Calibrated thresholds for VAD, loudness dBFS bands, pitch range (60–450 Hz), spectral bands, and MFCC parameters. |
| `audio_input.py` | Loads `.wav` files natively (8/16/24/32-bit PCM & float; optional `soundfile`/`ffmpeg` fallback), captures live mic via `sounddevice`, removes DC/rumble, resamples to 16 kHz, and computes an adaptive Voice Activity Detection (VAD) mask. |
| `loudness_detector.py` | Extracts active-speech & overall RMS/dBFS, peak amplitude (`0–1` & `int16`), dynamic range, crest factor, volume stability, 0–100 loudness score, and human-readable loudness classification. |
| `pitch_detector.py` | Estimates fundamental frequency ($F_0$) using a pure-NumPy/SciPy YIN algorithm with parabolic interpolation, octave-glitch median smoothing, vocal register classification, intonation expressiveness (in semitones), and rising/falling contour trend. |
| `frequency_analyzer.py` | Extracts dominant frequency and top spectral peaks, spectral centroid (brightness), spectral bandwidth, 85%/95% spectral rolloff, spectral flatness, zero-crossing rate (ZCR), 6-band frequency energy distribution, and telephony/band-limited detection. |
| `voice_pattern.py` | Identifies temporal speaking pattern (speech activity %, bursts, pauses, syllable-envelope cadence rate, rhythm regularity, frame-to-frame jitter & shimmer) plus a 39-dim MFCC timbral voiceprint and pattern comparison/JSON profile helpers. |
| `analyzer.py` | Unified `VoiceAnalyzer` orchestrator, `VoiceAnalysisResult` dataclass, `analyze_voice()` helper, and formatted text reporting. |
| `visualizer.py` | Optional 4-panel diagnostic PNG plotter (`matplotlib`) for loudness envelope, pitch contour, frequency spectrum, and MFCC voice pattern. |
| `run_analysis.py` | CLI and interactive menu for analyzing single files, live mic audio, batch folders, or comparing two voices. |
| `test_voice_analyzer.py` | Self-contained test suite using calibrated synthetic signals and WAV round-trip checks. |

---

## Quick Start

### 1. Install Dependencies
Core analysis requires only `numpy` and `scipy`:
```bash
pip install -r voice_analyzer/requirements.txt
```

### 2. CLI Usage
Analyze a single file:
```bash
python -m voice_analyzer.run_analysis dataset/laksh/live_eval_test.wav
```

Output structured JSON and save a 4-panel chart:
```bash
python -m voice_analyzer.run_analysis dataset/laksh/live_eval_test.wav --json --plot report.png
```

Batch-analyze an entire directory:
```bash
python -m voice_analyzer.run_analysis --batch dataset
```

Compare the voice pattern, pitch, frequency, and loudness of two recordings:
```bash
python -m voice_analyzer.run_analysis --compare dataset/ram/sample_1.wav dataset/ram/sample_2.wav
```

Record live from your microphone (requires `sounddevice`):
```bash
python -m voice_analyzer.run_analysis --mic --duration 5
```

Launch interactive menu:
```bash
python -m voice_analyzer.run_analysis
```

### 3. Python API Usage
```python
from voice_analyzer import VoiceAnalyzer, format_report

analyzer = VoiceAnalyzer()
result = analyzer.analyze_file("dataset/laksh/live_eval_test.wav")

print(format_report(result))
print(result.loudness.loudness_label, result.loudness.active_dbfs)
print(result.pitch.median_pitch_hz, result.pitch.pitch_level)
print(result.frequency.dominant_freq_hz, result.frequency.spectral_centroid_hz)
print(result.voice_pattern.cadence_label, result.voice_pattern.pattern_summary)
```

### 4. Run Tests
```bash
python -m unittest voice_analyzer.test_voice_analyzer -v
```
