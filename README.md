# Distress Monitor

Multimodal monitoring & dataset capture focused on non-verbal pain and discomfort detection using **computer vision** and **microphone voice analysis**:
1. **Facial Expression & Movement Scanning** (`vision_tracker.py` + `models/face_detection_yunet.onnx`)
2. **Voice Loudness, Pitch, Frequency & Pattern Analysis** (`voice_analyzer/` + `audio_monitor.py`)
3. **Labeled Multimodal Dataset Recording for Distress Model Training** (`dataset_logger.py` -> `./data/*.csv`)

## Structure

- `run.py` / `app.py` — Flask monitor hub, webcam expression/movement scanner, YOLO hand gesture detection, audio APIs, and CSV dataset logger
- `vision_tracker.py` — YuNet (+ optional MediaPipe) eye/blink, mouth geometry, brow furrow, head tilt, body motion, and temple ROI motion extractor
- `hand_gesture_detector.py` — Standalone & embeddable real-time YOLO hand gesture detector (`models/hagrid-sample-30k-384p-yolox_tiny.onnx` via OpenCV DNN, with optional Ultralytics `.pt` fallback)
- `audio_monitor.py` — Rolling-window live mic (browser Web Audio or optional `sounddevice`) and audio-file coordinator
- `voice_analyzer/` — Standalone acoustic analyzer for loudness, YIN pitch ($F_0$), spectral profile, and cadence/MFCC voice patterns
- `dataset_logger.py` — Writes synchronized vision + voice CSV rows to `data/`
- `templates/` & `static/` — Obsidian Vanguard dashboard (`/`)

## Quick Start

```bash
cd distress-monitor
python run.py
```

Or run real-time YOLO hand gesture detection standalone:

```bash
python hand_gesture_detector.py --camera 0
```

Open:
- Monitor & Dataset Recorder: `http://127.0.0.1:5000`
- Click **START MIC** to stream live microphone audio from your browser (or install `sounddevice` for automatic server-side capture), or **TEST AUDIO** to analyze a `.wav` file.
