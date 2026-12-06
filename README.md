# Distress Monitor

Computer-vision monitoring & dataset capture focused on non-verbal pain and discomfort detection (ready for pairing with microphone audio input):
1. **Facial Expression & Movement Scanning** (`vision_tracker.py` + `models/face_detection_yunet.onnx`)
2. **Labeled Dataset Recording for Distress Model Training** (`dataset_logger.py` -> `./data/*.csv`)

## Structure

- `run.py` / `app.py` — Flask monitor hub, webcam expression/movement scanner, and CSV dataset logger
- `vision_tracker.py` — YuNet (+ optional MediaPipe) eye/blink, mouth geometry, brow furrow, head tilt, and temple ROI motion extractor
- `dataset_logger.py` — Writes labeled vision feature CSV rows to `data/`
- `templates/` & `static/` — Obsidian Vanguard dashboard (`/`)

## Quick Start

```bash
cd distress_monitor
python run.py
```

Open:
- Monitor & Dataset Recorder: `http://127.0.0.1:5000`
