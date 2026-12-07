#!/usr/bin/env python3
"""
Multimodal Distress Monitor (Computer Vision + Voice Analyzer)
--------------------------------------------------------------
Responsibilities:
  1. Serves the web monitoring dashboard & dataset recording UI.
  2. Runs real-time facial expression, blink, and temple-ROI scanning via webcam.
  3. Runs real-time voice loudness, pitch, frequency, and pattern analysis via microphone.
  4. Logs synchronized vision + voice feature datasets (CSV) for training distress models.
"""

import base64
import os
import sys
import tempfile
import time
import threading
import cv2
from flask import Flask, Response, jsonify, render_template, request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_monitor import AudioMonitor
from vision_tracker import VisionTracker
from dataset_logger import DatasetLogger

app = Flask(__name__, static_folder="static", template_folder="templates")

config = {
    "camera_index": 0,
    "audio_device_index": None,
    "auto_start_server_mic": True,
}

system_state = {
    # Facial expression & movement vision metrics
    "face_detected": False,
    "current_gaze": "CENTER",
    "gaze_ratio": 0.50,
    "blink_active": False,
    "blink_duration": 0.0,
    "blink_rate_per_min": 0.0,
    "ear": 0.0,
    "eye_contrast": 0.0,
    "temple_motion": 0.0,
    "left_temple_motion": 0.0,
    "right_temple_motion": 0.0,
    "brow_furrow": 0.0,
    "mouth_width_ratio": 0.0,
    "mouth_asymmetry": 0.0,
    "mouth_nose_ratio": 0.0,
    "head_tilt_deg": 0.0,
}

state_lock = threading.RLock()
vision_tracker = VisionTracker(camera_index=config["camera_index"])
audio_monitor = AudioMonitor()
dataset_logger = DatasetLogger()


# --- VISION & EXPRESSION SCANNING THREAD ---

latest_subject_jpeg = None
jpeg_lock = threading.Lock()


def vision_ai_thread():
    """Continuously scans user facial expressions, temple motion, and eye blinks."""
    global latest_subject_jpeg

    while True:
        annotated_frame, telemetry = vision_tracker.process_frame()

        with state_lock:
            system_state["face_detected"] = telemetry["face_detected"]
            system_state["current_gaze"] = telemetry["gaze"]
            system_state["gaze_ratio"] = telemetry["gaze_ratio"]
            system_state["ear"] = telemetry["ear"]
            system_state["eye_contrast"] = telemetry["eye_contrast"]
            system_state["blink_rate_per_min"] = telemetry["blink_rate_per_min"]
            system_state["temple_motion"] = telemetry["temple_motion"]
            system_state["left_temple_motion"] = telemetry["left_temple_motion"]
            system_state["right_temple_motion"] = telemetry["right_temple_motion"]
            system_state["brow_furrow"] = telemetry["brow_furrow"]
            system_state["mouth_width_ratio"] = telemetry["mouth_width_ratio"]
            system_state["mouth_asymmetry"] = telemetry["mouth_asymmetry"]
            system_state["mouth_nose_ratio"] = telemetry["mouth_nose_ratio"]
            system_state["head_tilt_deg"] = telemetry["head_tilt_deg"]
            system_state["blink_active"] = telemetry["blink"]
            system_state["blink_duration"] = telemetry.get("blink_duration", 0.0)
            snapshot = dict(system_state)

        snapshot.update(audio_monitor.get_state())
        dataset_logger.record_sample(snapshot)

        try:
            _, buffer = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            with jpeg_lock:
                latest_subject_jpeg = buffer.tobytes()
        except Exception:
            pass

        time.sleep(0.033)


# --- STREAMING GENERATOR ---

def generate_subject_stream():
    """Streams annotated facial expression, blink, and temple-ROI tracking video."""
    while True:
        with jpeg_lock:
            frame_bytes = latest_subject_jpeg
        if frame_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.035)


# --- HTTP ROUTES ---

@app.route("/")
def dashboard():
    return render_template("dashboard.html", config=config)


@app.route("/video_feed/subject")
def video_feed_subject():
    return Response(generate_subject_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/telemetry")
def get_telemetry():
    with state_lock:
        payload = {
            "face_detected": system_state["face_detected"],
            "current_gaze": system_state["current_gaze"],
            "gaze_ratio": system_state["gaze_ratio"],
            "blink_active": system_state["blink_active"],
            "blink_duration": system_state["blink_duration"],
            "blink_rate_per_min": system_state["blink_rate_per_min"],
            "ear": system_state["ear"],
            "eye_contrast": system_state["eye_contrast"],
            "temple_motion": system_state["temple_motion"],
            "left_temple_motion": system_state["left_temple_motion"],
            "right_temple_motion": system_state["right_temple_motion"],
            "brow_furrow": system_state["brow_furrow"],
            "mouth_width_ratio": system_state["mouth_width_ratio"],
            "mouth_asymmetry": system_state["mouth_asymmetry"],
            "mouth_nose_ratio": system_state["mouth_nose_ratio"],
            "head_tilt_deg": system_state["head_tilt_deg"],
            "recording": dataset_logger.get_status(),
            "config": config,
        }
    payload.update(audio_monitor.get_state())
    return jsonify(payload)


# --- AUDIO / VOICE ANALYZER ROUTES ---

@app.route("/api/audio/mic/start", methods=["POST"])
def start_microphone():
    data = request.json or {}
    dev_idx = data.get("device_index", config.get("audio_device_index"))
    ok, msg = audio_monitor.start_server_mic(device_index=dev_idx)
    if ok:
        return jsonify({"status": "ok", "mode": "SERVER_MIC", "message": msg, "audio": audio_monitor.get_state()})
    return jsonify({
        "status": "fallback",
        "mode": "BROWSER_MIC_REQUIRED",
        "message": msg,
        "audio": audio_monitor.get_state(),
    })


@app.route("/api/audio/mic/stop", methods=["POST"])
def stop_microphone():
    audio_monitor.stop_mic()
    return jsonify({"status": "ok", "audio": audio_monitor.get_state()})


@app.route("/api/audio/chunk", methods=["POST"])
def ingest_audio_chunk():
    data = request.json or {}
    b64_payload = data.get("pcm16_b64")
    if not b64_payload:
        return jsonify({"status": "error", "message": "Missing pcm16_b64"}), 400
    try:
        raw_bytes = base64.b64decode(b64_payload)
        sample_rate = int(data.get("sample_rate", 16000))
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Invalid audio chunk: {exc}"}), 400

    audio_monitor.push_pcm16_bytes(raw_bytes, sample_rate=sample_rate)
    return jsonify({"status": "ok"})


@app.route("/api/audio/analyze_file", methods=["POST"])
def analyze_uploaded_audio():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"status": "error", "message": "No audio file uploaded"}), 400

    safe_name = os.path.basename(uploaded.filename)
    _, ext = os.path.splitext(safe_name)
    suffix = ext.lower() if ext else ".wav"

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = os.path.join(tmpdir, f"upload{suffix}")
            uploaded.save(tmp_path)
            state = audio_monitor.analyze_file(tmp_path, display_name=safe_name)
        return jsonify({"status": "ok", "audio": state})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/calibration/reset", methods=["POST"])
def reset_calibration():
    vision_tracker.reset_calibration()
    return jsonify({"status": "ok"})


@app.route("/api/config", methods=["POST"])
def update_config():
    data = request.json or {}
    if "camera_index" in data:
        try:
            new_idx = int(data["camera_index"])
            if new_idx != config["camera_index"]:
                config["camera_index"] = new_idx
                vision_tracker.camera_index = new_idx
                vision_tracker.release()
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "Invalid camera_index"}), 400
    return jsonify({"status": "ok", "config": config})


# --- DATASET RECORDING ROUTES ---

@app.route("/api/recording/start", methods=["POST"])
def start_recording():
    data = request.json or {}
    label = data.get("label", "calm")
    return jsonify({"status": "ok", "recording": dataset_logger.start(label=label)})


@app.route("/api/recording/stop", methods=["POST"])
def stop_recording():
    return jsonify({"status": "ok", "recording": dataset_logger.stop()})


@app.route("/api/recording/label", methods=["POST"])
def set_recording_label():
    data = request.json or {}
    label = data.get("label", "calm")
    return jsonify({"status": "ok", "recording": dataset_logger.set_label(label)})


@app.route("/api/recording/list")
def list_recordings():
    return jsonify({"files": dataset_logger.list_files()})


def start_background_workers():
    if config.get("auto_start_server_mic", True):
        ok, msg = audio_monitor.start_server_mic(device_index=config.get("audio_device_index"))
        print(f"[Audio] {msg}" if ok else f"[Audio] {msg} (Browser Mic & WAV upload ready)")
    threading.Thread(target=vision_ai_thread, daemon=True).start()
    threading.Thread(target=audio_monitor.run_worker, daemon=True).start()


if __name__ == "__main__":
    start_background_workers()
    print("=" * 64)
    print("DISTRESS MONITOR (COMPUTER VISION + VOICE ANALYZER)")
    print("Monitor Dashboard : http://127.0.0.1:5000")
    print("Dataset Output    : ./data/*.csv")
    print("=" * 64)
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
