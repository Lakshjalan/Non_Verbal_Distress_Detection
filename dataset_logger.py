#!/usr/bin/env python3
"""
Dataset Logger for Distress Detection Training
----------------------------------------------
Logs synchronized computer vision and microphone voice features into
timestamped CSV files inside ./data/.
"""

import csv
import os
import threading
import time


CSV_COLUMNS = [
    "timestamp",
    "elapsed_sec",
    "label",
    "face_detected",
    "temple_motion",
    "left_temple_motion",
    "right_temple_motion",
    "brow_furrow",
    "mouth_width_ratio",
    "mouth_asymmetry",
    "mouth_nose_ratio",
    "head_tilt_deg",
    "ear",
    "eye_contrast",
    "blink_active",
    "blink_duration",
    "blink_rate_per_min",
    "gaze",
    "gaze_ratio",
    "audio_source",
    "audio_sound_detected",
    "voice_loudness_score",
    "voice_active_dbfs",
    "voice_peak_dbfs",
    "voice_loudness_label",
    "voice_has_pitch",
    "voice_pitch_hz",
    "voice_pitch_trend",
    "voice_pitch_clarity",
    "voice_dominant_freq_hz",
    "voice_spectral_centroid_hz",
    "voice_spectral_flatness",
    "voice_zcr_mean",
    "voice_activity_pct",
    "voice_burst_count",
    "voice_cadence_rate",
    "voice_jitter_pct",
    "voice_shimmer_pct",
    "voice_cadence_label",
]


class DatasetLogger:
    """Thread-safe CSV recorder for labeled multimodal vision & voice sequences."""

    def __init__(self, data_dir=None, sample_hz=15.0):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.data_dir = data_dir or os.path.join(base_dir, "data")
        os.makedirs(self.data_dir, exist_ok=True)

        self.sample_interval = 1.0 / max(1.0, float(sample_hz))
        self.lock = threading.Lock()
        self.recording = False
        self.current_label = "calm"
        self.current_file = None
        self._file_handle = None
        self._writer = None
        self._start_time = 0.0
        self._last_write_time = 0.0
        self.sample_count = 0

    def start(self, label="calm"):
        with self.lock:
            if self.recording:
                self.current_label = self._sanitize_label(label)
                return self.get_status()

            self.current_label = self._sanitize_label(label)
            ts = time.strftime("%Y%m%d_%H%M%S")
            filename = f"distress_session_{ts}.csv"
            filepath = os.path.join(self.data_dir, filename)

            self._file_handle = open(filepath, mode="w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file_handle, fieldnames=CSV_COLUMNS)
            self._writer.writeheader()
            self._file_handle.flush()

            self.current_file = filename
            self._start_time = time.time()
            self._last_write_time = 0.0
            self.sample_count = 0
            self.recording = True
            return self.get_status()

    def stop(self):
        with self.lock:
            if not self.recording:
                return self.get_status()
            self.recording = False
            if self._file_handle:
                try:
                    self._file_handle.flush()
                    self._file_handle.close()
                except Exception:
                    pass
            self._file_handle = None
            self._writer = None
            return self.get_status()

    def set_label(self, label):
        with self.lock:
            self.current_label = self._sanitize_label(label)
            return self.get_status()

    def record_sample(self, state_snapshot):
        """Writes one feature row if recording is active and sample interval elapsed."""
        with self.lock:
            if not self.recording or self._writer is None:
                return
            now = time.time()
            if now - self._last_write_time < self.sample_interval:
                return
            self._last_write_time = now

            row = {col: state_snapshot.get(col, "") for col in CSV_COLUMNS}
            row["timestamp"] = round(now, 4)
            row["elapsed_sec"] = round(now - self._start_time, 3)
            row["label"] = self.current_label
            row["face_detected"] = int(bool(state_snapshot.get("face_detected", False)))
            row["blink_active"] = int(bool(state_snapshot.get("blink_active", False)))
            row["gaze"] = state_snapshot.get("gaze", state_snapshot.get("current_gaze", ""))
            row["audio_sound_detected"] = int(bool(state_snapshot.get("audio_sound_detected", False)))
            row["voice_has_pitch"] = int(bool(state_snapshot.get("voice_has_pitch", False)))

            self._writer.writerow(row)
            self.sample_count += 1
            if self.sample_count % 15 == 0:
                self._file_handle.flush()

    def list_files(self):
        files = []
        if not os.path.isdir(self.data_dir):
            return files
        for name in sorted(os.listdir(self.data_dir), reverse=True):
            if name.endswith(".csv"):
                full = os.path.join(self.data_dir, name)
                try:
                    size_kb = round(os.path.getsize(full) / 1024.0, 1)
                except OSError:
                    size_kb = 0.0
                files.append({"name": name, "size_kb": size_kb})
        return files

    def get_status(self):
        return {
            "recording": self.recording,
            "label": self.current_label,
            "file": self.current_file,
            "sample_count": self.sample_count,
            "files": self.list_files()[:10],
        }

    @staticmethod
    def _sanitize_label(label):
        cleaned = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in str(label).strip().lower())
        return cleaned or "calm"
