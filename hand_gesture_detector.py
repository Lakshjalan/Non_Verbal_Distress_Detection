#!/usr/bin/env python3
"""
Real-Time YOLO Hand Gesture Detector
------------------------------------
Standalone and embeddable real-time hand gesture detector powered by a YOLO
ONNX model trained on HaGRID (`models/hagrid-sample-30k-384p-yolox_tiny.onnx`),
using OpenCV DNN with an optional Ultralytics fallback for `.pt` weights.

Can be:
  1. Imported as `HandGestureDetector` and called frame-by-frame (`process_image` / `detect_frame`).
  2. Run directly as a real-time webcam / video / image detector:
       python hand_gesture_detector.py
       python hand_gesture_detector.py --camera 0 --conf 0.45
"""

import argparse
from collections import deque
import os
import threading
import time
import cv2
import numpy as np

try:
    from ultralytics import YOLO as _UltralyticsYOLO  # type: ignore
    HAS_ULTRALYTICS = True
except ImportError:
    _UltralyticsYOLO = None
    HAS_ULTRALYTICS = False


HAGRID_CLASSES = (
    "call",
    "dislike",
    "fist",
    "four",
    "like",
    "mute",
    "no_gesture",
    "ok",
    "one",
    "palm",
    "peace",
    "peace_inverted",
    "rock",
    "stop",
    "stop_inverted",
    "three",
    "three2",
    "two_up",
    "two_up_inverted",
)

# Maps HaGRID YOLO classes to the Distress Monitor's canonical patient gestures
DISTRESS_GESTURE_MAP = {
    "palm": ("OPEN_PALM", "✋ Help / Attention"),
    "stop": ("OPEN_PALM", "✋ Help / Attention"),
    "stop_inverted": ("OPEN_PALM", "✋ Help / Attention"),
    "peace": ("TWO_FINGERS", "✌️ Water / Comfort"),
    "peace_inverted": ("TWO_FINGERS", "✌️ Water / Comfort"),
    "two_up": ("TWO_FINGERS", "✌️ Water / Comfort"),
    "two_up_inverted": ("TWO_FINGERS", "✌️ Water / Comfort"),
    "one": ("ONE_FINGER", "☝️ Need Check"),
    "fist": ("CLOSED_FIST", "✊ Urgent / Pain"),
}

RAW_GESTURE_LABELS = {
    "call": "🤙 Call",
    "dislike": "👎 Dislike",
    "four": "🖐️ Four Fingers",
    "like": "👍 Like",
    "mute": "🤫 Mute",
    "ok": "👌 OK",
    "rock": "🤘 Rock",
    "three": "3️⃣ Three",
    "three2": "3️⃣ Three",
}


class HandGestureDetector:
    """Real-time YOLO hand gesture detector using OpenCV DNN (ONNX) or Ultralytics."""

    DEFAULT_MODEL_NAME = "hagrid-sample-30k-384p-yolox_tiny.onnx"

    def __init__(
        self,
        camera_index: int = 0,
        model_path: str | None = None,
        class_names: tuple[str, ...] | list[str] = HAGRID_CLASSES,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        input_size: int = 384,
        history_len: int = 5,
        min_votes: int = 2,
        mirror: bool = True,
        ignore_classes: tuple[str, ...] = ("no_gesture",),
        backend: str = "auto",
    ):
        self.camera_index = int(camera_index)
        self.cap = None
        self._last_camera_attempt = 0.0
        self._camera_retry_interval = 4.0
        self._camera_warned = False
        self._read_fail_count = 0

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if model_path is None:
            model_path = os.path.join(base_dir, "models", self.DEFAULT_MODEL_NAME)
        self.model_path = model_path
        self.class_names = tuple(class_names)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.input_size = int(input_size)
        self.min_votes = max(1, int(min_votes))
        self.mirror = bool(mirror)
        self.ignore_classes = set(ignore_classes)
        self.backend = backend

        self._lock = threading.RLock()
        self.net = None
        self.yolo_pt = None
        self.output_names = ()
        self._grid_cache = {}

        # Temporal smoothing & latest state
        self._gesture_hist = deque(maxlen=max(1, int(history_len)))
        self.hand_gesture = "NONE"
        self.hand_gesture_raw = "none"
        self.hand_gesture_label = "None"
        self.hand_gesture_confidence = 0.0
        self.detections = []
        self.inference_ms = 0.0

        self._init_model()

    def _init_model(self) -> None:
        """Loads the YOLO ONNX model via OpenCV DNN or Ultralytics for `.pt` weights."""
        if not os.path.exists(self.model_path):
            print(f"[WARN] YOLO hand gesture model not found at {self.model_path}")
            return

        ext = os.path.splitext(self.model_path)[1].lower()
        use_ultralytics = self.backend == "ultralytics" or (self.backend == "auto" and ext == ".pt")

        if use_ultralytics:
            if not HAS_ULTRALYTICS or _UltralyticsYOLO is None:
                print(
                    f"[WARN] Ultralytics is required to load '{self.model_path}'. "
                    "Install `ultralytics` or provide an `.onnx` YOLO model."
                )
                return
            try:
                self.yolo_pt = _UltralyticsYOLO(self.model_path)
                print(f"[AI] Ultralytics YOLO Hand Gesture Model Initialized: {os.path.basename(self.model_path)}")
            except Exception as exc:
                print(f"[WARN] Could not load Ultralytics model: {exc}")
                self.yolo_pt = None
            return

        try:
            net = cv2.dnn.readNetFromONNX(self.model_path)
            self.net = net
            self.output_names = tuple(net.getUnconnectedOutLayersNames())
            print(f"[AI] YOLO Hand Gesture ONNX Initialized: {os.path.basename(self.model_path)}")
        except Exception as exc:
            print(f"[WARN] Could not init YOLO ONNX model ({self.model_path}): {exc}")
            self.net = None

    @property
    def model_loaded(self) -> bool:
        return self.net is not None or self.yolo_pt is not None

    def reset(self) -> None:
        """Clears temporal gesture smoothing state."""
        with self._lock:
            self._gesture_hist.clear()
            self.hand_gesture = "NONE"
            self.hand_gesture_raw = "none"
            self.hand_gesture_label = "None"
            self.hand_gesture_confidence = 0.0
            self.detections = []

    @staticmethod
    def empty_telemetry(timestamp: float | None = None) -> dict:
        return {
            "hand_gesture": "NONE",
            "hand_gesture_raw": "none",
            "hand_gesture_label": "None",
            "hand_gesture_confidence": 0.0,
            "hand_detections": [],
            "gesture_inference_ms": 0.0,
            "gesture_timestamp": timestamp if timestamp is not None else time.time(),
        }

    @staticmethod
    def map_gesture(raw_class: str) -> tuple[str, str]:
        """Maps a raw YOLO class name to `(canonical_code, display_label)`."""
        key = str(raw_class or "").strip().lower()
        if not key or key == "no_gesture":
            return "NONE", "None"
        if key in DISTRESS_GESTURE_MAP:
            return DISTRESS_GESTURE_MAP[key]
        pretty = RAW_GESTURE_LABELS.get(key, key.replace("_", " ").title())
        return key.upper(), pretty

    def _get_yolox_grids(self, height: int, width: int, strides=(8, 16, 32)):
        key = (height, width, strides)
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached

        grids, exp_strides = [], []
        for s in strides:
            gh, gw = height // s, width // s
            gx, gy = np.meshgrid(np.arange(gw), np.arange(gh))
            g = np.stack((gx, gy), axis=-1).reshape(-1, 2)
            grids.append(g)
            exp_strides.append(np.full((g.shape[0], 1), s, dtype=np.float32))
        grids_arr = np.concatenate(grids, axis=0).astype(np.float32)
        strides_arr = np.concatenate(exp_strides, axis=0).astype(np.float32)
        self._grid_cache[key] = (grids_arr, strides_arr)
        return grids_arr, strides_arr

    @staticmethod
    def _letterbox(frame: np.ndarray, size: int, pad_val: int = 114):
        """Resizes frame with aspect ratio preserved and symmetric padding."""
        h, w = frame.shape[:2]
        scale = min(float(size) / max(w, 1), float(size) / max(h, 1))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
        dx = (size - nw) // 2
        dy = (size - nh) // 2
        canvas[dy : dy + nh, dx : dx + nw] = resized
        return canvas, scale, dx, dy

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def _decode_onnx_outputs(
        self,
        raw_output: np.ndarray,
        frame_w: int,
        frame_h: int,
        scale: float,
        dx: int,
        dy: int,
    ) -> list[dict]:
        """Decodes YOLOX or YOLOv8/v11 ONNX output tensors into NMS-filtered detections."""
        pred = np.asarray(raw_output, dtype=np.float32)
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]

        num_classes = len(self.class_names)
        # Handle YOLOv8/YOLOv11 ONNX layout (4 + C, N) -> transpose to (N, 4 + C)
        if pred.ndim == 2 and pred.shape[0] < pred.shape[1] and pred.shape[0] in (4 + num_classes, 5 + num_classes):
            pred = pred.T

        if pred.ndim != 2 or pred.shape[1] < 5:
            return []

        expected_yolox_cols = 5 + num_classes
        expected_v8_cols = 4 + num_classes

        # YOLOX layout: [dx, dy, dw, dh, obj, cls_0..cls_{C-1}]
        if pred.shape[1] == expected_yolox_cols or (pred.shape[0] == 3024 and pred.shape[1] >= 6):
            grids, strides = self._get_yolox_grids(self.input_size, self.input_size)
            if pred.shape[0] != grids.shape[0]:
                return []

            obj = pred[:, 4:5]
            cls_scores = pred[:, 5:]
            # Apply sigmoid if outputs appear to be unnormalized logits
            if float(obj.min()) < 0.0 or float(obj.max()) > 1.0:
                obj = self._sigmoid(obj)
            if float(cls_scores.min()) < 0.0 or float(cls_scores.max()) > 1.0:
                cls_scores = self._sigmoid(cls_scores)

            scores_mat = obj * cls_scores
            max_scores = scores_mat.max(axis=1)
            cls_ids = scores_mat.argmax(axis=1)

            keep = np.where(max_scores >= self.conf_threshold)[0]
            if len(keep) == 0:
                return []

            cx = (pred[keep, 0] + grids[keep, 0]) * strides[keep, 0]
            cy = (pred[keep, 1] + grids[keep, 1]) * strides[keep, 0]
            bw = np.exp(np.clip(pred[keep, 2], -20.0, 20.0)) * strides[keep, 0]
            bh = np.exp(np.clip(pred[keep, 3], -20.0, 20.0)) * strides[keep, 0]
        elif pred.shape[1] == expected_v8_cols:
            # Ultralytics YOLOv8/YOLOv11 ONNX layout: [cx, cy, w, h, cls_0..cls_{C-1}]
            cls_scores = pred[:, 4:]
            max_scores = cls_scores.max(axis=1)
            cls_ids = cls_scores.argmax(axis=1)
            keep = np.where(max_scores >= self.conf_threshold)[0]
            if len(keep) == 0:
                return []
            cx = pred[keep, 0]
            cy = pred[keep, 1]
            bw = pred[keep, 2]
            bh = pred[keep, 3]
        else:
            return []

        x1 = (cx - 0.5 * bw - dx) / scale
        y1 = (cy - 0.5 * bh - dy) / scale
        w_orig = bw / scale
        h_orig = bh / scale

        boxes_xywh = np.stack([x1, y1, w_orig, h_orig], axis=1).tolist()
        conf_list = max_scores[keep].tolist()
        kept_indices = cv2.dnn.NMSBoxes(boxes_xywh, conf_list, self.conf_threshold, self.iou_threshold)
        if len(kept_indices) == 0:
            return []

        detections = []
        for idx in np.asarray(kept_indices).flatten():
            k = int(keep[idx])
            cid = int(cls_ids[k])
            raw_cls = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
            if raw_cls in self.ignore_classes:
                continue

            bx, by, box_w, box_h = boxes_xywh[idx]
            ix1 = max(0, int(round(bx)))
            iy1 = max(0, int(round(by)))
            ix2 = min(frame_w, int(round(bx + box_w)))
            iy2 = min(frame_h, int(round(by + box_h)))
            if ix2 <= ix1 or iy2 <= iy1:
                continue

            canon_code, display_label = self.map_gesture(raw_cls)
            detections.append({
                "class_name": raw_cls,
                "gesture": canon_code,
                "label": display_label,
                "confidence": round(float(max_scores[k]), 3),
                "bbox": (ix1, iy1, ix2, iy2),
            })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections

    def detect_frame(self, frame: np.ndarray) -> list[dict]:
        """Runs single-frame YOLO inference on a BGR image and returns detections."""
        if frame is None or frame.size == 0 or not self.model_loaded:
            return []

        h, w = frame.shape[:2]
        t0 = time.perf_counter()

        if self.yolo_pt is not None:
            results = self.yolo_pt.predict(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
            self.inference_ms = (time.perf_counter() - t0) * 1000.0
            detections = []
            if results:
                names = results[0].names or {}
                for box in results[0].boxes:
                    cid = int(box.cls[0].item())
                    raw_cls = str(names.get(cid, self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"))
                    if raw_cls in self.ignore_classes:
                        continue
                    conf = float(box.conf[0].item())
                    x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    canon_code, display_label = self.map_gesture(raw_cls)
                    detections.append({
                        "class_name": raw_cls,
                        "gesture": canon_code,
                        "label": display_label,
                        "confidence": round(conf, 3),
                        "bbox": (x1, y1, x2, y2),
                    })
            detections.sort(key=lambda d: d["confidence"], reverse=True)
            return detections

        lb_img, scale, dx, dy = self._letterbox(frame, self.input_size, pad_val=114)
        rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.expand_dims(rgb.transpose(2, 0, 1), axis=0)

        with self._lock:
            self.net.setInput(blob)
            outputs = self.net.forward(self.output_names)

        self.inference_ms = (time.perf_counter() - t0) * 1000.0
        if not outputs:
            return []
        return self._decode_onnx_outputs(outputs[0], w, h, scale, dx, dy)

    def _update_smoothed_state(self, detections: list[dict], smooth: bool = True) -> None:
        """Applies short-window majority smoothing to stabilize real-time gesture output."""
        top = detections[0] if detections else None
        if not smooth:
            if top is None:
                self.hand_gesture = "NONE"
                self.hand_gesture_raw = "none"
                self.hand_gesture_label = "None"
                self.hand_gesture_confidence = 0.0
            else:
                self.hand_gesture = top["gesture"]
                self.hand_gesture_raw = top["class_name"]
                self.hand_gesture_label = top["label"]
                self.hand_gesture_confidence = top["confidence"]
            return

        if top is not None:
            entry = (top["gesture"], top["class_name"], top["label"], top["confidence"])
        else:
            entry = ("NONE", "none", "None", 0.0)
        self._gesture_hist.append(entry)

        counts = {}
        confs = {}
        meta = {}
        for g_code, raw_cls, lbl, conf in self._gesture_hist:
            if g_code == "NONE":
                continue
            counts[g_code] = counts.get(g_code, 0) + 1
            confs.setdefault(g_code, []).append(conf)
            meta[g_code] = (raw_cls, lbl)

        if not counts:
            self.hand_gesture = "NONE"
            self.hand_gesture_raw = "none"
            self.hand_gesture_label = "None"
            self.hand_gesture_confidence = 0.0
            return

        best_code, best_cnt = max(counts.items(), key=lambda kv: (kv[1], max(confs[kv[0]])))
        avg_conf = float(sum(confs[best_code]) / len(confs[best_code]))
        req_votes = min(self.min_votes, len(self._gesture_hist))
        if best_cnt >= req_votes:
            raw_cls, lbl = meta[best_code]
            self.hand_gesture = best_code
            self.hand_gesture_raw = raw_cls
            self.hand_gesture_label = lbl
            self.hand_gesture_confidence = avg_conf
        else:
            self.hand_gesture = "NONE"
            self.hand_gesture_raw = "none"
            self.hand_gesture_label = "None"
            self.hand_gesture_confidence = 0.0

    def draw_detections(self, frame: np.ndarray, detections: list[dict], show_hud: bool = True) -> np.ndarray:
        """Draws YOLO bounding boxes and active gesture labels onto `frame`."""
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            is_primary = i == 0
            col = (103, 232, 249) if is_primary else (167, 139, 250)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)

            tag = (
                f"{det['class_name'].upper()} -> {det['gesture']} ({det['confidence']:.0%})"
                if det["class_name"].upper() != det["gesture"]
                else f"{det['class_name'].upper()} ({det['confidence']:.0%})"
            )
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            y_top = max(th + 8, y1)
            cv2.rectangle(frame, (x1, y_top - th - 8), (x1 + tw + 10, y_top), col, -1)
            cv2.putText(
                frame,
                tag,
                (x1 + 5, y_top - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (15, 18, 24),
                1,
                cv2.LINE_AA,
            )

        if show_hud:
            gest_col = (103, 232, 249) if self.hand_gesture != "NONE" else (140, 175, 190)
            hud_text = (
                f"GESTURE (YOLO): {self.hand_gesture} [{self.hand_gesture_raw}] ({self.hand_gesture_confidence:.0%})"
                if self.hand_gesture != "NONE"
                else "GESTURE (YOLO): NONE"
            )
            cv2.putText(frame, hud_text, (16, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.46, gest_col, 1, cv2.LINE_AA)

        return frame

    def process_image(
        self,
        frame: np.ndarray,
        annotate_frame: np.ndarray | None = None,
        smooth: bool = True,
        show_hud: bool = True,
    ) -> dict:
        """
        Runs YOLO gesture detection on `frame` and optionally draws onto `annotate_frame`.
        Returns the telemetry dictionary.
        """
        now = time.time()
        detections = self.detect_frame(frame)
        with self._lock:
            self.detections = detections
            self._update_smoothed_state(detections, smooth=smooth)
            if annotate_frame is not None:
                self.draw_detections(annotate_frame, detections, show_hud=show_hud)

            return {
                "hand_gesture": self.hand_gesture,
                "hand_gesture_raw": self.hand_gesture_raw,
                "hand_gesture_label": self.hand_gesture_label,
                "hand_gesture_confidence": round(float(self.hand_gesture_confidence), 2),
                "hand_detections": list(detections),
                "gesture_inference_ms": round(float(self.inference_ms), 1),
                "gesture_timestamp": now,
            }

    def start_camera(self, force: bool = False) -> bool:
        now = time.time()
        if not force and (now - self._last_camera_attempt) < self._camera_retry_interval:
            return False
        self._last_camera_attempt = now

        backends = [cv2.CAP_ANY, cv2.CAP_MSMF, cv2.CAP_DSHOW] if os.name == "nt" else [cv2.CAP_ANY]
        for api in backends:
            cap = None
            try:
                cap = cv2.VideoCapture(self.camera_index, api)
                if cap is not None and cap.isOpened():
                    self.cap = cap
                    self._camera_warned = False
                    self._read_fail_count = 0
                    return True
                if cap is not None:
                    cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

        self.cap = None
        if not self._camera_warned:
            print(f"[WARN] Camera index {self.camera_index} unavailable for HandGestureDetector.")
            self._camera_warned = True
        return False

    def release(self) -> None:
        if self.cap is not None:
            try:
                if self.cap.isOpened():
                    self.cap.release()
            except Exception:
                pass
            self.cap = None
        self._last_camera_attempt = 0.0
        self._read_fail_count = 0

    def process_frame(self, frame: np.ndarray | None = None, draw: bool = True) -> tuple[np.ndarray, dict]:
        """Captures/receives a frame, runs YOLO hand gesture detection, and returns (annotated_frame, telemetry)."""
        now = time.time()

        if frame is None:
            if self.cap is None or not self.cap.isOpened():
                if not self.start_camera():
                    return self._standby_frame(now), self.empty_telemetry(now)
            ret, frame = self.cap.read()
            if not ret or frame is None:
                self._read_fail_count += 1
                if self._read_fail_count >= 10:
                    self.release()
                    self._last_camera_attempt = now
                return self._standby_frame(now), self.empty_telemetry(now)
            self._read_fail_count = 0

        if self.mirror:
            frame = cv2.flip(frame, 1)

        out_frame = frame.copy() if draw else frame
        telemetry = self.process_image(
            frame,
            annotate_frame=out_frame if draw else None,
            smooth=True,
            show_hud=False,
        )
        if draw:
            fps = 1000.0 / max(1.0, self.inference_ms)
            status = (
                f"YOLO GESTURE: {telemetry['hand_gesture_raw'].upper()} ({telemetry['hand_gesture_confidence']:.0%})"
                if telemetry["hand_gesture"] != "NONE"
                else "YOLO GESTURE: WAITING FOR HAND"
            )
            cv2.putText(out_frame, status, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (103, 232, 249), 2, cv2.LINE_AA)
            cv2.putText(
                out_frame,
                f"YOLO-X HaGRID | {self.inference_ms:.1f} ms ({fps:.0f} FPS cap)",
                (16, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (180, 195, 210),
                1,
                cv2.LINE_AA,
            )
        return out_frame, telemetry

    @staticmethod
    def _standby_frame(now: float) -> np.ndarray:
        frame = np.zeros((360, 480, 3), dtype=np.uint8)
        frame[:, :] = (16, 18, 24)
        cv2.putText(frame, "YOLO HAND GESTURE DETECTOR [NO CAMERA]", (18, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, (103, 232, 249), 1)
        cv2.putText(frame, "Connect a webcam or pass --source <video/image>", (18, 332),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 155, 170), 1)
        return frame


def _opencv_has_highgui() -> bool:
    """Returns True if OpenCV was built with HighGUI window support (not headless)."""
    try:
        cv2.namedWindow("__yolo_probe__", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("__yolo_probe__")
        return True
    except cv2.error:
        return False


def _run_tk_viewer(detector: HandGestureDetector, cap_or_source, is_video_file: bool) -> None:
    """Displays real-time annotated frames in a Tkinter window (works with opencv-python-headless)."""
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("Real-Time YOLO Hand Gesture Detector")
    root.configure(bg="#131313")
    label = tk.Label(root, bg="#131313")
    label.pack(fill="both", expand=True)

    running = {"active": True}

    def close(_event=None):
        running["active"] = False
        root.destroy()

    root.bind("<Escape>", close)
    root.bind("q", close)
    root.bind("Q", close)
    root.protocol("WM_DELETE_WINDOW", close)

    def tick():
        if not running["active"]:
            return
        frame_arg = None
        if cap_or_source is not None:
            ret, frm = cap_or_source.read()
            if not ret or frm is None:
                if is_video_file:
                    cap_or_source.set(cv2.CAP_PROP_POS_FRAMES, 0)
                root.after(15, tick)
                return
            frame_arg = frm

        vis, _ = detector.process_frame(frame_arg, draw=True)
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        label.imgtk = photo
        label.configure(image=photo)
        root.after(10, tick)

    root.after(10, tick)
    root.mainloop()


def run_realtime(
    camera_index: int = 0,
    source: str | None = None,
    model_path: str | None = None,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.45,
    mirror: bool | None = None,
    headless: bool = False,
) -> None:
    """Runs real-time YOLO hand gesture detection on webcam, video file, or single image."""
    if mirror is None:
        mirror = source is None
    detector = HandGestureDetector(
        camera_index=camera_index,
        model_path=model_path,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        mirror=mirror,
    )
    if not detector.model_loaded:
        raise SystemExit("YOLO hand gesture model failed to load.")

    # Single-image mode
    if source and os.path.isfile(source) and os.path.splitext(source)[1].lower() in (
        ".jpg", ".jpeg", ".png", ".bmp", ".webp"
    ):
        img = cv2.imread(source)
        if img is None:
            raise SystemExit(f"Could not read image: {source}")
        vis = img.copy()
        telemetry = detector.process_image(img, annotate_frame=vis, smooth=False, show_hud=False)
        print(f"Image detections ({len(telemetry['hand_detections'])}): {telemetry['hand_detections']}")
        if not headless:
            if _opencv_has_highgui():
                cv2.imshow("YOLO Hand Gesture Detector", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            else:
                import tkinter as tk
                from PIL import Image, ImageTk

                root = tk.Tk()
                root.title("YOLO Hand Gesture Detector")
                rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
                photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
                lbl = tk.Label(root, image=photo)
                lbl.image = photo
                lbl.pack()
                root.bind("<Escape>", lambda _e: root.destroy())
                root.bind("q", lambda _e: root.destroy())
                root.mainloop()
        return

    cap_override = None
    is_video_file = False
    if source:
        cap_override = cv2.VideoCapture(source)
        is_video_file = True
        if not cap_override.isOpened():
            raise SystemExit(f"Could not open video source: {source}")

    use_cv_gui = not headless and _opencv_has_highgui()

    print("=" * 60)
    print("REAL-TIME YOLO HAND GESTURE DETECTOR")
    print(f"Model      : {detector.model_path}")
    print(f"Source     : {source if source else f'Camera {camera_index}'}")
    print(f"Confidence : {conf_threshold:.2f} | IoU: {iou_threshold:.2f}")
    if not headless:
        print("Controls   : Press 'q' or 'Esc' to quit")
    print("=" * 60)

    try:
        if not headless and not use_cv_gui:
            _run_tk_viewer(detector, cap_override, is_video_file)
            return

        last_printed = None
        while True:
            frame_arg = None
            if cap_override is not None:
                ret, frm = cap_override.read()
                if not ret or frm is None:
                    break
                frame_arg = frm

            vis, telemetry = detector.process_frame(frame_arg, draw=not headless)
            cur = (telemetry["hand_gesture"], telemetry["hand_gesture_raw"])
            if headless and cur != last_printed:
                last_printed = cur
                print(
                    f"[{time.strftime('%H:%M:%S')}] {telemetry['hand_gesture']} "
                    f"({telemetry['hand_gesture_raw']}, conf={telemetry['hand_gesture_confidence']:.2f}, "
                    f"{telemetry['gesture_inference_ms']:.1f}ms)"
                )

            if use_cv_gui:
                cv2.imshow("YOLO Hand Gesture Detector", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        if cap_override is not None:
            cap_override.release()
        detector.release()
        if use_cv_gui:
            cv2.destroyAllWindows()


def _parse_args():
    parser = argparse.ArgumentParser(description="Real-time YOLO hand gesture detector.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--source", type=str, default=None, help="Optional video/image path or stream URL")
    parser.add_argument("--model", type=str, default=None, help="Path to YOLO .onnx or .pt hand gesture model")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold (default: 0.45)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip")
    parser.add_argument("--mirror", action="store_true", help="Force horizontal mirror flip")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window and log to stdout")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    mirror_opt = False if args.no_mirror else (True if args.mirror else None)
    run_realtime(
        camera_index=args.camera,
        source=args.source,
        model_path=args.model,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        mirror=mirror_opt,
        headless=args.headless,
    )
