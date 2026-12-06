#!/usr/bin/env python3
"""
Vision, Facial Expression & Temple Movement Scanner
---------------------------------------------------
Uses OpenCV YuNet ONNX (and optional MediaPipe FaceLandmarker) to:
  1. Detect face bounding box and facial keypoints (eyes, nose, mouth corners)
  2. Track blink events & closure durations (for distress & ocular metrics)
  3. Extract scale-invariant facial expression & temple-region movement features
     suitable for distress-detection model training and real-time inference.
"""

import os
import time
import math
from collections import deque
import cv2
import numpy as np

# Optional MediaPipe Tasks API for 478-point 3D mesh & geometric EAR
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


class VisionTracker:
    """Real-time face, blink, expression, and temple-ROI movement scanner."""

    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

    def __init__(self, camera_index=0, model_path=None, mp_model_path=None):
        self.camera_index = camera_index
        self.cap = None

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if model_path is None:
            model_path = os.path.join(base_dir, "models", "face_detection_yunet.onnx")
        if mp_model_path is None:
            mp_model_path = os.path.join(base_dir, "models", "face_landmarker.task")

        self.model_path = model_path
        self.mp_model_path = mp_model_path
        self.detector = None
        self.mp_landmarker = None

        self._init_detector()
        self._init_mediapipe()

        # Eye / gaze / blink state
        self.current_gaze = "CENTER"
        self.blink_detected = False
        self.last_blink_time = 0.0
        self.glance_start_time = 0.0
        self.active_glance = None
        self.gaze_ratio = 0.50
        self.face_detected = False

        # Adaptive open-eye contrast calibration
        self.calibration_samples_required = 30
        self.calibration_samples = []
        self.calibration_complete = False
        self.open_baseline_contrast = 28.0
        self.close_ratio = 0.65
        self.open_ratio = 0.80
        self.contrast_close_thresh = 18.0
        self.contrast_open_thresh = 23.0
        self.last_raw_contrast = 0.0

        # Geometric EAR thresholds (used when MediaPipe is available)
        self.ear_close_thresh = 0.21
        self.ear_open_thresh = 0.26
        self.current_ear = 0.0
        self.smoothed_ear = 0.30

        # Multi-frame blink state machine
        self.blink_consecutive_frames_req = 2
        self.open_consecutive_frames_req = 2
        self.min_intentional_blink_sec = 0.10
        self.blink_debounce_sec = 0.08

        self.raw_closed_frames = 0
        self.raw_open_frames = 0
        self.is_eye_closed = False
        self.closure_start_time = 0.0
        self.current_blink_duration = 0.0
        self.last_completed_blink_duration = 0.0
        self._blink_timestamps = deque()

        # Expression & temple-region feature state
        self._prev_left_temple_patch = None
        self._prev_right_temple_patch = None
        self._prev_brow_patch = None

        self.mouth_width_ratio = 0.0
        self.mouth_asymmetry = 0.0
        self.mouth_nose_ratio = 0.0
        self.head_tilt_deg = 0.0
        self.left_temple_motion = 0.0
        self.right_temple_motion = 0.0
        self.temple_motion_score = 0.0
        self.brow_furrow_score = 0.0
        self.blink_rate_per_min = 0.0

    def reset_calibration(self):
        """Resets open-eye contrast calibration baseline and temple ROI history."""
        self.calibration_samples = []
        self.calibration_complete = False
        self.open_baseline_contrast = 28.0
        self.contrast_close_thresh = max(10.0, self.open_baseline_contrast * self.close_ratio)
        self.contrast_open_thresh = max(14.0, self.open_baseline_contrast * self.open_ratio)
        self.raw_closed_frames = 0
        self.raw_open_frames = 0
        self.is_eye_closed = False
        self.closure_start_time = 0.0
        self.current_blink_duration = 0.0
        self._prev_left_temple_patch = None
        self._prev_right_temple_patch = None
        self._prev_brow_patch = None
        print("[AI] VisionTracker calibration reset.")

    def _update_calibration(self, raw_contrast):
        """Collects open-eye contrast samples and adapts thresholds to lighting."""
        if self.calibration_complete:
            if not self.is_eye_closed and raw_contrast >= self.contrast_open_thresh:
                self.open_baseline_contrast = 0.98 * self.open_baseline_contrast + 0.02 * raw_contrast
                self.contrast_close_thresh = max(10.0, self.open_baseline_contrast * self.close_ratio)
                self.contrast_open_thresh = max(
                    self.contrast_close_thresh + 3.0,
                    self.open_baseline_contrast * self.open_ratio,
                )
            return

        self.calibration_samples.append(raw_contrast)
        if len(self.calibration_samples) >= self.calibration_samples_required:
            sorted_samples = sorted(self.calibration_samples)
            median_val = sorted_samples[len(sorted_samples) // 2]
            self.open_baseline_contrast = max(20.0, float(median_val))
            self.contrast_close_thresh = max(10.0, round(self.open_baseline_contrast * self.close_ratio, 1))
            self.contrast_open_thresh = max(
                self.contrast_close_thresh + 3.0,
                round(self.open_baseline_contrast * self.open_ratio, 1),
            )
            self.calibration_complete = True
            print(
                f"[AI] Calibration complete. Open Baseline: {self.open_baseline_contrast:.1f}, "
                f"Close Thresh: {self.contrast_close_thresh:.1f}, Open Thresh: {self.contrast_open_thresh:.1f}"
            )

    def _init_detector(self):
        """Initializes OpenCV YuNet face detector."""
        if os.path.exists(self.model_path) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.detector = cv2.FaceDetectorYN.create(
                    self.model_path, "", (320, 240),
                    score_threshold=0.6, nms_threshold=0.3, top_k=1
                )
                print("[AI] YuNet Deep Learning Face & Expression AI Initialized.")
            except Exception as e:
                print(f"[WARN] Could not init YuNet: {e}")
                self.detector = None
        else:
            self.detector = None

    def _init_mediapipe(self):
        """Initializes optional MediaPipe FaceLandmarker for geometric 3D landmarks."""
        if not HAS_MEDIAPIPE:
            print("[AI] MediaPipe not installed; using YuNet landmarks + contrast tracking.")
            self.mp_landmarker = None
            return

        if not os.path.exists(self.mp_model_path):
            print(f"[WARN] MediaPipe model task file not found at {self.mp_model_path}")
            self.mp_landmarker = None
            return

        try:
            base_options = mp_python.BaseOptions(model_asset_path=self.mp_model_path)
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.mp_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            print("[AI] MediaPipe FaceLandmarker (Geometric EAR) Initialized.")
        except Exception as e:
            print(f"[WARN] Could not init MediaPipe FaceLandmarker: {e}")
            self.mp_landmarker = None

    @staticmethod
    def calculate_ear(landmarks_pts):
        """Calculates Eye Aspect Ratio (EAR) from 6 eye points."""
        v1 = math.hypot(landmarks_pts[1][0] - landmarks_pts[5][0], landmarks_pts[1][1] - landmarks_pts[5][1])
        v2 = math.hypot(landmarks_pts[2][0] - landmarks_pts[4][0], landmarks_pts[2][1] - landmarks_pts[4][1])
        h = math.hypot(landmarks_pts[0][0] - landmarks_pts[3][0], landmarks_pts[0][1] - landmarks_pts[3][1])
        if h < 1e-4:
            return 0.0
        return (v1 + v2) / (2.0 * h)

    @staticmethod
    def _extract_norm_patch(gray_frame, x1, y1, x2, y2, size=(28, 28)):
        """Extracts a blurred, brightness-normalized grayscale ROI patch."""
        h, w = gray_frame.shape
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(w, int(x2)), min(h, int(y2))
        if cx2 - cx1 < 6 or cy2 - cy1 < 6:
            return None, None
        patch = cv2.resize(gray_frame[cy1:cy2, cx1:cx2], size, interpolation=cv2.INTER_AREA)
        patch = cv2.GaussianBlur(patch, (3, 3), 0).astype(np.float32)
        mean_val = float(np.mean(patch))
        if mean_val > 1.0:
            patch = patch - mean_val  # Zero-mean reduces global lighting flicker
        return patch, (cx1, cy1, cx2, cy2)

    @staticmethod
    def _patch_motion(prev_patch, curr_patch):
        """Returns smoothed mean absolute pixel change between consecutive ROI patches."""
        if prev_patch is None or curr_patch is None:
            return 0.0
        return float(np.mean(np.abs(curr_patch - prev_patch)))

    def start_camera(self):
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                self.cap = None
                return False
            return True
        except Exception:
            self.cap = None
            return False

    def release(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
            self.cap = None

    def process_frame(self, frame=None):
        """Processes a webcam frame and returns (annotated_frame, telemetry_dict)."""
        now = time.time()

        if frame is None:
            if self.cap is None or not self.cap.isOpened():
                if not self.start_camera():
                    return self._generate_synthetic_subject(now)

            ret, frame = self.cap.read()
            if not ret or frame is None:
                return self._generate_synthetic_subject(now)

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.detector is None:
            return self._generate_synthetic_subject(now)

        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)

        raw_contrast = None
        if faces is not None and len(faces) > 0:
            self.face_detected = True
            face = faces[0]
            fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])

            # YuNet 5 keypoints: right eye, left eye, nose, right mouth corner, left mouth corner
            re_x, re_y = int(face[4]), int(face[5])
            le_x, le_y = int(face[6]), int(face[7])
            nose_x, nose_y = int(face[8]), int(face[9])
            rm_x, rm_y = int(face[10]), int(face[11])
            lm_x, lm_y = int(face[12]), int(face[13])

            # Face bounding box & keypoint overlays
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 240, 200), 2)
            cv2.putText(
                frame, "SUBJECT TRACKED (YuNet AI)", (fx, max(20, fy - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 240, 200), 1
            )
            cv2.circle(frame, (nose_x, nose_y), 3, (255, 200, 0), -1)
            cv2.circle(frame, (rm_x, rm_y), 3, (167, 139, 250), -1)
            cv2.circle(frame, (lm_x, lm_y), 3, (167, 139, 250), -1)
            cv2.line(frame, (rm_x, rm_y), (lm_x, lm_y), (167, 139, 250), 1)

            # Scale-invariant expression metrics
            iod = max(12.0, math.hypot(le_x - re_x, le_y - re_y))
            mouth_w = math.hypot(lm_x - rm_x, lm_y - rm_y)
            mouth_asym = abs(lm_y - rm_y)
            mouth_mid_y = (lm_y + rm_y) / 2.0

            self.mouth_width_ratio = 0.6 * self.mouth_width_ratio + 0.4 * (mouth_w / iod)
            self.mouth_asymmetry = 0.6 * self.mouth_asymmetry + 0.4 * (mouth_asym / iod)
            self.mouth_nose_ratio = 0.6 * self.mouth_nose_ratio + 0.4 * ((mouth_mid_y - nose_y) / iod)

            # Order eye coordinates by image X (left-most eye vs right-most eye)
            if re_x <= le_x:
                img_l_x, img_l_y = re_x, re_y
                img_r_x, img_r_y = le_x, le_y
            else:
                img_l_x, img_l_y = le_x, le_y
                img_r_x, img_r_y = re_x, re_y

            self.head_tilt_deg = math.degrees(math.atan2(img_r_y - img_l_y, max(1.0, img_r_x - img_l_x)))

            # Temple ROIs (lateral to outer eye corners) & Brow/Glabella ROI
            lt_patch, lt_box = self._extract_norm_patch(
                gray_full,
                img_l_x - 0.58 * iod, img_l_y - 0.25 * iod,
                img_l_x - 0.16 * iod, img_l_y + 0.25 * iod,
            )
            rt_patch, rt_box = self._extract_norm_patch(
                gray_full,
                img_r_x + 0.16 * iod, img_r_y - 0.25 * iod,
                img_r_x + 0.58 * iod, img_r_y + 0.25 * iod,
            )
            eye_mid_x = (img_l_x + img_r_x) / 2.0
            eye_mid_y = (img_l_y + img_r_y) / 2.0
            brow_patch, brow_box = self._extract_norm_patch(
                gray_full,
                eye_mid_x - 0.32 * iod, eye_mid_y - 0.42 * iod,
                eye_mid_x + 0.32 * iod, eye_mid_y - 0.08 * iod,
            )

            if lt_box is not None:
                cv2.rectangle(frame, (lt_box[0], lt_box[1]), (lt_box[2], lt_box[3]), (103, 232, 249), 1)
                m_l = self._patch_motion(self._prev_left_temple_patch, lt_patch)
                self.left_temple_motion = 0.65 * self.left_temple_motion + 0.35 * m_l
                self._prev_left_temple_patch = lt_patch
            if rt_box is not None:
                cv2.rectangle(frame, (rt_box[0], rt_box[1]), (rt_box[2], rt_box[3]), (103, 232, 249), 1)
                m_r = self._patch_motion(self._prev_right_temple_patch, rt_patch)
                self.right_temple_motion = 0.65 * self.right_temple_motion + 0.35 * m_r
                self._prev_right_temple_patch = rt_patch
            if brow_box is not None:
                cv2.rectangle(frame, (brow_box[0], brow_box[1]), (brow_box[2], brow_box[3]), (251, 191, 36), 1)
                # Brow furrow combines crease sharpness (Sobel X gradient) + brow motion
                sobel_x = cv2.Sobel(brow_patch, cv2.CV_32F, 1, 0, ksize=3)
                furrow_energy = float(np.mean(np.abs(sobel_x)))
                brow_motion = self._patch_motion(self._prev_brow_patch, brow_patch)
                self.brow_furrow_score = 0.7 * self.brow_furrow_score + 0.3 * (furrow_energy * 0.4 + brow_motion)
                self._prev_brow_patch = brow_patch

            self.temple_motion_score = (self.left_temple_motion + self.right_temple_motion) / 2.0

            # Eye ROI & pupil / contrast extraction
            eye_ratios = []
            eye_contrasts = []
            for (ex, ey) in [(re_x, re_y), (le_x, le_y)]:
                cv2.circle(frame, (ex, ey), 4, (0, 255, 255), -1)
                pad_w, pad_h = 24, 16
                x1, y1 = max(0, ex - pad_w), max(0, ey - pad_h)
                x2, y2 = min(w, ex + pad_w), min(h, ey + pad_h)
                if x2 > x1 and y2 > y1:
                    gray_patch = gray_full[y1:y2, x1:x2]
                    min_val, _, min_loc, _ = cv2.minMaxLoc(gray_patch)
                    pupil_x = x1 + min_loc[0]
                    pupil_y = y1 + min_loc[1]
                    cv2.circle(frame, (pupil_x, pupil_y), 3, (0, 0, 255), -1)

                    eye_ratios.append((pupil_x - x1) / float(x2 - x1))
                    avg_intensity = float(np.mean(gray_patch))
                    eye_contrasts.append(avg_intensity - float(min_val))

            if eye_contrasts:
                raw_contrast = sum(eye_contrasts) / len(eye_contrasts)
                self.last_raw_contrast = raw_contrast
                self._update_calibration(raw_contrast)

            if eye_ratios and not self.is_eye_closed:
                avg_eye_ratio = sum(eye_ratios) / len(eye_ratios)
                self.gaze_ratio = self.gaze_ratio * 0.65 + avg_eye_ratio * 0.35

                if self.gaze_ratio > 0.58:
                    detected_gaze = "RIGHT"
                elif self.gaze_ratio < 0.42:
                    detected_gaze = "LEFT"
                else:
                    detected_gaze = "CENTER"

                if detected_gaze != "CENTER":
                    if self.active_glance == detected_gaze:
                        if now - self.glance_start_time > 0.18:
                            self.current_gaze = detected_gaze
                    else:
                        self.active_glance = detected_gaze
                        self.glance_start_time = now
                else:
                    self.active_glance = None
                    self.current_gaze = "CENTER"
        else:
            self.face_detected = False
            self.current_gaze = "CENTER"
            self._prev_left_temple_patch = None
            self._prev_right_temple_patch = None
            self._prev_brow_patch = None

        # Optional MediaPipe geometric EAR
        ear_detected = False
        avg_ear = None
        if self.mp_landmarker is not None and self.face_detected:
            try:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                mp_result = self.mp_landmarker.detect(mp_image)
                if mp_result.face_landmarks and len(mp_result.face_landmarks) > 0:
                    landmarks = mp_result.face_landmarks[0]
                    right_pts = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in self.RIGHT_EYE_INDICES]
                    left_pts = [(landmarks[idx].x * w, landmarks[idx].y * h) for idx in self.LEFT_EYE_INDICES]
                    avg_ear = (self.calculate_ear(right_pts) + self.calculate_ear(left_pts)) / 2.0
                    self.current_ear = avg_ear
                    self.smoothed_ear = 0.65 * self.smoothed_ear + 0.35 * avg_ear
                    ear_detected = True
                    for pt in right_pts + left_pts:
                        cv2.circle(frame, (int(pt[0]), int(pt[1])), 1, (0, 255, 180), -1)
            except Exception:
                ear_detected = False

        # Instantaneous closure decision
        frame_is_closed = None
        if ear_detected and avg_ear is not None:
            thresh = self.ear_open_thresh if self.is_eye_closed else self.ear_close_thresh
            frame_is_closed = self.smoothed_ear < thresh
        elif raw_contrast is not None:
            thresh = self.contrast_open_thresh if self.is_eye_closed else self.contrast_close_thresh
            frame_is_closed = raw_contrast < thresh

        # Multi-frame blink state machine
        if frame_is_closed is True:
            self.raw_closed_frames += 1
            self.raw_open_frames = 0
        elif frame_is_closed is False:
            self.raw_open_frames += 1
            self.raw_closed_frames = 0
        else:
            self.raw_closed_frames = 0
            self.raw_open_frames = 0
            if self.is_eye_closed:
                self.is_eye_closed = False
                self.current_blink_duration = 0.0

        if not self.is_eye_closed:
            if self.raw_closed_frames >= self.blink_consecutive_frames_req:
                if (now - self.last_blink_time) >= self.blink_debounce_sec:
                    self.is_eye_closed = True
                    self.closure_start_time = now
                    self.current_blink_duration = 0.0
        else:
            self.current_blink_duration = max(0.0, now - self.closure_start_time)
            if self.raw_open_frames >= self.open_consecutive_frames_req:
                self.is_eye_closed = False
                closure_dur = max(0.0, now - self.closure_start_time)
                self.last_completed_blink_duration = closure_dur
                self.current_blink_duration = 0.0

                if self.min_intentional_blink_sec <= closure_dur <= 2.5:
                    self._blink_timestamps.append(now)
                self.last_blink_time = now

        # Prune blink timestamps older than 60s
        while self._blink_timestamps and (now - self._blink_timestamps[0]) > 60.0:
            self._blink_timestamps.popleft()
        self.blink_rate_per_min = float(len(self._blink_timestamps))
        self.blink_detected = self.is_eye_closed

        # Draw clean diagnostic HUD on frame
        eye_state_str = "CLOSED" if self.is_eye_closed else "OPEN"
        eye_col = (0, 120, 255) if self.is_eye_closed else (0, 255, 160)
        cal_status = "CALIBRATED" if self.calibration_complete else f"CAL {len(self.calibration_samples)}/{self.calibration_samples_required}"
        cv2.putText(frame, f"EYE: {eye_state_str} | GAZE: {self.current_gaze}", (16, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, eye_col, 2)
        cv2.putText(frame, f"TEMPLE MOTION: {self.temple_motion_score:.2f} | BROW: {self.brow_furrow_score:.2f}",
                    (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (103, 232, 249), 1)
        cv2.putText(frame, f"MOUTH RATIO: {self.mouth_width_ratio:.2f} | ASYM: {self.mouth_asymmetry:.2f}",
                    (16, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 210, 220), 1)
        cv2.putText(frame, f"STATUS: {cal_status} | BLINKS/MIN: {int(self.blink_rate_per_min)}",
                    (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 190, 200), 1)

        if self.blink_detected:
            cv2.putText(frame, f"BLINK ({self.current_blink_duration:.2f}s)", (16, 122),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (167, 139, 250), 2)

        disp_dur = self.current_blink_duration if self.is_eye_closed else self.last_completed_blink_duration
        return frame, {
            "gaze": self.current_gaze,
            "gaze_ratio": round(float(self.gaze_ratio), 3),
            "blink": self.blink_detected,
            "blink_duration": round(float(disp_dur), 3),
            "face_detected": self.face_detected,
            "ear": round(float(self.smoothed_ear if ear_detected else 0.0), 3),
            "eye_contrast": round(float(self.last_raw_contrast), 2),
            "blink_rate_per_min": round(float(self.blink_rate_per_min), 1),
            "temple_motion": round(float(self.temple_motion_score), 3),
            "left_temple_motion": round(float(self.left_temple_motion), 3),
            "right_temple_motion": round(float(self.right_temple_motion), 3),
            "brow_furrow": round(float(self.brow_furrow_score), 3),
            "mouth_width_ratio": round(float(self.mouth_width_ratio), 3),
            "mouth_asymmetry": round(float(self.mouth_asymmetry), 3),
            "mouth_nose_ratio": round(float(self.mouth_nose_ratio), 3),
            "head_tilt_deg": round(float(self.head_tilt_deg), 2),
            "timestamp": now,
        }

    def _generate_synthetic_subject(self, now):
        """Generates a synthetic face preview when no physical webcam is available."""
        frame = np.zeros((360, 480, 3), dtype=np.uint8)
        frame[:, :] = (16, 18, 24)

        cv2.ellipse(frame, (240, 180), (105, 135), 0, 0, 360, (55, 70, 85), 2)
        cycle = int(now * 1.4) % 8
        offset_x = -12 if cycle in (1, 2) else (12 if cycle in (5, 6) else 0)
        sim_gaze = "LEFT" if offset_x < 0 else ("RIGHT" if offset_x > 0 else "CENTER")

        for eye_x in (190, 290):
            cv2.ellipse(frame, (eye_x, 160), (26, 13), 0, 0, 360, (190, 200, 210), -1)
            cv2.circle(frame, (eye_x + offset_x, 160), 8, (30, 35, 45), -1)
            cv2.circle(frame, (eye_x + offset_x, 160), 3, (103, 232, 249), -1)

        # Highlight temple scan zones
        cv2.rectangle(frame, (128, 138), (156, 182), (103, 232, 249), 1)
        cv2.rectangle(frame, (324, 138), (352, 182), (103, 232, 249), 1)
        cv2.line(frame, (210, 245), (270, 245), (167, 139, 250), 2)

        cv2.putText(frame, "EXPRESSION & TEMPLE SCANNER [NO WEBCAM]", (18, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (103, 232, 249), 1)
        cv2.putText(frame, "Connect a webcam for live facial & temple scanning", (18, 338),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 145, 160), 1)

        return frame, {
            "gaze": sim_gaze,
            "gaze_ratio": round(0.50 + (offset_x / 50.0), 3),
            "blink": False,
            "blink_duration": 0.0,
            "face_detected": False,
            "ear": 0.0,
            "eye_contrast": 0.0,
            "blink_rate_per_min": 0.0,
            "temple_motion": 0.0,
            "left_temple_motion": 0.0,
            "right_temple_motion": 0.0,
            "brow_furrow": 0.0,
            "mouth_width_ratio": 0.0,
            "mouth_asymmetry": 0.0,
            "mouth_nose_ratio": 0.0,
            "head_tilt_deg": 0.0,
            "timestamp": now,
        }
