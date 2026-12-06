/**
 * Distress Monitor — Dashboard Logic
 * Polls facial expression, movement features, and dataset recording state.
 */
document.addEventListener("DOMContentLoaded", () => {
  const hudClock = document.getElementById("hud-clock");
  const dotFaceStatus = document.getElementById("dot-face-status");
  const valFaceStatus = document.getElementById("val-face-status");
  const dotRecStatus = document.getElementById("dot-rec-status");
  const valRecStatus = document.getElementById("val-rec-status");

  // Vision & expression readouts
  const hudGazeText = document.getElementById("hud-gaze-text");
  const hudBlinkRate = document.getElementById("hud-blink-rate");
  const valTempleMotion = document.getElementById("val-temple-motion");
  const valTempleLR = document.getElementById("val-temple-lr");
  const valBrowFurrow = document.getElementById("val-brow-furrow");
  const valMouthWidth = document.getElementById("val-mouth-width");
  const valMouthAsym = document.getElementById("val-mouth-asym");
  const valEyeState = document.getElementById("val-eye-state");
  const valEyeDur = document.getElementById("val-eye-dur");
  const valHeadTilt = document.getElementById("val-head-tilt");

  // Dataset recorder
  const btnToggleRec = document.getElementById("btn-toggle-rec");
  const recSampleTag = document.getElementById("rec-sample-tag");
  const recStatusMsg = document.getElementById("rec-status-msg");
  const labelChips = document.querySelectorAll(".label-chip");
  const inputCustomLabel = document.getElementById("input-custom-label");
  const btnApplyLabel = document.getElementById("btn-apply-label");

  // Controls
  const btnResetCal = document.getElementById("btn-reset-cal");
  const btnMaximize = document.getElementById("btn-maximize-stream");
  const btnExitTheater = document.getElementById("btn-exit-theater");

  let selectedLabel = "calm";
  let isRecording = false;

  setInterval(() => {
    hudClock.textContent = new Date().toTimeString().split(" ")[0];
  }, 1000);

  async function pollTelemetry() {
    try {
      const resp = await fetch("/api/telemetry");
      if (resp.ok) {
        updateUI(await resp.json());
      }
    } catch (e) {}
    setTimeout(pollTelemetry, 80);
  }
  pollTelemetry();

  function updateUI(data) {
    // Face scan status
    const faceOk = !!data.face_detected;
    dotFaceStatus.className = faceOk ? "pill-dot dot-online" : "pill-dot dot-warning";
    valFaceStatus.textContent = faceOk ? "TRACKED" : "SEARCHING";

    // Vision features
    hudGazeText.textContent = data.current_gaze || "CENTER";
    hudBlinkRate.textContent = `${Math.round(data.blink_rate_per_min || 0)} /MIN`;

    valTempleMotion.textContent = Number(data.temple_motion || 0).toFixed(2);
    valTempleLR.textContent = `L ${Number(data.left_temple_motion || 0).toFixed(2)} / R ${Number(data.right_temple_motion || 0).toFixed(2)}`;
    valBrowFurrow.textContent = Number(data.brow_furrow || 0).toFixed(2);
    valMouthWidth.textContent = Number(data.mouth_width_ratio || 0).toFixed(2);
    valMouthAsym.textContent = `Asym ${Number(data.mouth_asymmetry || 0).toFixed(2)}`;
    valEyeState.textContent = data.blink_active ? "CLOSED" : "OPEN";
    valEyeDur.textContent = `${Number(data.blink_duration || 0).toFixed(2)}s`;
    valHeadTilt.textContent = `${Number(data.head_tilt_deg || 0).toFixed(1)}°`;

    // Recording status
    const rec = data.recording || {};
    isRecording = !!rec.recording;
    dotRecStatus.className = isRecording ? "pill-dot dot-danger" : "pill-dot";
    valRecStatus.textContent = isRecording ? `REC (${rec.label})` : "IDLE";
    recSampleTag.textContent = `${rec.sample_count || 0} SAMPLES`;
    btnToggleRec.textContent = isRecording ? "STOP RECORDING" : "START RECORDING";
    btnToggleRec.classList.toggle("active-danger", isRecording);

    if (isRecording) {
      recStatusMsg.textContent = `Recording "${rec.label}" -> ./data/${rec.file}`;
    } else if (rec.files && rec.files.length > 0) {
      const latest = rec.files[0];
      recStatusMsg.textContent = `Latest dataset: ${latest.name} (${latest.size_kb} KB) — ${rec.files.length} file(s) in ./data/`;
    }
  }

  // Dataset label selection
  function selectLabel(lbl) {
    selectedLabel = lbl.trim().toLowerCase() || "calm";
    labelChips.forEach(c => c.classList.toggle("active", c.dataset.label === selectedLabel));
    if (isRecording) {
      fetch("/api/recording/label", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label: selectedLabel }),
      });
    }
  }

  labelChips.forEach(chip => {
    chip.addEventListener("click", () => selectLabel(chip.dataset.label));
  });

  btnApplyLabel.addEventListener("click", () => {
    if (inputCustomLabel.value.trim()) {
      selectLabel(inputCustomLabel.value.trim());
    }
  });

  btnToggleRec.addEventListener("click", async () => {
    const endpoint = isRecording ? "/api/recording/stop" : "/api/recording/start";
    await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: selectedLabel }),
    });
  });

  // Recalibrate & Theater Mode
  btnResetCal.addEventListener("click", () => fetch("/api/calibration/reset", { method: "POST" }));
  btnMaximize.addEventListener("click", () => document.body.classList.toggle("stream-maximized"));
  btnExitTheater.addEventListener("click", () => document.body.classList.remove("stream-maximized"));
  window.addEventListener("keydown", e => {
    if (e.key === "Escape") document.body.classList.remove("stream-maximized");
  });
});
