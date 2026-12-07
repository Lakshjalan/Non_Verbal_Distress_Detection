/**
 * Distress Monitor — Dashboard Logic
 * Polls facial expression, movement features, voice analyzer telemetry, and dataset recording state.
 */
document.addEventListener("DOMContentLoaded", () => {
  const hudClock = document.getElementById("hud-clock");
  const dotFaceStatus = document.getElementById("dot-face-status");
  const valFaceStatus = document.getElementById("val-face-status");
  const dotMicStatus = document.getElementById("dot-mic-status");
  const valMicStatus = document.getElementById("val-mic-status");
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

  // Voice analyzer readouts & controls
  const btnToggleMic = document.getElementById("btn-toggle-mic");
  const btnUploadAudio = document.getElementById("btn-upload-audio");
  const inputAudioFile = document.getElementById("input-audio-file");
  const voiceStatusStrip = document.getElementById("voice-status-strip");
  const voiceStatusText = document.getElementById("voice-status-text");
  const voiceCanvas = document.getElementById("voiceCanvas");
  const voiceCtx = voiceCanvas.getContext("2d");
  const voiceLevelTag = document.getElementById("voice-level-tag");
  const valVoiceLoudness = document.getElementById("val-voice-loudness");
  const valVoiceDbfs = document.getElementById("val-voice-dbfs");
  const valVoicePitch = document.getElementById("val-voice-pitch");
  const valVoicePitchSub = document.getElementById("val-voice-pitch-sub");
  const valVoiceFreq = document.getElementById("val-voice-freq");
  const valVoiceFreqSub = document.getElementById("val-voice-freq-sub");
  const valVoiceCadence = document.getElementById("val-voice-cadence");
  const valVoicePatternSub = document.getElementById("val-voice-pattern-sub");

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
  let audioWaveform = new Array(64).fill(0);
  let audioActiveOnServer = false;
  let audioSource = "STANDBY";
  let localAudioNotice = "";
  let localAudioNoticeUntil = 0;

  function setLocalNotice(msg, ms = 4500) {
    localAudioNotice = msg;
    localAudioNoticeUntil = Date.now() + ms;
    voiceStatusText.textContent = msg;
  }

  // Browser microphone Web Audio state
  let browserMicActive = false;
  let mediaStream = null;
  let audioCtx = null;
  let processorNode = null;
  let sourceNode = null;
  let muteGainNode = null;
  let pcmChunkQueue = [];
  let pcmSampleCount = 0;

  setInterval(() => {
    hudClock.textContent = new Date().toTimeString().split(" ")[0];
  }, 1000);

  function renderVoiceMeter() {
    const w = voiceCanvas.width;
    const h = voiceCanvas.height;
    voiceCtx.fillStyle = "#0e0e0e";
    voiceCtx.fillRect(0, 0, w, h);

    voiceCtx.strokeStyle = "rgba(68, 71, 72, 0.25)";
    voiceCtx.lineWidth = 1;
    for (let y = 21; y < h; y += 21) {
      voiceCtx.beginPath();
      voiceCtx.moveTo(0, y);
      voiceCtx.lineTo(w, y);
      voiceCtx.stroke();
    }

    const n = audioWaveform.length || 64;
    const slotW = w / n;
    const barW = Math.max(3, slotW - 3);
    for (let i = 0; i < n; i++) {
      const level = Math.max(0, Math.min(100, Number(audioWaveform[i] || 0)));
      const barH = Math.max(2, (level / 100) * (h - 14));
      const x = i * slotW + 1.5;
      const y = h - barH - 4;
      voiceCtx.fillStyle = level > 65 ? "#f87171" : (level > 30 ? "#67e8f9" : "#4ade80");
      if (level < 2) voiceCtx.fillStyle = "rgba(142, 145, 146, 0.35)";
      voiceCtx.fillRect(x, y, barW, barH);
    }

    requestAnimationFrame(renderVoiceMeter);
  }
  requestAnimationFrame(renderVoiceMeter);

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

    // Voice analyzer telemetry
    audioActiveOnServer = !!data.audio_active;
    audioSource = data.audio_source || "STANDBY";
    const isLiveMic = browserMicActive || audioActiveOnServer;
    const isFile = audioSource === "FILE";

    if (browserMicActive) {
      dotMicStatus.className = "pill-dot dot-online";
      valMicStatus.textContent = "LIVE (BROWSER)";
    } else if (audioSource === "SERVER_MIC" && audioActiveOnServer) {
      dotMicStatus.className = "pill-dot dot-online";
      valMicStatus.textContent = "LIVE (SERVER)";
    } else if (isFile) {
      dotMicStatus.className = "pill-dot dot-warning";
      valMicStatus.textContent = "FILE";
    } else {
      dotMicStatus.className = "pill-dot";
      valMicStatus.textContent = "STANDBY";
    }

    btnToggleMic.textContent = isLiveMic ? "STOP MIC" : "START MIC";
    btnToggleMic.classList.toggle("active-online", isLiveMic);

    voiceStatusStrip.classList.toggle("strip-live", isLiveMic);
    voiceStatusStrip.classList.toggle("strip-file", !isLiveMic && isFile);
    if (localAudioNotice && Date.now() < localAudioNoticeUntil) {
      voiceStatusText.textContent = localAudioNotice;
    } else if (data.audio_error) {
      voiceStatusText.textContent = data.audio_error;
    } else if (isFile && data.audio_file_name) {
      voiceStatusText.textContent = `FILE (${data.audio_file_name}): ${data.voice_pattern_summary || "Analyzed"}`;
    } else if (isLiveMic) {
      voiceStatusText.textContent = `${valMicStatus.textContent}: ${data.voice_pattern_summary || "Listening..."}`;
    } else {
      voiceStatusText.textContent = data.voice_pattern_summary || "Microphone standby. Start mic or analyze a WAV file.";
    }

    if (Array.isArray(data.audio_waveform) && data.audio_waveform.length > 0) {
      audioWaveform = data.audio_waveform;
    }

    const soundActive = !!data.audio_sound_detected;
    voiceLevelTag.textContent = soundActive ? "VOICE ACTIVE" : "SILENT";
    voiceLevelTag.classList.toggle("level-active", soundActive);

    valVoiceLoudness.textContent = data.voice_loudness_label || "Silent";
    const dbfsVal = Number(data.voice_active_dbfs ?? -100).toFixed(1);
    const scoreVal = Math.round(Number(data.voice_loudness_score || 0));
    valVoiceDbfs.textContent = `${dbfsVal} dBFS · ${scoreVal}/100`;

    valVoicePitch.textContent = data.voice_has_pitch
      ? `${Number(data.voice_pitch_hz || 0).toFixed(1)} Hz`
      : "Unvoiced";
    valVoicePitchSub.textContent = data.voice_has_pitch
      ? `${data.voice_pitch_trend || "Steady"} · ${(data.voice_pitch_level || "").split("(")[0].trim()}`
      : (data.voice_pitch_level || "No pitched voice");

    valVoiceFreq.textContent = `${Math.round(Number(data.voice_dominant_freq_hz || 0))} Hz`;
    valVoiceFreqSub.textContent = `Centroid ${Math.round(Number(data.voice_spectral_centroid_hz || 0))} Hz`;

    valVoiceCadence.textContent = data.voice_cadence_label || "None";
    const jitter = Number(data.voice_jitter_pct || 0).toFixed(1);
    const bursts = data.voice_burst_count || 0;
    valVoicePatternSub.textContent = `Jitter ${jitter}% · ${bursts} bursts`;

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

  // Browser Microphone PCM Capture (downsampled to 16 kHz Int16 chunks)
  function downsampleTo16k(input, inputRate, targetRate = 16000) {
    if (inputRate === targetRate) return input;
    const ratio = inputRate / targetRate;
    const outLen = Math.floor(input.length / ratio);
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const start = Math.floor(i * ratio);
      const end = Math.min(input.length, Math.floor((i + 1) * ratio));
      let sum = 0;
      let count = 0;
      for (let j = start; j < end; j++) {
        sum += input[j];
        count++;
      }
      out[i] = count > 0 ? sum / count : (input[start] || 0);
    }
    return out;
  }

  function floatToInt16Base64(floatSamples) {
    const buf = new ArrayBuffer(floatSamples.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < floatSamples.length; i++) {
      const s = Math.max(-1, Math.min(1, floatSamples[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    const bytes = new Uint8Array(buf);
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(binary);
  }

  async function flushPcmChunks() {
    if (pcmSampleCount < 4000) return;
    const merged = new Float32Array(pcmSampleCount);
    let offset = 0;
    for (const part of pcmChunkQueue) {
      merged.set(part, offset);
      offset += part.length;
    }
    pcmChunkQueue = [];
    pcmSampleCount = 0;

    try {
      await fetch("/api/audio/chunk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pcm16_b64: floatToInt16Base64(merged),
          sample_rate: 16000,
        }),
      });
    } catch (e) {}
  }

  async function startBrowserMic() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLocalNotice("Browser microphone API unavailable on this origin.");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
      });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      processorNode = audioCtx.createScriptProcessor(4096, 1, 1);
      muteGainNode = audioCtx.createGain();
      muteGainNode.gain.value = 0;

      pcmChunkQueue = [];
      pcmSampleCount = 0;
      processorNode.onaudioprocess = evt => {
        if (!browserMicActive) return;
        const raw = evt.inputBuffer.getChannelData(0);
        const down = downsampleTo16k(raw, audioCtx.sampleRate, 16000);
        pcmChunkQueue.push(down);
        pcmSampleCount += down.length;
        if (pcmSampleCount >= 4000) {
          flushPcmChunks();
        }
      };

      sourceNode.connect(processorNode);
      processorNode.connect(muteGainNode);
      muteGainNode.connect(audioCtx.destination);
      browserMicActive = true;
      localAudioNotice = "";
    } catch (err) {
      await stopBrowserMic(false);
      setLocalNotice(`Mic permission/init failed: ${err.message || err}`);
    }
  }

  async function stopBrowserMic(notifyServer = true) {
    browserMicActive = false;
    pcmChunkQueue = [];
    pcmSampleCount = 0;
    if (processorNode) { try { processorNode.disconnect(); } catch (e) {} processorNode = null; }
    if (sourceNode) { try { sourceNode.disconnect(); } catch (e) {} sourceNode = null; }
    if (muteGainNode) { try { muteGainNode.disconnect(); } catch (e) {} muteGainNode = null; }
    if (audioCtx) { try { await audioCtx.close(); } catch (e) {} audioCtx = null; }
    if (mediaStream) {
      mediaStream.getTracks().forEach(t => t.stop());
      mediaStream = null;
    }
    if (notifyServer) {
      try { await fetch("/api/audio/mic/stop", { method: "POST" }); } catch (e) {}
    }
  }

  btnToggleMic.addEventListener("click", async () => {
    if (browserMicActive) {
      await stopBrowserMic(true);
      return;
    }
    if (audioActiveOnServer) {
      await fetch("/api/audio/mic/stop", { method: "POST" });
      return;
    }
    try {
      const resp = await fetch("/api/audio/mic/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (resp.ok) {
        const res = await resp.json();
        if (res.mode === "BROWSER_MIC_REQUIRED") {
          await startBrowserMic();
        }
      }
    } catch (e) {
      await startBrowserMic();
    }
  });

  btnUploadAudio.addEventListener("click", () => inputAudioFile.click());
  inputAudioFile.addEventListener("change", async () => {
    const file = inputAudioFile.files && inputAudioFile.files[0];
    if (!file) return;
    if (browserMicActive) {
      await stopBrowserMic(false);
    }
    const form = new FormData();
    form.append("file", file);
    setLocalNotice(`Analyzing ${file.name}...`, 2000);
    try {
      const resp = await fetch("/api/audio/analyze_file", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) {
        setLocalNotice(`Audio analysis error: ${data.message || resp.statusText}`);
      } else {
        localAudioNotice = "";
      }
    } catch (err) {
      setLocalNotice(`Audio upload failed: ${err.message || err}`);
    } finally {
      inputAudioFile.value = "";
    }
  });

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
