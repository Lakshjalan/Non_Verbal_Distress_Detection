"""Diagnostic 4-panel visual plotting for loudness, pitch, frequency, and voice pattern."""

import os
import numpy as np

from .analyzer import VoiceAnalysisResult


def save_analysis_plot(result: VoiceAnalysisResult, output_path: str) -> str:
    """
    Renders a 4-panel visual chart showing:
      1. Waveform & Loudness (dBFS) envelope with VAD highlights
      2. Pitch (F0) contour over time
      3. Average Speech Frequency Spectrum & Band Energy
      4. Voice Pattern MFCC Profile (mean +/- std)
    """
    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Plotting requires 'matplotlib'. Install it with: pip install matplotlib"
        ) from exc

    audio = result.audio
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    title_name = os.path.basename(audio.source_path) or audio.source_path
    fig.suptitle(
        f"Voice Analysis: {title_name}  |  {result.loudness.loudness_label}  |  "
        f"Median Pitch: {result.pitch.median_pitch_hz:.1f} Hz",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.grid(True, color="#334155", alpha=0.45, linestyle="--", linewidth=0.6)

    # Panel 1: Loudness Envelope & Speech Activity
    ax1 = axes[0, 0]
    if len(audio.frame_times) > 0:
        ax1.plot(audio.frame_times, audio.frame_dbfs, color="#38bdf8", linewidth=1.4, label="Frame dBFS")
        active_t = audio.frame_times[audio.speech_mask]
        active_db = audio.frame_dbfs[audio.speech_mask]
        if len(active_t) > 0:
            ax1.scatter(active_t, active_db, color="#22c55e", s=8, alpha=0.75, label="Active Speech")
        ax1.axhline(result.loudness.active_dbfs, color="#f59e0b", linestyle="--", linewidth=1.1, label=f"Active Mean ({result.loudness.active_dbfs:.1f} dBFS)")
        ax1.axhline(audio.noise_floor_dbfs, color="#94a3b8", linestyle=":", linewidth=1.0, label=f"Noise Floor ({audio.noise_floor_dbfs:.1f} dBFS)")
    ax1.set_title(f"1. Voice Loudness — {result.loudness.loudness_label}", color="#f1f5f9", fontsize=11, pad=8)
    ax1.set_xlabel("Time (s)", color="#94a3b8")
    ax1.set_ylabel("Level (dBFS)", color="#94a3b8")
    ax1.legend(loc="lower right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 2: Pitch F0 Contour
    ax2 = axes[0, 1]
    p = result.pitch
    if p.has_pitch and len(p.frame_times) > 0:
        voiced = p.f0_contour_hz > 0
        ax2.scatter(p.frame_times[voiced], p.f0_contour_hz[voiced], color="#a855f7", s=16, label="Voiced F0")
        ax2.axhline(p.median_pitch_hz, color="#e879f9", linestyle="--", linewidth=1.2, label=f"Median ({p.median_pitch_hz:.1f} Hz)")
        ax2.set_ylim(max(40.0, p.min_pitch_hz * 0.75), min(500.0, p.max_pitch_hz * 1.25))
    else:
        ax2.text(0.5, 0.5, "No Voiced Pitch Detected", transform=ax2.transAxes, ha="center", va="center", color="#94a3b8")
    ax2.set_title(f"2. Voice Pitch — {p.pitch_level}", color="#f1f5f9", fontsize=11, pad=8)
    ax2.set_xlabel("Time (s)", color="#94a3b8")
    ax2.set_ylabel("Fundamental Frequency (Hz)", color="#94a3b8")
    if p.has_pitch:
        ax2.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 3: Frequency Spectrum
    ax3 = axes[1, 0]
    f = result.frequency
    if f.has_signal and len(f.spectrum_freqs_hz) > 0:
        ax3.plot(f.spectrum_freqs_hz, f.spectrum_db, color="#fb923c", linewidth=1.3, label="Avg Speech Spectrum")
        ax3.axvline(f.dominant_freq_hz, color="#facc15", linestyle="--", linewidth=1.1, label=f"Dominant ({f.dominant_freq_hz:.0f} Hz)")
        ax3.axvline(f.spectral_centroid_hz, color="#38bdf8", linestyle=":", linewidth=1.2, label=f"Centroid ({f.spectral_centroid_hz:.0f} Hz)")
        ax3.set_xlim(0, min(8000, audio.sample_rate / 2.0))
    ax3.set_title(f"3. Voice Frequency — {f.frequency_profile}", color="#f1f5f9", fontsize=11, pad=8)
    ax3.set_xlabel("Frequency (Hz)", color="#94a3b8")
    ax3.set_ylabel("Power (dB)", color="#94a3b8")
    if f.has_signal:
        ax3.legend(loc="upper right", fontsize=8, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    # Panel 4: Voice Pattern (MFCC Spectral-Timbral Envelope + Cadence Stats)
    ax4 = axes[1, 1]
    vp = result.voice_pattern
    if vp.has_pattern:
        idx = np.arange(1, len(vp.mfcc_mean))
        vals = np.array(vp.mfcc_mean[1:])
        stds = np.array(vp.mfcc_std[1:])
        colors = ["#34d399" if v >= 0 else "#f87171" for v in vals]
        ax4.bar(idx, vals, yerr=stds, color=colors, ecolor="#94a3b8", capsize=3, alpha=0.85)
        ax4.axhline(0, color="#64748b", linewidth=0.8)
        ax4.set_xticks(idx)
        ax4.set_xticklabels([str(i + 1) for i in idx])
        ymin, ymax = ax4.get_ylim()
        ax4.set_ylim(ymin, ymax + max(4.0, (ymax - ymin) * 0.22))
        ax4.text(
            0.03,
            0.93,
            f"Cadence: {vp.cadence_label} ({vp.cadence_bursts_per_sec:.2f}/s)\n"
            f"Activity: {vp.speech_activity_pct:.1f}% | Bursts: {vp.speech_burst_count} | Pauses: {vp.pause_count}",
            transform=ax4.transAxes,
            va="top",
            color="#e2e8f0",
            fontsize=8.5,
            bbox={"facecolor": "#0f172a", "edgecolor": "#334155", "alpha": 0.85, "boxstyle": "round,pad=0.35"},
        )
    ax4.set_title("4. Voice Pattern — Timbral MFCCs (2-13) & Cadence", color="#f1f5f9", fontsize=11, pad=8)
    ax4.set_xlabel("MFCC Coefficient Index", color="#94a3b8")
    ax4.set_ylabel("Mean Value (+/- Std)", color="#94a3b8")

    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return os.path.abspath(output_path)
