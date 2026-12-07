"""CLI and interactive runner for Voice Analyzer."""

import argparse
import glob
import json
import os
import sys

# Allow running directly as `python voice_analyzer/run_analysis.py` or `python -m voice_analyzer.run_analysis`
if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from voice_analyzer.analyzer import VoiceAnalyzer, format_report
from voice_analyzer.visualizer import save_analysis_plot
from voice_analyzer.voice_pattern import save_pattern_profile


def _collect_audio_files(folder: str) -> list[str]:
    exts = (".wav", ".flac", ".ogg", ".mp3", ".m4a")
    matches = []
    for path in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
        if os.path.isfile(path) and os.path.splitext(path)[1].lower() in exts:
            matches.append(path)
    return sorted(matches)


def _run_batch(analyzer: VoiceAnalyzer, folder: str, as_json: bool) -> int:
    files = _collect_audio_files(folder)
    if not files:
        print(f"No audio files found in: {folder}")
        return 1

    if as_json:
        rows = [analyzer.analyze_file(f).to_dict(include_vectors=False) for f in files]
        print(json.dumps(rows, indent=2))
        return 0

    print(
        f"{'File':<36} {'Loudness':<22} {'dBFS':>7} {'Pitch(Hz)':>10} "
        f"{'DomFreq':>9} {'Centroid':>9} {'Cadence':<24}"
    )
    print("-" * 124)
    for f in files:
        res = analyzer.analyze_file(f)
        rel = os.path.relpath(f, folder)
        if len(rel) > 34:
            rel = "..." + rel[-31:]
        pitch_str = f"{res.pitch.median_pitch_hz:.1f}" if res.pitch.has_pitch else "Unvoiced"
        print(
            f"{rel:<36} {res.loudness.loudness_label:<22} {res.loudness.active_dbfs:>7.1f} "
            f"{pitch_str:>10} {res.frequency.dominant_freq_hz:>8.0f}Hz "
            f"{res.frequency.spectral_centroid_hz:>8.0f}Hz {res.voice_pattern.cadence_label:<24}"
        )
    return 0


def _interactive_menu(analyzer: VoiceAnalyzer) -> int:
    while True:
        print("\n" + "=" * 54)
        print("  VOICE ANALYZER (Loudness | Pitch | Frequency | Pattern)")
        print("=" * 54)
        print("  1. Analyze an audio file")
        print("  2. Record live from microphone & analyze")
        print("  3. Compare voice patterns of two audio files")
        print("  4. Batch scan a folder of audio files")
        print("  5. Exit")

        choice = input("\nSelect option (1-5): ").strip()
        if choice == "1":
            path = input("Enter audio file path: ").strip().strip('"').strip("'")
            if not path or not os.path.exists(path):
                print(f"[ERROR] File not found: {path}")
                continue
            res = analyzer.analyze_file(path)
            print("\n" + format_report(res))
        elif choice == "2":
            dur_raw = input("Recording duration in seconds [5]: ").strip()
            dur = float(dur_raw) if dur_raw else 5.0
            print(f"Recording for {dur:.1f}s — speak into your microphone...")
            try:
                res = analyzer.analyze_microphone(duration_sec=dur)
                print("\n" + format_report(res))
            except Exception as exc:
                print(f"[ERROR] Microphone capture failed: {exc}")
        elif choice == "3":
            fa = input("First audio file path: ").strip().strip('"').strip("'")
            fb = input("Second audio file path: ").strip().strip('"').strip("'")
            if not (os.path.exists(fa) and os.path.exists(fb)):
                print("[ERROR] One or both files do not exist.")
                continue
            comp = analyzer.compare_files(fa, fb)
            print("\n" + json.dumps(comp, indent=2))
        elif choice == "4":
            folder = input("Folder path: ").strip().strip('"').strip("'")
            if not os.path.isdir(folder):
                print(f"[ERROR] Folder not found: {folder}")
                continue
            _run_batch(analyzer, folder, as_json=False)
        elif choice == "5":
            return 0
        else:
            print("Invalid choice.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze voice loudness, pitch, frequency, and voice pattern."
    )
    parser.add_argument("file", nargs="?", help="Path to an audio file (.wav, etc.) to analyze")
    parser.add_argument("--mic", action="store_true", help="Record live from microphone and analyze")
    parser.add_argument("--duration", type=float, default=5.0, help="Mic recording duration in seconds")
    parser.add_argument("--save-wav", help="Optional path to save recorded mic audio as .wav")
    parser.add_argument("--batch", help="Analyze all audio files inside a directory")
    parser.add_argument("--compare", nargs=2, metavar=("FILE_A", "FILE_B"), help="Compare two audio files")
    parser.add_argument("--plot", help="Save a 4-panel diagnostic PNG chart to this path")
    parser.add_argument("--save-profile", help="Save JSON voice pattern profile to this path")
    parser.add_argument("--json", action="store_true", help="Output structured JSON instead of text report")
    parser.add_argument("--include-contours", action="store_true", help="Include per-frame pitch contours in JSON")

    args = parser.parse_args(argv)
    analyzer = VoiceAnalyzer()

    if args.batch:
        return _run_batch(analyzer, args.batch, as_json=args.json)

    if args.compare:
        comp = analyzer.compare_files(args.compare[0], args.compare[1])
        print(json.dumps(comp, indent=2))
        return 0

    if args.mic:
        res = analyzer.analyze_microphone(duration_sec=args.duration, save_path=args.save_wav)
    elif args.file:
        res = analyzer.analyze_file(args.file)
    else:
        return _interactive_menu(analyzer)

    if args.plot:
        out = save_analysis_plot(res, args.plot)
        if not args.json:
            print(f"[PLOT SAVED] {out}")

    if args.save_profile:
        save_pattern_profile(res.to_dict(include_contours=args.include_contours, include_vectors=True), args.save_profile)
        if not args.json:
            print(f"[PROFILE SAVED] {args.save_profile}")

    if args.json:
        print(json.dumps(res.to_dict(include_contours=args.include_contours), indent=2))
    else:
        print(format_report(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
