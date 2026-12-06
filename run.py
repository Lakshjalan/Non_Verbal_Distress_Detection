#!/usr/bin/env python3
"""Launcher for Distress Monitor."""

import os
import sys

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)

import app

if __name__ == "__main__":
    app.start_background_workers()
    print("=" * 64)
    print("DISTRESS MONITOR (COMPUTER VISION)")
    print("Monitor Dashboard : http://127.0.0.1:5000")
    print("Dataset Output    : ./data/*.csv")
    print("=" * 64)
    app.app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
