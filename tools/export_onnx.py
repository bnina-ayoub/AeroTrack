#!/usr/bin/env python3
"""Unified ONNX export entry point for AeroTrack (dual-stage + single-stage exit-free baseline)."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from aerotrack.models.export_dual import main

if __name__ == "__main__":
    main()
