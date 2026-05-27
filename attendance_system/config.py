"""Application configuration and runtime paths."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATABASE_PATH = DATA_DIR / "attendance.db"

FACE_SAMPLES_DIR = DATA_DIR / "face_samples"
QRCODE_DIR = DATA_DIR / "qrcodes"
ENCODINGS_DIR = DATA_DIR / "encodings"
ENCODINGS_PATH = ENCODINGS_DIR / "known_faces.pkl"
EXPORT_DIR = DATA_DIR / "exports"
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
SAMPLE_STUDENTS_PATH = SAMPLE_DATA_DIR / "students_sample.csv"

DEFAULT_CAMERA_INDEX = int(os.getenv("ATTENDANCE_CAMERA_INDEX", "0"))
FACE_SAMPLE_COUNT = int(os.getenv("FACE_SAMPLE_COUNT", "12"))
FACE_SAMPLE_INTERVAL_FRAMES = int(os.getenv("FACE_SAMPLE_INTERVAL_FRAMES", "8"))
FACE_MATCH_TOLERANCE = float(os.getenv("FACE_MATCH_TOLERANCE", "0.48"))
QR_SCAN_TIMEOUT_SECONDS = int(os.getenv("QR_SCAN_TIMEOUT_SECONDS", "30"))
FACE_VERIFY_TIMEOUT_SECONDS = int(os.getenv("FACE_VERIFY_TIMEOUT_SECONDS", "30"))


def ensure_directories() -> None:
    """Create runtime directories used by the application."""

    for path in (
        DATA_DIR,
        FACE_SAMPLES_DIR,
        QRCODE_DIR,
        ENCODINGS_DIR,
        EXPORT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)
