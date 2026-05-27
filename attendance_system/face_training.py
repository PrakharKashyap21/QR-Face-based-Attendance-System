"""Face sample capture, model training, and live face verification."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import face_recognition
import numpy as np

from .config import (
    DEFAULT_CAMERA_INDEX,
    ENCODINGS_PATH,
    FACE_MATCH_TOLERANCE,
    FACE_SAMPLE_COUNT,
    FACE_SAMPLE_INTERVAL_FRAMES,
    FACE_SAMPLES_DIR,
    FACE_VERIFY_TIMEOUT_SECONDS,
    ensure_directories,
)
from .database import AttendanceDatabase
from .exceptions import CameraError, FaceTrainingError, FaceVerificationError


@dataclass(frozen=True)
class FaceMatchResult:
    matched: bool
    confidence: float
    message: str


class FaceTrainingService:
    """Manage face image samples and known face encodings."""

    def __init__(
        self,
        database: AttendanceDatabase,
        samples_dir: Path = FACE_SAMPLES_DIR,
        encodings_path: Path = ENCODINGS_PATH,
    ) -> None:
        ensure_directories()
        self.database = database
        self.samples_dir = Path(samples_dir)
        self.encodings_path = Path(encodings_path)

    def capture_samples(
        self,
        student_id: str,
        sample_count: int = FACE_SAMPLE_COUNT,
        camera_index: int = DEFAULT_CAMERA_INDEX,
    ) -> Path:
        """Capture face samples from webcam and save them under the student ID."""

        student_dir = self.samples_dir / student_id
        student_dir.mkdir(parents=True, exist_ok=True)

        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise CameraError("Unable to open webcam for face capture.")

        captured = 0
        frame_number = 0
        start_time = time.time()
        max_duration_seconds = 90

        try:
            while captured < sample_count and time.time() - start_time < max_duration_seconds:
                ok, frame = camera.read()
                if not ok:
                    raise CameraError("Unable to read frame from webcam.")

                frame_number += 1
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                locations = face_recognition.face_locations(rgb_frame)

                for top, right, bottom, left in locations:
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 180, 80), 2)

                if locations and frame_number % FACE_SAMPLE_INTERVAL_FRAMES == 0:
                    image_path = student_dir / f"{student_id}_{captured + 1:03d}.jpg"
                    cv2.imwrite(str(image_path), frame)
                    captured += 1

                time.sleep(0.03)
        finally:
            camera.release()

        if captured == 0:
            raise FaceTrainingError("No usable face samples were captured.")
        return student_dir

    def train_all(self) -> int:
        """Encode all active students' face samples into a pickle model."""

        known_encodings: list[np.ndarray] = []
        known_student_ids: list[str] = []

        for student in self.database.list_students(active_only=True):
            student_dir = Path(student.face_image_dir)
            if not student_dir.exists():
                continue

            for image_path in sorted(student_dir.glob("*")):
                if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue

                image = face_recognition.load_image_file(str(image_path))
                locations = face_recognition.face_locations(image)
                if not locations:
                    continue

                encodings = face_recognition.face_encodings(image, known_face_locations=locations)
                if not encodings:
                    continue

                known_encodings.append(encodings[0])
                known_student_ids.append(student.student_id)

        if not known_encodings:
            raise FaceTrainingError(
                "No face encodings were generated. Capture clearer samples and retry."
            )

        self.encodings_path.parent.mkdir(parents=True, exist_ok=True)
        with self.encodings_path.open("wb") as file:
            pickle.dump(
                {
                    "encodings": known_encodings,
                    "student_ids": known_student_ids,
                    "trained_at": datetime.now().isoformat(timespec="seconds"),
                },
                file,
            )
        return len(known_encodings)

    def load_known_faces(self) -> tuple[list[np.ndarray], list[str]]:
        if not self.encodings_path.exists():
            raise FaceVerificationError(
                "No trained face model found. Register a student or retrain faces first."
            )

        with self.encodings_path.open("rb") as file:
            data = pickle.load(file)

        encodings = data.get("encodings", [])
        student_ids = data.get("student_ids", [])
        if not encodings or not student_ids:
            raise FaceVerificationError("The trained face model is empty.")
        return encodings, student_ids

    def verify_live(
        self,
        expected_student_id: str,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        timeout_seconds: int = FACE_VERIFY_TIMEOUT_SECONDS,
        tolerance: float = FACE_MATCH_TOLERANCE,
    ) -> FaceMatchResult:
        """Verify that the live face belongs to the expected student."""

        known_encodings, known_student_ids = self.load_known_faces()
        target_encodings = [
            encoding
            for encoding, student_id in zip(known_encodings, known_student_ids)
            if student_id == expected_student_id
        ]
        if not target_encodings:
            raise FaceVerificationError(
                f"No trained face encodings found for {expected_student_id}."
            )

        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise CameraError("Unable to open webcam for face verification.")

        start_time = time.time()
        best_message = "No face detected."
        best_confidence = 0.0

        try:
            while time.time() - start_time < timeout_seconds:
                ok, frame = camera.read()
                if not ok:
                    raise CameraError("Unable to read frame from webcam.")

                small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                locations = face_recognition.face_locations(rgb_small)
                encodings = face_recognition.face_encodings(
                    rgb_small,
                    known_face_locations=locations,
                )

                for encoding, (top, right, bottom, left) in zip(encodings, locations):
                    distances = face_recognition.face_distance(known_encodings, encoding)
                    if distances.size == 0:
                        continue

                    best_index = int(np.argmin(distances))
                    best_student_id = known_student_ids[best_index]
                    best_distance = float(distances[best_index])
                    confidence = max(0.0, min(1.0, 1.0 - best_distance))
                    best_confidence = max(best_confidence, confidence)

                    top *= 2
                    right *= 2
                    bottom *= 2
                    left *= 2
                    color = (0, 180, 80) if best_student_id == expected_student_id else (0, 0, 220)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(
                        frame,
                        f"{best_student_id} {confidence:.2f}",
                        (left, max(25, top - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        color,
                        2,
                    )

                    if best_student_id == expected_student_id and best_distance <= tolerance:
                        return FaceMatchResult(
                            matched=True,
                            confidence=confidence,
                            message="Face verified successfully.",
                        )

                    best_message = (
                        f"Best live match was {best_student_id}, expected {expected_student_id}."
                    )

                time.sleep(0.02)
        finally:
            camera.release()

        return FaceMatchResult(
            matched=False,
            confidence=best_confidence,
            message=best_message,
        )
