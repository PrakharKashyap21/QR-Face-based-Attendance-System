"""QR scanning and face-verified attendance marking."""

from __future__ import annotations

import time

import cv2

from .config import (
    DEFAULT_CAMERA_INDEX,
    FACE_VERIFY_TIMEOUT_SECONDS,
    QR_SCAN_TIMEOUT_SECONDS,
)
from .database import AttendanceDatabase, AttendanceRecord
from .exceptions import CameraError, DuplicateAttendanceError, FaceVerificationError
from .face_training import FaceTrainingService
from .qr_generation import QRGenerator, QRPayload


class AttendanceMarker:
    """Run the two-factor attendance workflow: QR first, face second."""

    def __init__(
        self,
        database: AttendanceDatabase,
        qr_generator: QRGenerator,
        face_service: FaceTrainingService,
    ) -> None:
        self.database = database
        self.qr_generator = qr_generator
        self.face_service = face_service

    def scan_qr(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        timeout_seconds: int = QR_SCAN_TIMEOUT_SECONDS,
    ) -> QRPayload:
        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise CameraError("Unable to open webcam for QR scanning.")

        detector = cv2.QRCodeDetector()
        start_time = time.time()

        try:
            while time.time() - start_time < timeout_seconds:
                ok, frame = camera.read()
                if not ok:
                    raise CameraError("Unable to read frame from webcam.")

                decoded_text, _, _ = detector.detectAndDecode(frame)

                if decoded_text:
                    return QRGenerator.parse_payload(decoded_text)

                time.sleep(0.02)
        finally:
            camera.release()

        raise TimeoutError("No valid QR code was scanned before timeout.")

    def mark_from_payload(
        self,
        payload: QRPayload,
        camera_index: int = DEFAULT_CAMERA_INDEX,
        face_timeout_seconds: int = FACE_VERIFY_TIMEOUT_SECONDS,
    ) -> AttendanceRecord:
        student = self.qr_generator.verify_payload(payload)

        if self.database.has_attendance(student.student_id):
            raise DuplicateAttendanceError(
                f"Attendance already marked today for {student.student_id}."
            )

        face_result = self.face_service.verify_live(
            expected_student_id=student.student_id,
            camera_index=camera_index,
            timeout_seconds=face_timeout_seconds,
        )
        if not face_result.matched:
            raise FaceVerificationError(face_result.message)

        return self.database.mark_attendance(
            student_id=student.student_id,
            status="Present",
            qr_verified=True,
            face_verified=True,
            confidence=face_result.confidence,
        )

    def run_full_attendance(
        self,
        camera_index: int = DEFAULT_CAMERA_INDEX,
    ) -> AttendanceRecord:
        payload = self.scan_qr(camera_index=camera_index)
        return self.mark_from_payload(payload, camera_index=camera_index)
