"""QR code generation and verification helpers."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

import qrcode

from .config import QRCODE_DIR, ensure_directories
from .database import AttendanceDatabase, Student
from .exceptions import QRVerificationError


@dataclass(frozen=True)
class QRPayload:
    student_id: str
    qr_token: str


class QRGenerator:
    """Create and validate QR codes for registered students."""

    def __init__(self, database: AttendanceDatabase) -> None:
        ensure_directories()
        self.database = database

    @staticmethod
    def create_token() -> str:
        return secrets.token_urlsafe(32)

    @staticmethod
    def build_payload(student_id: str, qr_token: str) -> str:
        return json.dumps(
            {"student_id": student_id, "qr_token": qr_token},
            separators=(",", ":"),
        )

    @staticmethod
    def parse_payload(raw_payload: str) -> QRPayload:
        try:
            data = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise QRVerificationError("QR code does not contain valid JSON.") from exc

        student_id = str(data.get("student_id", "")).strip()
        qr_token = str(data.get("qr_token", "")).strip()
        if not student_id or not qr_token:
            raise QRVerificationError("QR code payload is missing required fields.")
        return QRPayload(student_id=student_id, qr_token=qr_token)

    def generate_for_student(
        self,
        student_id: str,
        qr_token: str,
        output_dir: Path = QRCODE_DIR,
    ) -> Path:
        """Generate a PNG QR code and return the file path."""

        output_dir.mkdir(parents=True, exist_ok=True)
        payload = self.build_payload(student_id, qr_token)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", student_id).strip("_")
        output_path = output_dir / f"{safe_name or 'student'}_qr.png"

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=4,
        )
        qr.add_data(payload)
        qr.make(fit=True)
        image = qr.make_image(fill_color="black", back_color="white")
        image.save(output_path)
        return output_path

    def verify_payload(self, payload: QRPayload) -> Student:
        try:
            return self.database.verify_qr(payload.student_id, payload.qr_token)
        except Exception as exc:
            raise QRVerificationError(str(exc)) from exc
