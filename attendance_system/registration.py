"""Student registration workflow."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .config import FACE_SAMPLES_DIR
from .database import AttendanceDatabase, Student
from .face_training import FaceTrainingService
from .qr_generation import QRGenerator


@dataclass(frozen=True)
class RegistrationResult:
    student: Student
    qr_path: Path
    face_dir: Path
    trained_encodings: int | None


@dataclass(frozen=True)
class BulkImportResult:
    source_path: Path
    total_rows: int
    imported: int
    skipped: int
    errors: tuple[str, ...]


class RegistrationService:
    """Register students, generate QR codes, and train their faces."""

    def __init__(
        self,
        database: AttendanceDatabase,
        qr_generator: QRGenerator,
        face_service: FaceTrainingService,
    ) -> None:
        self.database = database
        self.qr_generator = qr_generator
        self.face_service = face_service

    def register_student(
        self,
        student_id: str,
        full_name: str,
        email: str = "",
        phone: str = "",
        department: str = "",
        capture_face: bool = True,
    ) -> RegistrationResult:
        student_id = student_id.strip()
        full_name = full_name.strip()
        email = email.strip()
        phone = phone.strip()
        department = department.strip()

        if not student_id:
            raise ValueError("Student ID is required.")
        if not full_name:
            raise ValueError("Full name is required.")
        if self.database.get_student(student_id):
            raise ValueError(f"Student already exists: {student_id}")

        face_dir = FACE_SAMPLES_DIR / student_id
        if capture_face:
            face_dir = self.face_service.capture_samples(student_id)
        else:
            face_dir.mkdir(parents=True, exist_ok=True)

        qr_token = self.qr_generator.create_token()
        student = self.database.add_student(
            student_id=student_id,
            full_name=full_name,
            email=email,
            phone=phone,
            department=department,
            qr_token=qr_token,
            face_image_dir=str(face_dir),
        )
        qr_path = self.qr_generator.generate_for_student(student_id, qr_token)

        trained_count: int | None = None
        if capture_face:
            trained_count = self.face_service.train_all()

        return RegistrationResult(
            student=student,
            qr_path=qr_path,
            face_dir=face_dir,
            trained_encodings=trained_count,
        )

    def import_students_from_csv(self, csv_path: Path) -> BulkImportResult:
        """Import students from CSV and generate QR codes for each new record."""

        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        total_rows = 0
        imported = 0
        skipped = 0
        errors: list[str] = []

        with csv_path.open("r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required_columns = {"student_id", "full_name"}
            missing_columns = required_columns.difference(reader.fieldnames or [])
            if missing_columns:
                missing = ", ".join(sorted(missing_columns))
                raise ValueError(f"CSV is missing required columns: {missing}")

            for row_number, row in enumerate(reader, start=2):
                total_rows += 1
                student_id = (row.get("student_id") or "").strip()
                full_name = (row.get("full_name") or "").strip()
                email = (row.get("email") or "").strip()
                phone = (row.get("phone") or "").strip()
                department = (row.get("department") or "").strip()

                if not student_id or not full_name:
                    skipped += 1
                    errors.append(f"Row {row_number}: student_id and full_name are required.")
                    continue

                if self.database.get_student(student_id):
                    skipped += 1
                    continue

                try:
                    face_dir = FACE_SAMPLES_DIR / student_id
                    face_dir.mkdir(parents=True, exist_ok=True)
                    qr_token = self.qr_generator.create_token()
                    self.database.add_student(
                        student_id=student_id,
                        full_name=full_name,
                        email=email,
                        phone=phone,
                        department=department,
                        qr_token=qr_token,
                        face_image_dir=str(face_dir),
                    )
                    self.qr_generator.generate_for_student(student_id, qr_token)
                    imported += 1
                except Exception as exc:
                    skipped += 1
                    errors.append(f"Row {row_number}: {exc}")

        return BulkImportResult(
            source_path=csv_path,
            total_rows=total_rows,
            imported=imported,
            skipped=skipped,
            errors=tuple(errors),
        )
