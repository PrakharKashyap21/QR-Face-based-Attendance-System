"""SQLite database layer for students and attendance records."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .config import DATABASE_PATH, ensure_directories
from .exceptions import DuplicateAttendanceError, StudentNotFoundError


@dataclass(frozen=True)
class Student:
    student_id: str
    full_name: str
    email: str
    phone: str
    department: str
    qr_token: str
    face_image_dir: str
    created_at: str
    is_active: bool = True


@dataclass(frozen=True)
class AttendanceRecord:
    id: int
    student_id: str
    attendance_date: str
    attendance_time: str
    status: str
    qr_verified: bool
    face_verified: bool
    confidence: float
    created_at: str
    full_name: str | None = None
    department: str | None = None


class AttendanceDatabase:
    """Small repository-style wrapper around SQLite."""

    def __init__(self, db_path: Path = DATABASE_PATH) -> None:
        ensure_directories()
        self.db_path = Path(db_path)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self) -> None:
        """Create all required database tables and indexes."""

        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    email TEXT DEFAULT '',
                    phone TEXT DEFAULT '',
                    department TEXT DEFAULT '',
                    qr_token TEXT UNIQUE NOT NULL,
                    face_image_dir TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS attendance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    attendance_date TEXT NOT NULL,
                    attendance_time TEXT NOT NULL,
                    status TEXT NOT NULL,
                    qr_verified INTEGER NOT NULL DEFAULT 0,
                    face_verified INTEGER NOT NULL DEFAULT 0,
                    confidence REAL NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES students(student_id),
                    UNIQUE(student_id, attendance_date)
                );

                CREATE INDEX IF NOT EXISTS idx_attendance_date
                    ON attendance(attendance_date);

                CREATE INDEX IF NOT EXISTS idx_attendance_student
                    ON attendance(student_id);
                """
            )

    def add_student(
        self,
        student_id: str,
        full_name: str,
        email: str,
        phone: str,
        department: str,
        qr_token: str,
        face_image_dir: str,
    ) -> Student:
        created_at = datetime.now().isoformat(timespec="seconds")
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO students (
                        student_id, full_name, email, phone, department,
                        qr_token, face_image_dir, created_at, is_active
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        student_id,
                        full_name,
                        email,
                        phone,
                        department,
                        qr_token,
                        face_image_dir,
                        created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"Student ID or QR token already exists: {student_id}"
            ) from exc

        return Student(
            student_id=student_id,
            full_name=full_name,
            email=email,
            phone=phone,
            department=department,
            qr_token=qr_token,
            face_image_dir=face_image_dir,
            created_at=created_at,
            is_active=True,
        )

    def get_student(self, student_id: str) -> Student | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
        return self._row_to_student(row) if row else None

    def get_student_by_token(self, qr_token: str) -> Student | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM students WHERE qr_token = ? AND is_active = 1",
                (qr_token,),
            ).fetchone()
        return self._row_to_student(row) if row else None

    def list_students(self, active_only: bool = False) -> list[Student]:
        query = "SELECT * FROM students"
        params: tuple[object, ...] = ()
        if active_only:
            query += " WHERE is_active = 1"
        query += " ORDER BY full_name COLLATE NOCASE"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_student(row) for row in rows]

    def deactivate_student(self, student_id: str) -> None:
        with self._connect() as conn:
            result = conn.execute(
                "UPDATE students SET is_active = 0 WHERE student_id = ?",
                (student_id,),
            )
            if result.rowcount == 0:
                raise StudentNotFoundError(f"Student not found: {student_id}")

    def verify_qr(self, student_id: str, qr_token: str) -> Student:
        student = self.get_student(student_id)
        if student is None or not student.is_active:
            raise StudentNotFoundError(f"Active student not found: {student_id}")
        if student.qr_token != qr_token:
            raise ValueError("QR token does not match the registered student.")
        return student

    def has_attendance(self, student_id: str, attendance_date: str | None = None) -> bool:
        attendance_date = attendance_date or datetime.now().date().isoformat()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM attendance
                WHERE student_id = ? AND attendance_date = ?
                """,
                (student_id, attendance_date),
            ).fetchone()
        return row is not None

    def mark_attendance(
        self,
        student_id: str,
        status: str = "Present",
        qr_verified: bool = True,
        face_verified: bool = True,
        confidence: float = 0.0,
    ) -> AttendanceRecord:
        now = datetime.now()
        attendance_date = now.date().isoformat()
        attendance_time = now.time().replace(microsecond=0).isoformat()
        created_at = now.isoformat(timespec="seconds")

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO attendance (
                        student_id, attendance_date, attendance_time, status,
                        qr_verified, face_verified, confidence, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        student_id,
                        attendance_date,
                        attendance_time,
                        status,
                        int(qr_verified),
                        int(face_verified),
                        float(confidence),
                        created_at,
                    ),
                )
                record_id = int(cursor.lastrowid)
        except sqlite3.IntegrityError as exc:
            if self.has_attendance(student_id, attendance_date):
                raise DuplicateAttendanceError(
                    f"Attendance already marked for {student_id} on {attendance_date}."
                ) from exc
            raise

        return AttendanceRecord(
            id=record_id,
            student_id=student_id,
            attendance_date=attendance_date,
            attendance_time=attendance_time,
            status=status,
            qr_verified=qr_verified,
            face_verified=face_verified,
            confidence=float(confidence),
            created_at=created_at,
        )

    def get_attendance_records(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        student_id: str | None = None,
    ) -> list[AttendanceRecord]:
        query = """
            SELECT
                a.id, a.student_id, a.attendance_date, a.attendance_time,
                a.status, a.qr_verified, a.face_verified, a.confidence,
                a.created_at, s.full_name, s.department
            FROM attendance a
            LEFT JOIN students s ON s.student_id = a.student_id
            WHERE 1 = 1
        """
        params: list[object] = []

        if start_date:
            query += " AND a.attendance_date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND a.attendance_date <= ?"
            params.append(end_date)
        if student_id:
            query += " AND a.student_id = ?"
            params.append(student_id)

        query += " ORDER BY a.attendance_date DESC, a.attendance_time DESC"

        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_attendance(row) for row in rows]

    def count_students(self) -> int:
        with self._connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM students WHERE is_active = 1"
                ).fetchone()[0]
            )

    def count_attendance_today(self) -> int:
        today = datetime.now().date().isoformat()
        with self._connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM attendance WHERE attendance_date = ?",
                    (today,),
                ).fetchone()[0]
            )

    def count_attendance_total(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0])

    @staticmethod
    def _row_to_student(row: sqlite3.Row) -> Student:
        return Student(
            student_id=row["student_id"],
            full_name=row["full_name"],
            email=row["email"],
            phone=row["phone"],
            department=row["department"],
            qr_token=row["qr_token"],
            face_image_dir=row["face_image_dir"],
            created_at=row["created_at"],
            is_active=bool(row["is_active"]),
        )

    @staticmethod
    def _row_to_attendance(row: sqlite3.Row) -> AttendanceRecord:
        return AttendanceRecord(
            id=int(row["id"]),
            student_id=row["student_id"],
            attendance_date=row["attendance_date"],
            attendance_time=row["attendance_time"],
            status=row["status"],
            qr_verified=bool(row["qr_verified"]),
            face_verified=bool(row["face_verified"]),
            confidence=float(row["confidence"]),
            created_at=row["created_at"],
            full_name=row["full_name"],
            department=row["department"],
        )


def records_to_rows(records: Iterable[AttendanceRecord]) -> list[dict[str, object]]:
    """Convert attendance dataclasses into dictionaries for reporting."""

    return [
        {
            "id": record.id,
            "date": record.attendance_date,
            "time": record.attendance_time,
            "student_id": record.student_id,
            "full_name": record.full_name or "",
            "department": record.department or "",
            "status": record.status,
            "qr_verified": record.qr_verified,
            "face_verified": record.face_verified,
            "confidence": round(record.confidence, 4),
            "created_at": record.created_at,
        }
        for record in records
    ]
