"""Attendance report retrieval and export utilities."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import EXPORT_DIR, ensure_directories
from .database import AttendanceDatabase, records_to_rows


class ReportService:
    """Build report dataframes and export attendance records."""

    def __init__(self, database: AttendanceDatabase) -> None:
        ensure_directories()
        self.database = database

    def dataframe(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        student_id: str | None = None,
    ) -> pd.DataFrame:
        records = self.database.get_attendance_records(
            start_date=start_date or None,
            end_date=end_date or None,
            student_id=student_id or None,
        )
        rows = records_to_rows(records)
        return pd.DataFrame(
            rows,
            columns=[
                "id",
                "date",
                "time",
                "student_id",
                "full_name",
                "department",
                "status",
                "qr_verified",
                "face_verified",
                "confidence",
                "created_at",
            ],
        )

    def export_csv(
        self,
        output_path: Path | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        student_id: str | None = None,
    ) -> Path:
        dataframe = self.dataframe(start_date, end_date, student_id)
        path = output_path or self._default_path("csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(path, index=False)
        return path

    def export_excel(
        self,
        output_path: Path | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        student_id: str | None = None,
    ) -> Path:
        dataframe = self.dataframe(start_date, end_date, student_id)
        path = output_path or self._default_path("xlsx")
        path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_excel(path, index=False, sheet_name="Attendance")
        return path

    @staticmethod
    def _default_path(extension: str) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return EXPORT_DIR / f"attendance_report_{timestamp}.{extension}"
