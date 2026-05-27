"""Admin dashboard built with customtkinter."""

from __future__ import annotations

import threading
import time
import sys
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import customtkinter as ctk
import face_recognition
import numpy as np
from PIL import Image, ImageTk

from .config import (
    DEFAULT_CAMERA_INDEX,
    FACE_MATCH_TOLERANCE,
    FACE_SAMPLE_COUNT,
    FACE_SAMPLE_INTERVAL_FRAMES,
    FACE_SAMPLES_DIR,
    FACE_VERIFY_TIMEOUT_SECONDS,
    QR_SCAN_TIMEOUT_SECONDS,
    SAMPLE_STUDENTS_PATH,
    ensure_directories,
)
from .database import AttendanceDatabase
from .exceptions import (
    AttendanceSystemError,
    CameraError,
    DuplicateAttendanceError,
    FaceVerificationError,
)
from .face_training import FaceTrainingService
from .qr_generation import QRGenerator
from .registration import BulkImportResult, RegistrationResult, RegistrationService
from .reports import ReportService


class AttendanceDashboard(ctk.CTk):
    """Main GUI for registration, attendance marking, and reports."""

    def __init__(self) -> None:
        ensure_directories()
        super().__init__()

        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.title("QR & Face Attendance System")
        self.geometry("1180x720")
        self.minsize(980, 620)

        self.database = AttendanceDatabase()
        self.qr_generator = QRGenerator(self.database)
        self.face_service = FaceTrainingService(self.database)
        self.registration_service = RegistrationService(
            self.database,
            self.qr_generator,
            self.face_service,
        )
        self.report_service = ReportService(self.database)

        self.status_var = ctk.StringVar(value="Ready")
        self.registration_entries: dict[str, ctk.CTkEntry] = {}
        self.report_filters: dict[str, ctk.CTkEntry] = {}
        self.records_tree: ttk.Treeview | None = None
        self.students_tree: ttk.Treeview | None = None
        self.camera_capture: cv2.VideoCapture | None = None
        self.camera_after_id: str | None = None
        self.camera_preview_label: ctk.CTkLabel | None = None
        self.camera_photo: ImageTk.PhotoImage | None = None
        self.camera_message_var = ctk.StringVar(value="")
        self.camera_mode = ""
        self.qr_detector: cv2.QRCodeDetector | None = None
        self.attendance_state = ""
        self.attendance_started_at = 0.0
        self.attendance_student = None
        self.attendance_known_encodings: list[np.ndarray] = []
        self.attendance_known_student_ids: list[str] = []
        self.attendance_best_confidence = 0.0
        self.face_capture_dir: Path | None = None
        self.face_capture_count = 0
        self.face_capture_frame_count = 0
        self.face_capture_on_complete = None
        self.face_capture_cancel_callback = None

        self._build_shell()
        self.show_dashboard()

    def _build_shell(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sidebar = ctk.CTkFrame(self, width=230, corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_rowconfigure(8, weight=1)

        title = ctk.CTkLabel(
            sidebar,
            text="Attendance",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        title.grid(row=0, column=0, padx=22, pady=(28, 18), sticky="w")

        buttons = [
            ("Dashboard", self.show_dashboard),
            ("Register Student", self.show_registration),
            ("Mark Attendance", self.show_attendance),
            ("Reports", self.show_reports),
            ("Students", self.show_students),
        ]
        for row, (label, command) in enumerate(buttons, start=1):
            ctk.CTkButton(
                sidebar,
                text=label,
                height=42,
                anchor="w",
                command=command,
            ).grid(row=row, column=0, padx=18, pady=7, sticky="ew")

        self.status_label = ctk.CTkLabel(
            sidebar,
            textvariable=self.status_var,
            justify="left",
            wraplength=185,
        )
        self.status_label.grid(row=9, column=0, padx=18, pady=22, sticky="sw")

        self.content = ctk.CTkFrame(self, corner_radius=0)
        self.content.grid(row=0, column=1, sticky="nsew")
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(1, weight=1)

    def _clear_content(self) -> None:
        self.stop_camera()
        self.camera_preview_label = None
        self.camera_photo = None
        for child in self.content.winfo_children():
            child.destroy()

    def _page_title(self, title: str) -> None:
        header = ctk.CTkFrame(self.content, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", padx=28, pady=(26, 10))
        header.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            header,
            text=title,
            font=ctk.CTkFont(size=28, weight="bold"),
        ).grid(row=0, column=0, sticky="w")

    def set_status(self, message: str) -> None:
        self.status_var.set(message)

    def run_background(self, label: str, task, on_success=None) -> None:
        self.set_status(label)

        def worker() -> None:
            try:
                result = task()
            except Exception as exc:
                self.after(0, lambda error=exc: self._handle_error(error))
                return
            if on_success:
                self.after(0, lambda value=result: on_success(value))
            self.after(0, lambda: self.set_status("Ready"))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_error(self, exc: Exception) -> None:
        self.set_status("Error")
        title = "Attendance System"
        message = str(exc)
        if not isinstance(exc, AttendanceSystemError):
            message = message or exc.__class__.__name__
        messagebox.showerror(title, message)

    def stop_camera(self) -> None:
        """Release the active webcam and cancel any scheduled frame polling."""

        if self.camera_after_id:
            try:
                self.after_cancel(self.camera_after_id)
            except Exception:
                pass
            self.camera_after_id = None

        if self.camera_capture is not None:
            self.camera_capture.release()
            self.camera_capture = None

        self.camera_mode = ""

    def _open_camera(self) -> None:
        self.stop_camera()
        if sys.platform == "darwin":
            self.camera_capture = cv2.VideoCapture(
                DEFAULT_CAMERA_INDEX,
                cv2.CAP_AVFOUNDATION,
            )
            if not self.camera_capture.isOpened():
                self.camera_capture.release()
                self.camera_capture = cv2.VideoCapture(DEFAULT_CAMERA_INDEX)
        else:
            self.camera_capture = cv2.VideoCapture(DEFAULT_CAMERA_INDEX)
        if not self.camera_capture.isOpened():
            self.camera_capture = None
            raise CameraError("Unable to open webcam. Check macOS camera permissions.")

    def _build_camera_panel(self, title: str, button_text: str, button_command) -> None:
        panel = ctk.CTkFrame(self.content, corner_radius=8)
        panel.grid(row=1, column=0, sticky="nsew", padx=28, pady=18)
        panel.grid_columnconfigure(0, weight=1)
        panel.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            panel,
            text=title,
            font=ctk.CTkFont(size=20, weight="bold"),
        ).grid(row=0, column=0, padx=24, pady=(24, 10), sticky="w")

        self.camera_preview_label = ctk.CTkLabel(
            panel,
            text="Camera preview",
            width=820,
            height=460,
            fg_color=("gray85", "gray14"),
            corner_radius=8,
        )
        self.camera_preview_label.grid(row=1, column=0, padx=24, pady=10, sticky="nsew")

        self.camera_message_var.set("")
        ctk.CTkLabel(
            panel,
            textvariable=self.camera_message_var,
            wraplength=760,
            justify="left",
        ).grid(row=2, column=0, padx=24, pady=(6, 14), sticky="w")

        actions = ctk.CTkFrame(panel, fg_color="transparent")
        actions.grid(row=3, column=0, padx=24, pady=(0, 24), sticky="ew")
        actions.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            actions,
            text=button_text,
            height=44,
            command=button_command,
        ).grid(row=0, column=0, padx=(0, 8), sticky="ew")
        ctk.CTkButton(
            actions,
            text="Stop Camera",
            height=44,
            fg_color="gray35",
            hover_color="gray25",
            command=self.cancel_camera_action,
        ).grid(row=0, column=1, padx=(8, 0), sticky="ew")

    def _show_camera_frame(self, frame) -> None:
        if self.camera_preview_label is None:
            return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb_frame)
        image.thumbnail((900, 520))
        self.camera_photo = ImageTk.PhotoImage(image)
        self.camera_preview_label.configure(image=self.camera_photo, text="")

    def _finish_camera_error(self, exc: Exception) -> None:
        self.stop_camera()
        self._handle_error(exc)

    def cancel_camera_action(self) -> None:
        callback = self.face_capture_cancel_callback if self.camera_mode == "face_capture" else None
        self.stop_camera()
        self.camera_message_var.set("Camera stopped.")
        if callback:
            callback()

    def show_dashboard(self) -> None:
        self._clear_content()
        self._page_title("Admin Dashboard")

        body = ctk.CTkFrame(self.content, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=28, pady=18)
        body.grid_columnconfigure((0, 1, 2), weight=1)

        stats = [
            ("Active Students", self.database.count_students()),
            ("Present Today", self.database.count_attendance_today()),
            ("Total Records", self.database.count_attendance_total()),
        ]
        for column, (label, value) in enumerate(stats):
            card = ctk.CTkFrame(body, corner_radius=8)
            card.grid(row=0, column=column, padx=8, pady=8, sticky="ew")
            ctk.CTkLabel(
                card,
                text=str(value),
                font=ctk.CTkFont(size=34, weight="bold"),
            ).pack(anchor="w", padx=22, pady=(18, 2))
            ctk.CTkLabel(card, text=label).pack(anchor="w", padx=22, pady=(0, 18))

        actions = ctk.CTkFrame(body, corner_radius=8)
        actions.grid(row=1, column=0, columnspan=3, padx=8, pady=18, sticky="ew")
        actions.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkButton(
            actions,
            text="Register Student",
            height=44,
            command=self.show_registration,
        ).grid(row=0, column=0, padx=14, pady=18, sticky="ew")
        ctk.CTkButton(
            actions,
            text="Start Attendance",
            height=44,
            command=self.show_attendance,
        ).grid(row=0, column=1, padx=14, pady=18, sticky="ew")
        ctk.CTkButton(
            actions,
            text="Retrain Face Model",
            height=44,
            command=self.retrain_faces,
        ).grid(row=0, column=2, padx=14, pady=18, sticky="ew")
        ctk.CTkButton(
            actions,
            text="Import Sample Students",
            height=44,
            command=self.import_sample_students,
        ).grid(row=0, column=3, padx=14, pady=18, sticky="ew")

    def show_registration(self) -> None:
        self._clear_content()
        self._page_title("Register Student")

        form = ctk.CTkFrame(self.content, corner_radius=8)
        form.grid(row=1, column=0, sticky="nsew", padx=28, pady=18)
        form.grid_columnconfigure(1, weight=1)

        fields = [
            ("student_id", "Student ID"),
            ("full_name", "Full Name"),
            ("email", "Email"),
            ("phone", "Phone"),
            ("department", "Department"),
        ]
        self.registration_entries = {}
        for row, (key, label) in enumerate(fields):
            ctk.CTkLabel(form, text=label).grid(
                row=row,
                column=0,
                padx=22,
                pady=12,
                sticky="w",
            )
            entry = ctk.CTkEntry(form, height=38)
            entry.grid(row=row, column=1, padx=22, pady=12, sticky="ew")
            self.registration_entries[key] = entry

        ctk.CTkButton(
            form,
            text="Register + Capture Face",
            height=44,
            command=lambda: self.submit_registration(capture_face=True),
        ).grid(row=6, column=1, padx=22, pady=(24, 8), sticky="ew")

        ctk.CTkButton(
            form,
            text="Register Without Face Capture",
            height=42,
            fg_color="gray35",
            hover_color="gray25",
            command=lambda: self.submit_registration(capture_face=False),
        ).grid(row=7, column=1, padx=22, pady=(0, 8), sticky="ew")

        import_actions = ctk.CTkFrame(form, fg_color="transparent")
        import_actions.grid(row=8, column=1, padx=22, pady=(12, 22), sticky="ew")
        import_actions.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkButton(
            import_actions,
            text="Import CSV",
            height=42,
            command=self.import_students_csv,
        ).grid(row=0, column=0, padx=(0, 8), sticky="ew")
        ctk.CTkButton(
            import_actions,
            text="Import Sample Data",
            height=42,
            command=self.import_sample_students,
        ).grid(row=0, column=1, padx=(8, 0), sticky="ew")

    def submit_registration(self, capture_face: bool) -> None:
        values = {key: entry.get().strip() for key, entry in self.registration_entries.items()}

        if capture_face:
            try:
                self._validate_registration_values(values)
            except Exception as exc:
                self._handle_error(exc)
                return

            self.start_face_capture(
                student_id=values["student_id"],
                title="Capture Face Samples",
                on_complete=lambda face_dir, data=values: self.finish_registration_capture(
                    data,
                    face_dir,
                ),
                cancel_callback=self.show_registration,
            )
            return

        def task() -> RegistrationResult:
            return self.registration_service.register_student(
                student_id=values["student_id"],
                full_name=values["full_name"],
                email=values["email"],
                phone=values["phone"],
                department=values["department"],
                capture_face=capture_face,
            )

        def success(result: RegistrationResult) -> None:
            for entry in self.registration_entries.values():
                entry.delete(0, "end")
            trained = (
                f"\nFace encodings trained: {result.trained_encodings}"
                if result.trained_encodings is not None
                else "\nFace model not trained yet."
            )
            messagebox.showinfo(
                "Registration Complete",
                f"Student registered: {result.student.student_id}\nQR saved: {result.qr_path}{trained}",
            )
            self.show_dashboard()

        self.run_background("Registering student...", task, success)

    def import_students_csv(self, csv_path: Path | None = None) -> None:
        if csv_path is None:
            selected_path = filedialog.askopenfilename(
                title="Import Students CSV",
                filetypes=[("CSV files", "*.csv")],
            )
            if not selected_path:
                return
            csv_path = Path(selected_path)

        def task() -> BulkImportResult:
            return self.registration_service.import_students_from_csv(csv_path)

        def success(result: BulkImportResult) -> None:
            details = (
                f"Source: {result.source_path}\n"
                f"Rows: {result.total_rows}\n"
                f"Imported: {result.imported}\n"
                f"Skipped: {result.skipped}"
            )
            if result.errors:
                preview = "\n".join(result.errors[:5])
                details += f"\n\nWarnings:\n{preview}"
                if len(result.errors) > 5:
                    details += f"\n...and {len(result.errors) - 5} more."
            messagebox.showinfo("Student Import Complete", details)
            self.show_dashboard()

        self.run_background("Importing students and generating QR codes...", task, success)

    def import_sample_students(self) -> None:
        self.import_students_csv(SAMPLE_STUDENTS_PATH)

    def _validate_registration_values(self, values: dict[str, str]) -> None:
        if not values["student_id"]:
            raise ValueError("Student ID is required.")
        if not values["full_name"]:
            raise ValueError("Full name is required.")
        if self.database.get_student(values["student_id"]):
            raise ValueError(f"Student already exists: {values['student_id']}")

    def finish_registration_capture(self, values: dict[str, str], face_dir: Path) -> None:
        def task() -> RegistrationResult:
            qr_token = self.qr_generator.create_token()
            student = self.database.add_student(
                student_id=values["student_id"],
                full_name=values["full_name"],
                email=values["email"],
                phone=values["phone"],
                department=values["department"],
                qr_token=qr_token,
                face_image_dir=str(face_dir),
            )
            qr_path = self.qr_generator.generate_for_student(student.student_id, qr_token)
            trained_count = self.face_service.train_all()
            return RegistrationResult(
                student=student,
                qr_path=qr_path,
                face_dir=face_dir,
                trained_encodings=trained_count,
            )

        def success(result: RegistrationResult) -> None:
            messagebox.showinfo(
                "Registration Complete",
                (
                    f"Student registered: {result.student.student_id}\n"
                    f"QR saved: {result.qr_path}\n"
                    f"Face encodings trained: {result.trained_encodings}"
                ),
            )
            self.show_dashboard()

        self.run_background("Saving registration and training faces...", task, success)

    def start_face_capture(
        self,
        student_id: str,
        title: str,
        on_complete,
        cancel_callback,
    ) -> None:
        self._clear_content()
        self._page_title(title)
        self._build_camera_panel(
            title=f"Capturing samples for {student_id}",
            button_text="Restart Capture",
            button_command=lambda: self.start_face_capture(
                student_id,
                title,
                on_complete,
                cancel_callback,
            ),
        )

        self.face_capture_dir = FACE_SAMPLES_DIR / student_id
        self.face_capture_dir.mkdir(parents=True, exist_ok=True)
        for image_path in self.face_capture_dir.glob("*"):
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_path.unlink(missing_ok=True)

        self.face_capture_count = 0
        self.face_capture_frame_count = 0
        self.face_capture_on_complete = on_complete
        self.face_capture_cancel_callback = cancel_callback

        try:
            self._open_camera()
        except Exception as exc:
            self._finish_camera_error(exc)
            return

        self.camera_mode = "face_capture"
        self.camera_message_var.set("Look at the camera. Samples are captured automatically.")
        self._process_face_capture_frame()

    def _process_face_capture_frame(self) -> None:
        if self.camera_capture is None or self.face_capture_dir is None:
            return

        ok, frame = self.camera_capture.read()
        if not ok:
            self._finish_camera_error(CameraError("Unable to read frame from webcam."))
            return

        self.face_capture_frame_count += 1
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb_small)

        for top, right, bottom, left in locations:
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 180, 80), 2)

        if locations and self.face_capture_frame_count % FACE_SAMPLE_INTERVAL_FRAMES == 0:
            self.face_capture_count += 1
            student_id = self.face_capture_dir.name
            image_path = self.face_capture_dir / f"{student_id}_{self.face_capture_count:03d}.jpg"
            cv2.imwrite(str(image_path), frame)

        cv2.putText(
            frame,
            f"Samples: {self.face_capture_count}/{FACE_SAMPLE_COUNT}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 180, 80),
            2,
        )
        self.camera_message_var.set(
            f"Samples captured: {self.face_capture_count}/{FACE_SAMPLE_COUNT}"
        )
        self._show_camera_frame(frame)

        if self.face_capture_count >= FACE_SAMPLE_COUNT:
            face_dir = self.face_capture_dir
            on_complete = self.face_capture_on_complete
            self.stop_camera()
            if on_complete:
                on_complete(face_dir)
            return

        self.camera_after_id = self.after(35, self._process_face_capture_frame)

    def show_attendance(self) -> None:
        self._clear_content()
        self._page_title("Mark Attendance")

        self._build_camera_panel(
            title="QR + Face Verification",
            button_text="Start Webcam Attendance",
            button_command=self.start_attendance,
        )
        self.face_capture_cancel_callback = None
        self.camera_message_var.set("Click Start Webcam Attendance.")

    def start_attendance(self) -> None:
        try:
            self._open_camera()
        except Exception as exc:
            self._finish_camera_error(exc)
            return

        self.qr_detector = cv2.QRCodeDetector()
        self.attendance_state = "qr"
        self.attendance_started_at = time.time()
        self.attendance_student = None
        self.attendance_known_encodings = []
        self.attendance_known_student_ids = []
        self.attendance_best_confidence = 0.0
        self.camera_mode = "attendance"
        self.camera_message_var.set("Show the registered QR code to the camera.")
        self._process_attendance_frame()

    def _process_attendance_frame(self) -> None:
        if self.camera_capture is None:
            return

        ok, frame = self.camera_capture.read()
        if not ok:
            self._finish_camera_error(CameraError("Unable to read frame from webcam."))
            return

        try:
            keep_running = self._handle_attendance_frame(frame)
        except Exception as exc:
            self._finish_camera_error(exc)
            return

        self._show_camera_frame(frame)
        if keep_running:
            self.camera_after_id = self.after(25, self._process_attendance_frame)

    def _handle_attendance_frame(self, frame) -> bool:
        if self.attendance_state == "qr":
            return self._handle_qr_attendance_frame(frame)
        if self.attendance_state == "face":
            return self._handle_face_attendance_frame(frame)
        return False

    def _handle_qr_attendance_frame(self, frame) -> bool:
        elapsed = time.time() - self.attendance_started_at
        remaining = max(0, int(QR_SCAN_TIMEOUT_SECONDS - elapsed))
        if elapsed > QR_SCAN_TIMEOUT_SECONDS:
            raise TimeoutError("No valid QR code was scanned before timeout.")

        if self.qr_detector is None:
            self.qr_detector = cv2.QRCodeDetector()

        decoded_text, points, _ = self.qr_detector.detectAndDecode(frame)
        if points is not None:
            points = points.astype(int).reshape(-1, 2)
            for index in range(len(points)):
                start = tuple(points[index])
                end = tuple(points[(index + 1) % len(points)])
                cv2.line(frame, start, end, (0, 180, 80), 2)

        if decoded_text:
            try:
                payload = QRGenerator.parse_payload(decoded_text)
                student = self.qr_generator.verify_payload(payload)
            except Exception as exc:
                self.camera_message_var.set(f"Invalid QR code: {exc}")
                return True

            if self.database.has_attendance(student.student_id):
                raise DuplicateAttendanceError(
                    f"Attendance already marked today for {student.student_id}."
                )

            known_encodings, known_student_ids = self.face_service.load_known_faces()
            if student.student_id not in known_student_ids:
                raise FaceVerificationError(
                    f"No trained face encodings found for {student.student_id}."
                )

            self.attendance_student = student
            self.attendance_known_encodings = known_encodings
            self.attendance_known_student_ids = known_student_ids
            self.attendance_state = "face"
            self.attendance_started_at = time.time()
            self.camera_message_var.set(
                f"QR verified for {student.full_name}. Look at the camera for face match."
            )
            return True

        cv2.putText(
            frame,
            f"Scan QR | {remaining}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        self.camera_message_var.set(f"Scanning QR code... {remaining}s left.")
        return True

    def _handle_face_attendance_frame(self, frame) -> bool:
        if self.attendance_student is None:
            raise FaceVerificationError("QR verification was not completed.")

        elapsed = time.time() - self.attendance_started_at
        remaining = max(0, int(FACE_VERIFY_TIMEOUT_SECONDS - elapsed))
        if elapsed > FACE_VERIFY_TIMEOUT_SECONDS:
            raise FaceVerificationError("Face verification timed out.")

        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(
            rgb_small,
            known_face_locations=locations,
        )

        message = "No face detected."
        for encoding, (top, right, bottom, left) in zip(encodings, locations):
            distances = face_recognition.face_distance(
                self.attendance_known_encodings,
                encoding,
            )
            if distances.size == 0:
                continue

            best_index = int(np.argmin(distances))
            best_student_id = self.attendance_known_student_ids[best_index]
            best_distance = float(distances[best_index])
            confidence = max(0.0, min(1.0, 1.0 - best_distance))
            self.attendance_best_confidence = max(
                self.attendance_best_confidence,
                confidence,
            )

            top *= 2
            right *= 2
            bottom *= 2
            left *= 2
            matched = (
                best_student_id == self.attendance_student.student_id
                and best_distance <= FACE_MATCH_TOLERANCE
            )
            color = (0, 180, 80) if matched else (0, 0, 220)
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

            if matched:
                record = self.database.mark_attendance(
                    student_id=self.attendance_student.student_id,
                    status="Present",
                    qr_verified=True,
                    face_verified=True,
                    confidence=confidence,
                )
                self._show_camera_frame(frame)
                self.stop_camera()
                messagebox.showinfo(
                    "Attendance Marked",
                    (
                        f"Student ID: {record.student_id}\n"
                        f"Date: {record.attendance_date}\n"
                        f"Time: {record.attendance_time}\n"
                        f"Confidence: {record.confidence:.2f}"
                    ),
                )
                self.show_dashboard()
                return False

            message = (
                f"Detected {best_student_id}, expected "
                f"{self.attendance_student.student_id}."
            )

        cv2.putText(
            frame,
            f"Verify Face | {remaining}s",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        self.camera_message_var.set(f"{message} {remaining}s left.")
        return True

    def show_reports(self) -> None:
        self._clear_content()
        self._page_title("Reports")

        body = ctk.CTkFrame(self.content, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=28, pady=18)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(1, weight=1)

        filters = ctk.CTkFrame(body, corner_radius=8)
        filters.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        filters.grid_columnconfigure((1, 3, 5), weight=1)

        filter_fields = [
            ("start_date", "Start Date"),
            ("end_date", "End Date"),
            ("student_id", "Student ID"),
        ]
        self.report_filters = {}
        for index, (key, label) in enumerate(filter_fields):
            ctk.CTkLabel(filters, text=label).grid(
                row=0,
                column=index * 2,
                padx=(16, 8),
                pady=14,
                sticky="w",
            )
            entry = ctk.CTkEntry(filters, placeholder_text="YYYY-MM-DD" if "date" in key else "")
            entry.grid(row=0, column=index * 2 + 1, padx=(0, 12), pady=14, sticky="ew")
            self.report_filters[key] = entry

        ctk.CTkButton(filters, text="Load", width=90, command=self.load_report_rows).grid(
            row=0,
            column=6,
            padx=8,
            pady=14,
        )
        ctk.CTkButton(filters, text="CSV", width=80, command=self.export_csv).grid(
            row=0,
            column=7,
            padx=8,
            pady=14,
        )
        ctk.CTkButton(filters, text="Excel", width=80, command=self.export_excel).grid(
            row=0,
            column=8,
            padx=(8, 16),
            pady=14,
        )

        table_frame = ctk.CTkFrame(body, corner_radius=8)
        table_frame.grid(row=1, column=0, sticky="nsew")
        table_frame.grid_columnconfigure(0, weight=1)
        table_frame.grid_rowconfigure(0, weight=1)

        columns = ("date", "time", "student_id", "name", "department", "status", "confidence")
        self.records_tree = ttk.Treeview(table_frame, columns=columns, show="headings")
        for column in columns:
            self.records_tree.heading(column, text=column.replace("_", " ").title())
            self.records_tree.column(column, width=120, anchor="w")
        self.records_tree.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.records_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=12)
        self.records_tree.configure(yscrollcommand=scrollbar.set)
        self.load_report_rows()

    def _report_filter_values(self) -> dict[str, str]:
        return {key: entry.get().strip() for key, entry in self.report_filters.items()}

    def load_report_rows(self) -> None:
        if self.records_tree is None:
            return
        for item in self.records_tree.get_children():
            self.records_tree.delete(item)

        filters = self._report_filter_values()
        records = self.database.get_attendance_records(
            start_date=filters.get("start_date") or None,
            end_date=filters.get("end_date") or None,
            student_id=filters.get("student_id") or None,
        )
        for record in records:
            self.records_tree.insert(
                "",
                "end",
                values=(
                    record.attendance_date,
                    record.attendance_time,
                    record.student_id,
                    record.full_name or "",
                    record.department or "",
                    record.status,
                    f"{record.confidence:.2f}",
                ),
            )

    def export_csv(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
            title="Export Attendance CSV",
        )
        if path:
            self._export(Path(path), excel=False)

    def export_excel(self) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
            title="Export Attendance Excel",
        )
        if path:
            self._export(Path(path), excel=True)

    def _export(self, path: Path, excel: bool) -> None:
        filters = self._report_filter_values()
        if excel:
            saved_path = self.report_service.export_excel(
                path,
                start_date=filters.get("start_date") or None,
                end_date=filters.get("end_date") or None,
                student_id=filters.get("student_id") or None,
            )
        else:
            saved_path = self.report_service.export_csv(
                path,
                start_date=filters.get("start_date") or None,
                end_date=filters.get("end_date") or None,
                student_id=filters.get("student_id") or None,
            )
        messagebox.showinfo("Export Complete", f"Report saved: {saved_path}")

    def show_students(self) -> None:
        self._clear_content()
        self._page_title("Students")

        body = ctk.CTkFrame(self.content, corner_radius=8)
        body.grid(row=1, column=0, sticky="nsew", padx=28, pady=18)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)

        columns = ("student_id", "name", "department", "email", "phone", "active", "created")
        self.students_tree = ttk.Treeview(body, columns=columns, show="headings")
        for column in columns:
            self.students_tree.heading(column, text=column.replace("_", " ").title())
            self.students_tree.column(column, width=130, anchor="w")
        self.students_tree.grid(row=0, column=0, sticky="nsew", padx=12, pady=12)

        scrollbar = ttk.Scrollbar(body, orient="vertical", command=self.students_tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns", pady=12)
        self.students_tree.configure(yscrollcommand=scrollbar.set)

        actions = ctk.CTkFrame(body, fg_color="transparent")
        actions.grid(row=1, column=0, columnspan=2, sticky="ew", padx=12, pady=(0, 12))
        actions.grid_columnconfigure((0, 1, 2), weight=1)
        ctk.CTkButton(
            actions,
            text="Recapture Selected Face",
            height=42,
            command=self.recapture_selected_face,
        ).grid(row=0, column=0, padx=(0, 8), sticky="ew")
        ctk.CTkButton(
            actions,
            text="Retrain Face Model",
            height=42,
            command=self.retrain_faces,
        ).grid(row=0, column=1, padx=8, sticky="ew")
        ctk.CTkButton(
            actions,
            text="Import CSV",
            height=42,
            command=self.import_students_csv,
        ).grid(row=0, column=2, padx=(8, 0), sticky="ew")
        self.load_students()

    def load_students(self) -> None:
        if self.students_tree is None:
            return
        for item in self.students_tree.get_children():
            self.students_tree.delete(item)
        for student in self.database.list_students():
            self.students_tree.insert(
                "",
                "end",
                values=(
                    student.student_id,
                    student.full_name,
                    student.department,
                    student.email,
                    student.phone,
                    "Yes" if student.is_active else "No",
                    student.created_at,
                ),
            )

    def retrain_faces(self) -> None:
        def task() -> int:
            return self.face_service.train_all()

        def success(count: int) -> None:
            messagebox.showinfo("Face Model", f"Trained {count} face encodings.")

        self.run_background("Retraining face model...", task, success)

    def recapture_selected_face(self) -> None:
        if self.students_tree is None:
            return

        selection = self.students_tree.selection()
        if not selection:
            messagebox.showwarning("Students", "Select a student first.")
            return

        values = self.students_tree.item(selection[0], "values")
        student_id = str(values[0])

        self.start_face_capture(
            student_id=student_id,
            title="Recapture Face Samples",
            on_complete=lambda face_dir, selected_id=student_id: self.finish_recapture_face(
                selected_id,
                face_dir,
            ),
            cancel_callback=self.show_students,
        )

    def finish_recapture_face(self, student_id: str, face_dir: Path) -> None:
        def task() -> tuple[Path, int]:
            trained_count = self.face_service.train_all()
            return face_dir, trained_count

        def success(result: tuple[Path, int]) -> None:
            saved_face_dir, trained_count = result
            messagebox.showinfo(
                "Face Samples Updated",
                (
                    f"Student ID: {student_id}\n"
                    f"Samples: {saved_face_dir}\n"
                    f"Encodings trained: {trained_count}"
                ),
            )
            self.show_students()

        self.run_background("Retraining face model...", task, success)


def main() -> None:
    app = AttendanceDashboard()
    app.mainloop()
