"""Domain-specific exceptions for clearer error handling."""


class AttendanceSystemError(Exception):
    """Base exception for attendance application failures."""


class CameraError(AttendanceSystemError):
    """Raised when the webcam cannot be opened or read."""


class DuplicateAttendanceError(AttendanceSystemError):
    """Raised when a student already has attendance for the day."""


class FaceTrainingError(AttendanceSystemError):
    """Raised when face samples cannot be encoded."""


class FaceVerificationError(AttendanceSystemError):
    """Raised when live face verification fails."""


class QRVerificationError(AttendanceSystemError):
    """Raised when a QR payload is invalid or does not match a student."""


class StudentNotFoundError(AttendanceSystemError):
    """Raised when a student record is missing."""
