# QR & Face Based Attendance System

A Python desktop app for attendance marking with two-step verification:

1. Scan the student's QR code.
2. Verify the student's live face from the webcam.

Attendance is marked only when both checks match.

## Features

- Student registration with QR generation
- Bulk import students from CSV
- In-app webcam preview for QR scanning and face capture
- Face recognition using OpenCV and `face_recognition`
- SQLite database for students and attendance records
- Duplicate attendance prevention for the same day
- Admin dashboard for students, attendance, and reports
- Export attendance reports to CSV or Excel
- GitHub-safe sample data included

## Tech Stack

- Python
- customtkinter / Tkinter
- OpenCV
- face_recognition
- qrcode
- pandas
- SQLite

## Setup

Python 3.11 is recommended.

```bash
cd "Attendence System"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the app:

```bash
python main.py
```

If `face_recognition` installation fails on macOS, install Apple Command Line Tools and CMake:

```bash
xcode-select --install
brew install cmake
python -m pip install -r requirements.txt
```

## Quick Test Workflow

1. Start the app with `python main.py`.
2. Click **Import Sample Students** on the dashboard.
3. Open **Students** to see imported fake records.
4. Select a student and click **Recapture Selected Face**.
5. Open **Mark Attendance**.
6. Scan that student's generated QR code from `data/qrcodes/`.
7. Keep the same face visible for verification.

The app will mark attendance only after QR and face verification both pass.

## CSV Import Format

Use **Register Student -> Import CSV** or **Students -> Import CSV**.

```csv
student_id,full_name,email,phone,department
STU001,Aarav Mehta,aarav.mehta001@example.com,0000000001,Computer Science
```

A sample file is included:

```text
sample_data/students_sample.csv
```

Bulk import creates student records, generates QR codes, and skips duplicate student IDs.

## Project Structure

```text
attendance_system/
  dashboard.py       # GUI dashboard
  database.py        # SQLite handling
  registration.py    # Manual and CSV registration
  qr_generation.py   # QR generation and verification
  face_training.py   # Face capture and recognition helpers
  attendance.py      # Attendance workflow helpers
  reports.py         # CSV/Excel exports
sample_data/
  students_sample.csv
main.py
requirements.txt
```

## Runtime Files

The app creates runtime data inside `data/`:

- `data/attendance.db`
- `data/qrcodes/`
- `data/face_samples/`
- `data/encodings/`
- `data/exports/`

These files are ignored by Git so real student data, face images, QR codes, and attendance records are not uploaded.

## Privacy Note

Use only synthetic data in public repositories. Do not commit real student records, face images, generated encodings, database files, or QR codes.
