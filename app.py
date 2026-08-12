"""
app.py
------
Step 3 of the AI Facial Recognition Employee Attendance System.

A Tkinter desktop application that:
  1. Shows the live webcam feed.
  2. Detects faces with an OpenCV Haar Cascade.
  3. Recognizes registered employees with the trained LBPH model.
  4. Marks attendance automatically in attendance/attendance.csv.
  5. Prevents duplicate attendance for the same person on the same day.
  6. Shows "Unknown" for people who are not registered.

Run with:
    python app.py
"""

import csv
import json
import os
import shutil
import sys
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# ============================================================================
# CONFIGURATION  -  the values you are most likely to change are at the top
# ============================================================================

# LBPH confidence threshold.
#
# IMPORTANT: LBPH confidence is a DISTANCE, not a percentage.
#   LOWER  value = better match  (0 would be a perfect match)
#   HIGHER value = worse match
# A face is accepted as a known employee only when confidence < this number.
#   - Lower this value (e.g. 60) if strangers are being recognized as employees.
#   - Raise it (e.g. 85) if real employees keep showing as "Unknown".
CONFIDENCE_THRESHOLD = 70

# How many consecutive frames the same person must be recognized before
# attendance is written. This stops a single lucky frame from marking someone.
REQUIRED_CONSECUTIVE_HITS = 5

# Milliseconds between video frames in the GUI (~30 frames per second).
FRAME_DELAY_MS = 30

# Webcam index: 0 is the default camera. Try 1 or 2 if you have several.
CAMERA_INDEX = 0

# Size of the video area inside the window.
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480

# Must match the size used in capture_faces.py and train_model.py.
FACE_IMAGE_SIZE = (200, 200)

# --- Settings for adding an employee from photo files ----------------------

# Very large phone photos are shrunk to this width before face detection.
# It makes detection much faster and does not reduce accuracy, because the
# face is resized to 200x200 afterwards anyway.
MAX_IMPORT_WIDTH = 1280

# If a person supplies only a handful of photos, the system can create extra
# variations of each face (mirrored, brighter, darker, slightly rotated and a
# webcam-quality version). This gives LBPH more to learn from.
AUGMENTATION_TARGET = 24   # aim for at least this many training images
MIN_RECOMMENDED_IMAGES = 15

# How many face images the in-app camera capture collects.
CAPTURE_TARGET = 30

# Image types offered in the file picker.
IMPORT_FILE_TYPES = [
    ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
    ("All files", "*.*"),
]

# ---------------------------------------------------------------------------
# Paths (built from this file's location so they work on Windows, Linux, macOS)
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")
TRAINER_LABELS_FILE = os.path.join(TRAINER_DIR, "labels.json")
DATASET_LABELS_FILE = os.path.join(DATASET_DIR, "labels.json")

ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.csv")

CSV_HEADER = ["Employee ID", "Name", "Date", "Time", "Status"]

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Colours used in the interface (dark, readable theme).
COLOR_BG = "#1e2430"
COLOR_PANEL = "#28303f"
COLOR_TEXT = "#e8ecf3"
COLOR_MUTED = "#9aa6bb"
COLOR_ACCENT = "#4da3ff"
COLOR_OK = "#37c978"
COLOR_WARN = "#ffb454"
COLOR_ERROR = "#ff6b6b"


# ============================================================================
# ATTENDANCE FILE HANDLING
# ============================================================================

def ensure_attendance_file():
    """Create the attendance folder and CSV file (with header) if missing."""
    os.makedirs(ATTENDANCE_DIR, exist_ok=True)
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, "w", newline="", encoding="utf-8") as file_handle:
            csv.writer(file_handle).writerow(CSV_HEADER)


def read_attendance_rows():
    """Return every attendance row as a list of lists (header excluded)."""
    ensure_attendance_file()
    rows = []
    with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as file_handle:
        reader = csv.reader(file_handle)
        for index, row in enumerate(reader):
            if index == 0:
                continue  # skip the header line
            if row:
                rows.append(row)
    return rows


def get_ids_marked_today():
    """
    Return a set of employee IDs (as strings) that already have an attendance
    record for today. This is the core of duplicate prevention.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    marked = set()
    for row in read_attendance_rows():
        if len(row) >= 3 and row[2] == today:
            marked.add(str(row[0]).strip())
    return marked


def write_attendance(employee_id, employee_name):
    """Append one attendance record for today."""
    ensure_attendance_file()
    now = datetime.now()
    with open(ATTENDANCE_FILE, "a", newline="", encoding="utf-8") as file_handle:
        csv.writer(file_handle).writerow([
            employee_id,
            employee_name,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            "Present",
        ])


# ============================================================================
# LABELS
# ============================================================================

def load_labels():
    """
    Load the employee ID -> name mapping. Prefer the copy saved next to the
    trained model; fall back to the dataset copy.
    """
    for path in (TRAINER_LABELS_FILE, DATASET_LABELS_FILE):
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as file_handle:
                    data = json.load(file_handle)
                if isinstance(data, dict):
                    return data
            except (json.JSONDecodeError, OSError):
                continue
    return {}


# ============================================================================
# ADDING AN EMPLOYEE FROM PHOTO FILES
# ============================================================================
#
# This is the alternative to capture_faces.py. Instead of standing in front of
# the webcam, an employee can send photographs and you enrol them from the app.
# The photos are NOT stored as-is: each one is searched for a face, and only the
# cropped, grayscale, 200x200 face region is saved into the dataset.

def read_image_unicode_safe(path):
    """
    Read an image file into a colour numpy array.

    cv2.imread() fails silently on Windows when the path contains non-English
    characters, so the bytes are read with numpy first and decoded afterwards.
    Returns None if the file is not a readable image.
    """
    try:
        file_bytes = np.fromfile(path, dtype=np.uint8)
        if file_bytes.size == 0:
            return None
        return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except (OSError, ValueError):
        return None


def extract_face_from_image(image, face_cascade):
    """
    Find the largest face in one photo and return it as a grayscale 200x200
    image. Returns None when no face can be found.
    """
    if image is None:
        return None

    # Shrink very large phone photos - detection on a 4000px image is slow.
    height, width = image.shape[:2]
    if width > MAX_IMPORT_WIDTH:
        scale = MAX_IMPORT_WIDTH / float(width)
        image = cv2.resize(image, (MAX_IMPORT_WIDTH, int(height * scale)))

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Even out the lighting before detection. Phone photos are often much
    # brighter or darker than a webcam frame, and this makes detection more
    # reliable on both.
    equalised = cv2.equalizeHist(gray_image)

    faces = face_cascade.detectMultiScale(
        equalised, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )

    if len(faces) == 0:
        # Second attempt with looser settings for difficult photos.
        faces = face_cascade.detectMultiScale(
            equalised, scaleFactor=1.05, minNeighbors=3, minSize=(40, 40)
        )

    if len(faces) == 0:
        return None

    # If several people are in the photo, keep the largest face - that is
    # almost always the person the photo is of.
    x, y, width_box, height_box = max(faces, key=lambda box: box[2] * box[3])

    face_region = gray_image[y:y + height_box, x:x + width_box]
    if face_region.size == 0:
        return None
    return cv2.resize(face_region, FACE_IMAGE_SIZE)


def make_face_variations(face_image):
    """
    Create extra training samples from one face image.

    A person who sends four photos does not give LBPH much to learn from.
    These variations imitate the differences the camera will really produce:
    a mirrored view, brighter and darker lighting, a slightly tilted head, and
    a low-quality version that resembles a cheap webcam.

    NOTE: this is data augmentation, not new information. It helps, but it can
    never replace real photos taken in different conditions.
    """
    variations = []

    # 1. Mirrored (people rarely face the camera perfectly straight).
    variations.append(cv2.flip(face_image, 1))

    # 2. Brighter and 3. darker.
    variations.append(cv2.convertScaleAbs(face_image, alpha=1.25, beta=20))
    variations.append(cv2.convertScaleAbs(face_image, alpha=0.8, beta=-20))

    # 4 and 5. Slightly rotated left and right.
    height, width = face_image.shape[:2]
    centre = (width // 2, height // 2)
    for angle in (-8, 8):
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        variations.append(cv2.warpAffine(face_image, matrix, (width, height),
                                         borderMode=cv2.BORDER_REPLICATE))

    # 6. Webcam-quality version: shrink then enlarge again, which throws away
    #    detail the same way a low-resolution laptop camera does. This matters
    #    when the training photos are sharp but the attendance camera is not.
    small = cv2.resize(face_image, (60, 60), interpolation=cv2.INTER_AREA)
    variations.append(cv2.resize(small, FACE_IMAGE_SIZE,
                                 interpolation=cv2.INTER_LINEAR))

    # 7. Slightly blurred (imitates a person moving while being recognized).
    variations.append(cv2.GaussianBlur(face_image, (5, 5), 0))

    return variations


def find_employee_folder(employee_id):
    """Return the existing dataset folder for this employee ID, or None."""
    if not os.path.isdir(DATASET_DIR):
        return None
    prefix = f"{employee_id}_"
    for entry in os.listdir(DATASET_DIR):
        full_path = os.path.join(DATASET_DIR, entry)
        if os.path.isdir(full_path) and entry.startswith(prefix):
            return full_path
    return None


def safe_folder_name(name):
    """Turn 'Ali Khan' into 'Ali_Khan' so it is safe inside a folder name."""
    cleaned = "".join(ch for ch in name if ch.isalnum() or ch in (" ", "_", "-"))
    return cleaned.strip().replace(" ", "_")


def save_labels(labels):
    """Write the employee ID -> name mapping to dataset/labels.json."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    with open(DATASET_LABELS_FILE, "w", encoding="utf-8") as file_handle:
        json.dump(labels, file_handle, indent=4, ensure_ascii=False)


def import_photos_for_employee(employee_id, employee_name, file_paths,
                               face_cascade, use_augmentation=True,
                               progress_callback=None, extra_faces=None):
    """
    Build dataset images for one employee from two possible sources:

      file_paths  - photo files chosen with the Browse button
      extra_faces - faces already cropped by the live camera capture window

    Either may be empty. Returns a dictionary describing what happened, so the
    interface can show a useful report instead of a bare success/failure.
    """
    os.makedirs(DATASET_DIR, exist_ok=True)

    folder = find_employee_folder(employee_id)
    if folder is None:
        folder = os.path.join(DATASET_DIR,
                              f"{employee_id}_{safe_folder_name(employee_name)}")
    os.makedirs(folder, exist_ok=True)

    # Continue the numbering so existing images are never overwritten.
    existing_count = len([f for f in os.listdir(folder)
                          if f.lower().endswith(".jpg")])
    saved = 0
    accepted_photos = 0
    rejected_photos = []

    def store(face_image):
        """Write one face image into the employee folder."""
        nonlocal saved
        saved += 1
        file_name = f"User.{employee_id}.{existing_count + saved}.jpg"
        cv2.imwrite(os.path.join(folder, file_name), face_image)

    # ---- Pass 1: one face per supplied photo -------------------------------
    accepted_faces = []

    # Faces captured live at the camera are already cropped and the right size,
    # so they go straight in.
    for face_image in (extra_faces or []):
        accepted_faces.append(face_image)
        store(face_image)
    camera_faces = len(extra_faces or [])

    for index, path in enumerate(file_paths, start=1):
        if progress_callback is not None:
            progress_callback(f"Reading photo {index} of {len(file_paths)}...")

        image = read_image_unicode_safe(path)
        if image is None:
            rejected_photos.append((os.path.basename(path),
                                    "not a readable image"))
            continue

        face_image = extract_face_from_image(image, face_cascade)
        if face_image is None:
            rejected_photos.append((os.path.basename(path),
                                    "no face could be detected"))
            continue

        accepted_faces.append(face_image)
        accepted_photos += 1
        store(face_image)

    # ---- Pass 2: augmentation when there are too few real photos -----------
    augmented = 0
    if use_augmentation and accepted_faces:
        total_after = existing_count + saved
        variation_index = 0
        # Loop over the real faces repeatedly, adding one variation of each,
        # until the folder holds a reasonable number of training images.
        while total_after + augmented < AUGMENTATION_TARGET:
            face_image = accepted_faces[variation_index % len(accepted_faces)]
            variations = make_face_variations(face_image)
            chosen = variations[(variation_index // len(accepted_faces))
                                % len(variations)]
            store(chosen)
            augmented += 1
            variation_index += 1
            # Safety stop so the loop can never run away.
            if variation_index > 500:
                break

    if saved == 0:
        # Nothing usable - do not leave an empty folder behind.
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)

    return {
        "folder": folder,
        "saved": saved,
        "accepted_photos": accepted_photos,
        "camera_faces": camera_faces,
        "augmented": augmented,
        "rejected": rejected_photos,
        "total_in_folder": existing_count + saved,
    }


def load_dataset_labels():
    """
    Load the employee list from dataset/labels.json specifically.

    load_labels() prefers the copy stored next to the trained model, which is
    correct while recognizing. When RETRAINING, however, the dataset folder is
    the source of truth - the trainer copy is about to be replaced and may not
    yet contain employees who were added after the last training run.
    """
    if os.path.exists(DATASET_LABELS_FILE):
        try:
            with open(DATASET_LABELS_FILE, "r", encoding="utf-8") as file_handle:
                data = json.load(file_handle)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


# ============================================================================
# REMOVING AN EMPLOYEE
# ============================================================================
#
# When somebody leaves the company or the school, their face images must be
# deleted. Face data is biometric personal information: keeping it after the
# person has gone serves no purpose and is exactly what the privacy note in the
# README promises not to do.

def list_registered_employees():
    """
    Build a list describing everybody currently registered.

    It reads the dataset folders rather than only labels.json, so a folder left
    behind without a label entry (or the other way round) is still visible and
    can be cleaned up.
    """
    labels = load_dataset_labels()
    employees = {}

    # Employees that have a dataset folder.
    if os.path.isdir(DATASET_DIR):
        for entry in sorted(os.listdir(DATASET_DIR)):
            folder_path = os.path.join(DATASET_DIR, entry)
            if not os.path.isdir(folder_path) or "_" not in entry:
                continue
            id_part = entry.split("_", 1)[0]
            if not id_part.isdigit():
                continue
            image_count = len([f for f in os.listdir(folder_path)
                               if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            employees[id_part] = {
                "id": id_part,
                "name": labels.get(id_part, entry.split("_", 1)[1]),
                "folder": folder_path,
                "images": image_count,
            }

    # Employees that appear in labels.json but have no folder any more.
    for employee_id, name in labels.items():
        if employee_id not in employees:
            employees[employee_id] = {
                "id": employee_id,
                "name": name,
                "folder": None,
                "images": 0,
            }

    return [employees[key] for key in sorted(employees, key=int)]


def count_attendance_records(employee_id):
    """How many attendance rows exist for this employee."""
    return sum(1 for row in read_attendance_rows()
               if row and str(row[0]).strip() == str(employee_id))


def delete_attendance_records(employee_id):
    """
    Rewrite attendance.csv without this employee's rows.
    Returns how many rows were removed.
    """
    rows = read_attendance_rows()
    kept = [row for row in rows if not (row and
                                        str(row[0]).strip() == str(employee_id))]
    removed = len(rows) - len(kept)

    with open(ATTENDANCE_FILE, "w", newline="", encoding="utf-8") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(CSV_HEADER)
        writer.writerows(kept)
    return removed


def delete_employee(employee_id, remove_attendance=False):
    """
    Permanently remove one employee.

    Always deletes: the folder of face images, and the entry in labels.json.
    Optionally deletes: their rows in attendance.csv.

    Returns a dictionary describing exactly what was removed.
    """
    employee_id = str(employee_id)
    labels = load_dataset_labels()
    name = labels.get(employee_id, f"ID {employee_id}")

    deleted_images = 0
    folder_removed = False

    # --- Delete the face images ------------------------------------------
    folder = find_employee_folder(employee_id)
    if folder is not None and os.path.isdir(folder):
        deleted_images = len([f for f in os.listdir(folder)
                              if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        shutil.rmtree(folder)
        folder_removed = True

    # --- Remove them from the employee list --------------------------------
    if employee_id in labels:
        del labels[employee_id]
        save_labels(labels)

    # --- Optionally remove their attendance history ------------------------
    removed_records = 0
    if remove_attendance:
        removed_records = delete_attendance_records(employee_id)

    return {
        "id": employee_id,
        "name": name,
        "deleted_images": deleted_images,
        "folder_removed": folder_removed,
        "removed_records": removed_records,
        "employees_left": len(labels),
    }


# ============================================================================
# MAIN APPLICATION
# ============================================================================

class AttendanceApp:
    """The Tkinter window and all of its behaviour."""

    def __init__(self, root):
        self.root = root
        self.root.title("AI Facial Recognition Employee Attendance System")
        self.root.configure(bg=COLOR_BG)
        self.root.resizable(False, False)

        # --- Runtime state ---------------------------------------------------
        self.camera = None                 # cv2.VideoCapture while running
        self.is_running = False            # True while the camera loop is active
        self.current_frame_image = None    # keeps a reference so Tk shows it
        self.after_job = None              # id of the scheduled frame update

        self.recognizer = None
        self.labels = load_labels()
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

        # employee_id -> how many frames in a row we have recognized them
        self.consecutive_hits = {}
        # employees we have already told the user about in this session
        self.already_notified = set()
        # employee IDs that already have a record today
        self.marked_today = get_ids_marked_today()

        ensure_attendance_file()
        self.build_interface()
        self.center_window()

        # Close the camera cleanly if the user clicks the window's X button.
        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)

        self.log("Application started.")
        self.check_startup_requirements()

    # ------------------------------------------------------------------
    # Interface
    # ------------------------------------------------------------------

    def build_interface(self):
        # --- Header ---------------------------------------------------------
        header = tk.Frame(self.root, bg=COLOR_ACCENT, height=70)
        header.pack(fill="x")
        tk.Label(
            header,
            text="Facial Recognition Employee Attendance System",
            bg=COLOR_ACCENT, fg="#0f1622",
            font=("Segoe UI", 17, "bold"),
        ).pack(pady=(12, 0))
        tk.Label(
            header,
            text="Python  |  OpenCV Haar Cascade  |  LBPH Face Recognizer",
            bg=COLOR_ACCENT, fg="#12304f",
            font=("Segoe UI", 9),
        ).pack(pady=(0, 10))

        body = tk.Frame(self.root, bg=COLOR_BG)
        body.pack(padx=16, pady=14)

        # --- Left side: webcam area ------------------------------------------
        left = tk.Frame(body, bg=COLOR_BG)
        left.grid(row=0, column=0, sticky="n")

        # IMPORTANT: a tk.Label's width/height options are measured in
        # CHARACTERS and LINES, not pixels. To get an exact pixel size we put
        # the label inside a Frame (whose width/height ARE pixels) and switch
        # off geometry propagation so the frame keeps its size.
        video_container = tk.Frame(left, width=VIDEO_WIDTH, height=VIDEO_HEIGHT,
                                   bg="#11161f")
        video_container.pack()
        video_container.pack_propagate(False)

        self.video_label = tk.Label(
            video_container,
            text="\n\nCamera is off\n\nClick 'Start Camera' to begin",
            bg="#11161f", fg=COLOR_MUTED,
            font=("Segoe UI", 12),
        )
        self.video_label.pack(expand=True, fill="both")

        # --- Buttons ---------------------------------------------------------
        buttons = tk.Frame(left, bg=COLOR_BG)
        buttons.pack(pady=12)

        self.start_button = self.make_button(buttons, "Start Camera",
                                             self.start_camera, COLOR_OK)
        self.stop_button = self.make_button(buttons, "Stop Camera",
                                            self.stop_camera, COLOR_WARN)
        self.view_button = self.make_button(buttons, "View Attendance",
                                            self.view_attendance, COLOR_ACCENT)
        self.add_button = self.make_button(buttons, "Add Employee",
                                           self.open_add_employee_window,
                                           COLOR_ACCENT)
        self.manage_button = self.make_button(buttons, "Manage Employees",
                                              self.open_manage_employees_window,
                                              COLOR_ACCENT)
        self.train_button = self.make_button(buttons, "Retrain Model",
                                             self.retrain_model, COLOR_WARN)
        self.exit_button = self.make_button(buttons, "Exit",
                                            self.on_exit, COLOR_ERROR)

        # Two rows of four keeps the buttons inside the width of the video.
        self.start_button.grid(row=0, column=0, padx=5, pady=4)
        self.stop_button.grid(row=0, column=1, padx=5, pady=4)
        self.view_button.grid(row=0, column=2, padx=5, pady=4)
        self.add_button.grid(row=0, column=3, padx=5, pady=4)
        self.manage_button.grid(row=1, column=0, padx=5, pady=4)
        self.train_button.grid(row=1, column=1, padx=5, pady=4)
        self.exit_button.grid(row=1, column=2, padx=5, pady=4)
        self.stop_button.configure(state="disabled")

        # --- Right side: status panel ----------------------------------------
        right = tk.Frame(body, bg=COLOR_PANEL, width=330)
        right.grid(row=0, column=1, sticky="n", padx=(16, 0))

        tk.Label(right, text="STATUS", bg=COLOR_PANEL, fg=COLOR_MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14, pady=(14, 2))

        self.status_label = tk.Label(
            right, text="Camera stopped", bg=COLOR_PANEL, fg=COLOR_TEXT,
            font=("Segoe UI", 13, "bold"), wraplength=300, justify="left",
        )
        self.status_label.pack(anchor="w", padx=14, pady=(0, 12))

        tk.Label(right, text="ACTIVITY LOG", bg=COLOR_PANEL, fg=COLOR_MUTED,
                 font=("Segoe UI", 9, "bold")).pack(anchor="w", padx=14)

        log_frame = tk.Frame(right, bg=COLOR_PANEL)
        log_frame.pack(padx=14, pady=(4, 12))

        scrollbar = tk.Scrollbar(log_frame)
        scrollbar.pack(side="right", fill="y")

        self.log_box = tk.Text(
            log_frame, width=38, height=17, bg="#11161f", fg=COLOR_TEXT,
            font=("Consolas", 9), relief="flat", wrap="word",
            yscrollcommand=scrollbar.set,
        )
        self.log_box.pack(side="left")
        self.log_box.configure(state="disabled")
        scrollbar.configure(command=self.log_box.yview)

        self.summary_label = tk.Label(
            right, text="", bg=COLOR_PANEL, fg=COLOR_MUTED,
            font=("Segoe UI", 9), justify="left", wraplength=300,
        )
        self.summary_label.pack(anchor="w", padx=14, pady=(0, 14))
        self.refresh_summary()

    def center_window(self):
        """Size the window to fit its contents and place it in the middle."""
        # update_idletasks() forces Tkinter to calculate the real layout size
        # before we ask for it, otherwise the numbers would still be 1x1.
        self.root.update_idletasks()
        window_width = self.root.winfo_reqwidth()
        window_height = self.root.winfo_reqheight()
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        position_x = max(0, (screen_width - window_width) // 2)
        position_y = max(0, (screen_height - window_height) // 3)
        self.root.geometry(f"{window_width}x{window_height}+{position_x}+{position_y}")

    def make_button(self, parent, text, command, colour):
        """Create one styled button."""
        return tk.Button(
            parent, text=text, command=command,
            bg=colour, fg="#0f1622", activebackground=colour,
            font=("Segoe UI", 10, "bold"), relief="flat",
            width=15, height=2, cursor="hand2",
        )

    # ------------------------------------------------------------------
    # Status helpers
    # ------------------------------------------------------------------

    def set_status(self, message, colour=COLOR_TEXT):
        self.status_label.configure(text=message, fg=colour)

    def log(self, message):
        """Append a timestamped line to the activity log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_box.configure(state="normal")
        self.log_box.insert("end", f"[{timestamp}] {message}\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def refresh_summary(self):
        today = datetime.now().strftime("%Y-%m-%d")
        self.summary_label.configure(
            text=(f"Date: {today}\n"
                  f"Registered employees: {len(self.labels)}\n"
                  f"Marked present today: {len(self.marked_today)}\n"
                  f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
        )

    # ------------------------------------------------------------------
    # Startup checks
    # ------------------------------------------------------------------

    def check_startup_requirements(self):
        """Warn early about a missing contrib package, dataset or model."""
        if not hasattr(cv2, "face"):
            self.set_status("opencv-contrib-python is missing", COLOR_ERROR)
            self.log("ERROR: cv2.face not available.")
            messagebox.showerror(
                "Wrong OpenCV package",
                "The LBPH recognizer (cv2.face) is not available.\n\n"
                "You have plain 'opencv-python' installed.\n\n"
                "Fix it with:\n"
                "  pip uninstall -y opencv-python opencv-contrib-python\n"
                "  pip install opencv-contrib-python",
            )
            return

        if self.face_cascade.empty():
            self.set_status("Haar Cascade file not found", COLOR_ERROR)
            self.log("ERROR: Haar Cascade could not be loaded.")
            return

        if not os.path.isdir(DATASET_DIR) or not any(
            os.path.isdir(os.path.join(DATASET_DIR, entry))
            for entry in os.listdir(DATASET_DIR)
        ):
            self.set_status("No employee dataset found", COLOR_WARN)
            self.log("No dataset. Run: python capture_faces.py")
            return

        if not os.path.exists(TRAINER_FILE):
            self.set_status("Trained model not found", COLOR_WARN)
            self.log("No trainer.yml. Run: python train_model.py")
            return

        self.log(f"{len(self.labels)} employee(s) registered.")
        self.set_status("Ready. Click 'Start Camera'.", COLOR_OK)

    def load_recognizer(self):
        """
        Load trainer/trainer.yml into an LBPH recognizer.
        Returns True on success, and explains the problem to the user on failure.
        """
        if not hasattr(cv2, "face"):
            messagebox.showerror(
                "Wrong OpenCV package",
                "cv2.face is missing. Install the contrib build:\n\n"
                "  pip install opencv-contrib-python",
            )
            return False

        if not os.path.exists(TRAINER_FILE):
            messagebox.showerror(
                "Trained model missing",
                "The file trainer/trainer.yml was not found.\n\n"
                "Please train the model first:\n\n"
                "    python train_model.py\n\n"
                "If you have not registered anybody yet, run this first:\n\n"
                "    python capture_faces.py",
            )
            self.set_status("Trained model not found", COLOR_ERROR)
            return False

        try:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(TRAINER_FILE)
        except cv2.error:
            messagebox.showerror(
                "Model could not be loaded",
                "trainer/trainer.yml exists but could not be read.\n\n"
                "Delete the trainer folder and run:\n\n"
                "    python train_model.py",
            )
            self.set_status("Model could not be loaded", COLOR_ERROR)
            return False

        # Reload labels in case new employees were trained since startup.
        self.labels = load_labels()
        if not self.labels:
            messagebox.showwarning(
                "Employee list missing",
                "No labels.json was found, so names cannot be shown.\n\n"
                "Run python capture_faces.py and then python train_model.py.",
            )
        return True

    # ------------------------------------------------------------------
    # Camera control
    # ------------------------------------------------------------------

    def start_camera(self):
        if self.is_running:
            return

        if not self.load_recognizer():
            return

        if sys.platform.startswith("win"):
            self.camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            self.camera = cv2.VideoCapture(CAMERA_INDEX)

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            messagebox.showerror(
                "Webcam error",
                "Could not open webcam.\n\n"
                "Please check that your camera is connected and not being "
                "used by another application.",
            )
            self.set_status("Could not open webcam", COLOR_ERROR)
            self.log("ERROR: webcam could not be opened.")
            return

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)

        # Refresh today's records in case the CSV changed while the app was open.
        self.marked_today = get_ids_marked_today()
        self.consecutive_hits.clear()
        self.already_notified.clear()

        self.is_running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.set_status("Camera running...", COLOR_OK)
        self.log("Camera started.")
        self.refresh_summary()

        self.update_frame()

    def stop_camera(self):
        if not self.is_running:
            return

        self.is_running = False

        # Cancel the scheduled frame update so nothing runs after release().
        if self.after_job is not None:
            self.root.after_cancel(self.after_job)
            self.after_job = None

        if self.camera is not None:
            self.camera.release()
            self.camera = None

        self.current_frame_image = None
        self.video_label.configure(
            image="", text="\n\nCamera is off\n\nClick 'Start Camera' to begin"
        )
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.set_status("Camera stopped", COLOR_MUTED)
        self.log("Camera stopped.")

    # ------------------------------------------------------------------
    # The recognition loop
    # ------------------------------------------------------------------

    def update_frame(self):
        """
        Grab one frame, run detection + recognition on it, draw the result and
        schedule itself again. Using root.after() instead of a while-loop is
        what keeps the Tkinter window responsive (no freezing).
        """
        if not self.is_running or self.camera is None:
            return

        success, frame = self.camera.read()
        if not success:
            self.log("Warning: could not read a frame from the camera.")
            self.set_status("Lost connection to the camera", COLOR_ERROR)
            self.stop_camera()
            return

        # Mirror the image so it feels like a mirror to the user.
        frame = cv2.flip(frame, 1)

        # ---- STEP 1: grayscale -------------------------------------------
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- STEP 2: face DETECTION (Haar Cascade) ------------------------
        faces = self.face_cascade.detectMultiScale(
            gray_frame, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
        )

        seen_this_frame = set()

        if len(faces) == 0:
            self.set_status("Camera running... no face detected", COLOR_MUTED)

        for (x, y, width, height) in faces:
            # ---- STEP 3: extract and normalise the face -------------------
            face_region = gray_frame[y:y + height, x:x + width]
            face_region = cv2.resize(face_region, FACE_IMAGE_SIZE)

            # ---- STEP 4: face RECOGNITION (LBPH) --------------------------
            # predict() returns the best matching label and a distance.
            # Remember: SMALLER confidence = BETTER match.
            predicted_id, confidence = self.recognizer.predict(face_region)

            if confidence < CONFIDENCE_THRESHOLD:
                employee_id = str(predicted_id)
                employee_name = self.labels.get(employee_id, f"ID {employee_id}")
                box_colour = (0, 200, 120)          # green  (BGR)
                caption = f"{employee_name} ({confidence:.0f})"
                seen_this_frame.add(employee_id)
                self.handle_recognition(employee_id, employee_name)
            else:
                box_colour = (80, 80, 255)          # red    (BGR)
                caption = f"Unknown ({confidence:.0f})"
                self.set_status("Unknown face - attendance not marked", COLOR_WARN)

            # ---- STEP 5: draw the result ----------------------------------
            cv2.rectangle(frame, (x, y), (x + width, y + height), box_colour, 2)
            cv2.rectangle(frame, (x, y + height - 30), (x + width, y + height),
                          box_colour, cv2.FILLED)
            cv2.putText(frame, caption, (x + 6, y + height - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2)

        # Anybody who was not seen in this frame loses their streak.
        for employee_id in list(self.consecutive_hits):
            if employee_id not in seen_this_frame:
                self.consecutive_hits[employee_id] = 0

        # ---- STEP 6: show the frame inside Tkinter ------------------------
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        self.current_frame_image = ImageTk.PhotoImage(image=pil_image)
        self.video_label.configure(image=self.current_frame_image, text="")

        # Schedule the next frame.
        self.after_job = self.root.after(FRAME_DELAY_MS, self.update_frame)

    def handle_recognition(self, employee_id, employee_name):
        """
        Called every frame a known employee is on screen.
        Marks attendance once the person has been stable for a few frames.
        """
        hits = self.consecutive_hits.get(employee_id, 0) + 1
        self.consecutive_hits[employee_id] = hits

        if hits < REQUIRED_CONSECUTIVE_HITS:
            self.set_status(f"Face detected - verifying {employee_name}...",
                            COLOR_TEXT)
            return

        if employee_id in self.marked_today:
            self.set_status(f"{employee_name} is already marked present today",
                            COLOR_WARN)
            if employee_id not in self.already_notified:
                self.already_notified.add(employee_id)
                self.log(f"{employee_name} is already marked present today.")
            return

        # ---- Write the attendance record --------------------------------
        write_attendance(employee_id, employee_name)
        self.marked_today.add(employee_id)
        self.already_notified.add(employee_id)
        self.set_status(f"{employee_name} recognized\nAttendance marked "
                        f"successfully", COLOR_OK)
        self.log(f"{employee_name} (ID {employee_id}) - attendance marked.")
        self.refresh_summary()

    # ------------------------------------------------------------------
    # Add an employee from photo files
    # ------------------------------------------------------------------

    def open_add_employee_window(self):
        """
        Register a new employee from photographs they have sent you, instead of
        capturing them live at the webcam.
        """
        if self.face_cascade.empty():
            messagebox.showerror(
                "Face detector missing",
                "The Haar Cascade file could not be loaded, so photos cannot "
                "be processed.\n\nThis usually means OpenCV 5.x is installed, "
                "which no longer bundles the cascade files.\n\nFix it with:\n"
                "  pip install \"opencv-contrib-python<5.0.0\"",
            )
            return

        window = tk.Toplevel(self.root)
        window.title("Add Employee")
        window.configure(bg=COLOR_BG)
        window.resizable(False, False)

        selected_files = []   # photo files chosen with Browse
        captured_faces = []   # faces captured live at the camera

        tk.Label(window, text="Add Employee", bg=COLOR_BG,
                 fg=COLOR_TEXT, font=("Segoe UI", 15, "bold")
                 ).pack(pady=(16, 2), padx=24)
        tk.Label(window,
                 text="Capture the face at the camera, or browse for photos\n"
                      "the employee has sent you. You can use both.\n"
                      "Only register people who have given permission.",
                 bg=COLOR_BG, fg=COLOR_MUTED, font=("Segoe UI", 9),
                 justify="center").pack(pady=(0, 14), padx=24)

        form = tk.Frame(window, bg=COLOR_BG)
        form.pack(padx=24, fill="x")

        # --- Employee ID ----------------------------------------------------
        tk.Label(form, text="Employee ID", bg=COLOR_BG, fg=COLOR_MUTED,
                 font=("Segoe UI", 9, "bold")).grid(row=0, column=0,
                                                    sticky="w", pady=(0, 2))
        id_entry = tk.Entry(form, width=34, bg="#11161f", fg=COLOR_TEXT,
                            insertbackground=COLOR_TEXT, relief="flat",
                            font=("Segoe UI", 11))
        id_entry.grid(row=1, column=0, sticky="we", ipady=5, pady=(0, 12))

        # --- Employee name --------------------------------------------------
        tk.Label(form, text="Employee Name", bg=COLOR_BG, fg=COLOR_MUTED,
                 font=("Segoe UI", 9, "bold")).grid(row=2, column=0,
                                                    sticky="w", pady=(0, 2))
        name_entry = tk.Entry(form, width=34, bg="#11161f", fg=COLOR_TEXT,
                              insertbackground=COLOR_TEXT, relief="flat",
                              font=("Segoe UI", 11))
        name_entry.grid(row=3, column=0, sticky="we", ipady=5, pady=(0, 12))

        # --- Where the face images come from ----------------------------------
        tk.Label(form, text="Face Images", bg=COLOR_BG, fg=COLOR_MUTED,
                 font=("Segoe UI", 9, "bold")).grid(row=4, column=0,
                                                    sticky="w", pady=(0, 2))

        files_label = tk.Label(form, text="Nothing selected yet",
                               bg="#11161f", fg=COLOR_MUTED, width=34,
                               font=("Segoe UI", 9), anchor="w", padx=8,
                               justify="left")
        files_label.grid(row=5, column=0, sticky="we", ipady=8, pady=(0, 8))

        def describe_sources():
            """Show what has been gathered so far from both sources."""
            parts = []
            if captured_faces:
                parts.append(f"{len(captured_faces)} from camera")
            if selected_files:
                parts.append(f"{len(selected_files)} photo(s)")
            if not parts:
                files_label.configure(text="Nothing selected yet", fg=COLOR_MUTED)
            else:
                files_label.configure(text="  +  ".join(parts), fg=COLOR_TEXT)

        def use_camera():
            employee_name = name_entry.get().strip() or "this employee"
            faces = self.capture_faces_with_camera(window, employee_name)
            if not faces:
                status_label.configure(text="Camera capture cancelled - "
                                            "nothing was added.", fg=COLOR_WARN)
                return
            captured_faces.clear()
            captured_faces.extend(faces)
            describe_sources()
            status_label.configure(
                text=f"{len(faces)} face image(s) captured from the camera.",
                fg=COLOR_OK)

        def choose_files():
            paths = filedialog.askopenfilenames(
                parent=window,
                title="Select the employee's photos",
                filetypes=IMPORT_FILE_TYPES,
            )
            if not paths:
                return
            selected_files.clear()
            selected_files.extend(paths)
            describe_sources()
            if len(selected_files) < 4 and not captured_faces:
                status_label.configure(
                    text="Tip: 5-10 different photos give much better results.",
                    fg=COLOR_WARN)
            else:
                status_label.configure(text="", fg=COLOR_MUTED)

        source_row = tk.Frame(form, bg=COLOR_BG)
        source_row.grid(row=6, column=0, pady=(0, 10))
        self.make_button(source_row, "Use Camera", use_camera,
                         COLOR_OK).grid(row=0, column=0, padx=4)
        self.make_button(source_row, "Browse Photos...", choose_files,
                         COLOR_ACCENT).grid(row=0, column=1, padx=4)

        # --- Augmentation option ---------------------------------------------
        augment_variable = tk.BooleanVar(value=True)
        tk.Checkbutton(
            form,
            text="Create extra variations (recommended)",
            variable=augment_variable, bg=COLOR_BG, fg=COLOR_TEXT,
            selectcolor="#11161f", activebackground=COLOR_BG,
            activeforeground=COLOR_TEXT, font=("Segoe UI", 9),
            anchor="w",
        ).grid(row=7, column=0, sticky="w")

        tk.Label(form,
                 text="Mirrored, brighter, darker, tilted and webcam-quality\n"
                      "copies of each face, so a few photos are still enough.",
                 bg=COLOR_BG, fg=COLOR_MUTED, font=("Segoe UI", 8),
                 justify="left").grid(row=8, column=0, sticky="w",
                                      padx=(22, 0), pady=(0, 10))

        status_label = tk.Label(window, text="", bg=COLOR_BG, fg=COLOR_MUTED,
                                font=("Segoe UI", 9), wraplength=330,
                                justify="left")
        status_label.pack(padx=24, pady=(0, 6), anchor="w")

        # --- Submit -----------------------------------------------------------
        def submit():
            employee_id_text = id_entry.get().strip()
            employee_name = name_entry.get().strip()

            # Validation, exactly like capture_faces.py does at the terminal.
            if not employee_id_text.isdigit() or int(employee_id_text) <= 0:
                messagebox.showwarning(
                    "Invalid Employee ID",
                    "The Employee ID must be a positive whole number "
                    "(1, 2, 3 ...).", parent=window)
                return
            if employee_name == "" or safe_folder_name(employee_name) == "":
                messagebox.showwarning(
                    "Invalid name",
                    "Please enter the employee's name.", parent=window)
                return
            if not selected_files and not captured_faces:
                messagebox.showwarning(
                    "No face images",
                    "Capture the employee at the camera, or browse for at "
                    "least one photo of them.",
                    parent=window)
                return

            employee_id = int(employee_id_text)
            # Read the DATASET list, not the trainer copy: employees added
            # since the last training run only exist in the dataset copy, and
            # they must not be lost when this new employee is written.
            existing_labels = load_dataset_labels()
            existing_name = existing_labels.get(str(employee_id))
            if existing_name is not None and existing_name != employee_name:
                proceed = messagebox.askyesno(
                    "ID already in use",
                    f"Employee ID {employee_id} is already registered as "
                    f"'{existing_name}'.\n\nDo you want to rename this ID to "
                    f"'{employee_name}' and add the new photos to the same "
                    f"person?",
                    parent=window)
                if not proceed:
                    return

            def report(message):
                """Show progress without letting the window look frozen."""
                status_label.configure(text=message, fg=COLOR_TEXT)
                window.update_idletasks()

            report("Processing images...")
            result = import_photos_for_employee(
                employee_id, employee_name, selected_files,
                self.face_cascade,
                use_augmentation=augment_variable.get(),
                progress_callback=report,
                extra_faces=captured_faces,
            )

            # --- No usable image at all --------------------------------------
            if result["saved"] == 0:
                reasons = "\n".join(f"  - {name}: {why}"
                                    for name, why in result["rejected"][:8])
                messagebox.showerror(
                    "No faces found",
                    "None of the selected photos contained a face that could "
                    "be detected.\n\n" + reasons +
                    "\n\nTips:\n"
                    "  - Use clear, front-facing photos\n"
                    "  - One person per photo works best\n"
                    "  - Avoid sunglasses, masks and heavy shadows\n"
                    "  - Make sure the face is not too small in the picture\n"
                    "  - Or use the 'Use Camera' button instead",
                    parent=window)
                status_label.configure(text="Nothing was saved.", fg=COLOR_ERROR)
                return

            # --- Save the name and refresh ------------------------------------
            existing_labels[str(employee_id)] = employee_name
            save_labels(existing_labels)
            self.labels = existing_labels
            self.refresh_summary()

            summary_lines = []
            if result["camera_faces"]:
                summary_lines.append(f"{result['camera_faces']} image(s) "
                                     f"captured at the camera.")
            if selected_files:
                summary_lines.append(f"{result['accepted_photos']} of "
                                     f"{len(selected_files)} photo(s) "
                                     f"contained a usable face.")
            summary_lines.append(f"{result['saved']} training image(s) saved "
                                 f"({result['augmented']} generated variations).")
            summary_lines.append(f"Folder now holds "
                                 f"{result['total_in_folder']} image(s).")
            summary = "\n".join(summary_lines)

            if result["rejected"]:
                skipped = "\n".join(f"  - {name}: {why}"
                                    for name, why in result["rejected"][:6])
                summary += f"\n\nSkipped:\n{skipped}"

            if result["total_in_folder"] < MIN_RECOMMENDED_IMAGES:
                summary += ("\n\nThis is still a small dataset. Adding a few "
                            "more photos will improve accuracy.")

            source = []
            if result["camera_faces"]:
                source.append("camera")
            if selected_files:
                source.append("photos")
            self.log(f"{employee_name} (ID {employee_id}) added from "
                     f"{' + '.join(source)}: {result['saved']} image(s).")

            # --- Offer to retrain straight away -------------------------------
            retrain_now = messagebox.askyesno(
                "Employee added",
                summary + "\n\nThe model must be retrained before "
                          f"{employee_name} can be recognized.\n\n"
                          "Retrain now?",
                parent=window)

            window.destroy()
            if retrain_now:
                self.retrain_model()

        button_row = tk.Frame(window, bg=COLOR_BG)
        button_row.pack(pady=(4, 18))
        self.make_button(button_row, "Add Employee", submit,
                         COLOR_OK).grid(row=0, column=0, padx=6)
        self.make_button(button_row, "Cancel", window.destroy,
                         COLOR_MUTED).grid(row=0, column=1, padx=6)

        window.transient(self.root)
        id_entry.focus_set()

    # ------------------------------------------------------------------
    # Capturing an employee's face live, from inside the application
    # ------------------------------------------------------------------

    def capture_faces_with_camera(self, parent, employee_name="this employee",
                                  target=None):
        """
        Open a modal window showing the webcam and collect face images until
        `target` have been captured. Returns a list of grayscale 200x200 faces
        (empty if the user cancelled or the camera could not be opened).

        This is the same job capture_faces.py does at the terminal, moved into
        the application so a person standing next to you can be enrolled
        without leaving the app.
        """
        if target is None:
            target = CAPTURE_TARGET

        # The attendance camera and this window cannot both hold the webcam.
        if self.is_running:
            self.stop_camera()

        if sys.platform.startswith("win"):
            camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
        else:
            camera = cv2.VideoCapture(CAMERA_INDEX)

        if not camera.isOpened():
            camera.release()
            messagebox.showerror(
                "Webcam error",
                "Could not open webcam.\n\n"
                "Please check that your camera is connected and not being "
                "used by another application.",
                parent=parent)
            return []

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_HEIGHT)

        collected = []
        state = {"running": True, "frame_number": 0, "photo": None}

        window = tk.Toplevel(parent)
        window.title("Capture Face from Camera")
        window.configure(bg=COLOR_BG)
        window.resizable(False, False)

        tk.Label(window, text=f"Capturing: {employee_name}", bg=COLOR_BG,
                 fg=COLOR_TEXT, font=("Segoe UI", 13, "bold")).pack(pady=(14, 2))
        tk.Label(window,
                 text="Look at the camera and turn your head slowly left, "
                      "right, up and down.\nChange your expression a little "
                      "so the images are varied.",
                 bg=COLOR_BG, fg=COLOR_MUTED, font=("Segoe UI", 9),
                 justify="center").pack(pady=(0, 10))

        preview_container = tk.Frame(window, width=VIDEO_WIDTH,
                                     height=VIDEO_HEIGHT, bg="#11161f")
        preview_container.pack(padx=16)
        preview_container.pack_propagate(False)
        preview = tk.Label(preview_container, bg="#11161f")
        preview.pack(expand=True, fill="both")

        progress_label = tk.Label(window, text=f"0 / {target} captured",
                                  bg=COLOR_BG, fg=COLOR_ACCENT,
                                  font=("Segoe UI", 12, "bold"))
        progress_label.pack(pady=(10, 4))

        hint_label = tk.Label(window, text="Waiting for a face...", bg=COLOR_BG,
                              fg=COLOR_MUTED, font=("Segoe UI", 9))
        hint_label.pack(pady=(0, 8))

        def shut_down():
            """Release the camera once, whichever way the window is closed."""
            state["running"] = False
            if camera.isOpened():
                camera.release()
            if window.winfo_exists():
                window.destroy()

        def finish():
            shut_down()

        def cancel():
            collected.clear()
            shut_down()

        def tick():
            """Grab one frame, save a face if one is visible, then repeat."""
            if not state["running"] or not window.winfo_exists():
                return

            success, frame = camera.read()
            if not success:
                hint_label.configure(text="Could not read from the camera.",
                                     fg=COLOR_ERROR)
                shut_down()
                return

            frame = cv2.flip(frame, 1)
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray_frame, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))

            state["frame_number"] += 1

            if len(faces) == 0:
                hint_label.configure(text="No face detected - move into view "
                                          "and check the lighting.",
                                     fg=COLOR_WARN)
            else:
                # Use the largest face, in case somebody walks past behind.
                x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
                cv2.rectangle(frame, (x, y), (x + width, y + height),
                              (0, 200, 120), 2)

                # Only save every third frame. Consecutive frames look almost
                # identical, and near-duplicates teach LBPH very little.
                if len(collected) < target and state["frame_number"] % 3 == 0:
                    face_region = gray_frame[y:y + height, x:x + width]
                    if face_region.size > 0:
                        collected.append(cv2.resize(face_region, FACE_IMAGE_SIZE))
                        progress_label.configure(
                            text=f"{len(collected)} / {target} captured")

                hint_label.configure(text="Face detected - keep moving slowly.",
                                     fg=COLOR_OK)

            if len(collected) >= target:
                hint_label.configure(text="Done - all images captured.",
                                     fg=COLOR_OK)
                window.after(400, finish)
                return

            # Show the frame.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            state["photo"] = ImageTk.PhotoImage(image=Image.fromarray(rgb_frame))
            preview.configure(image=state["photo"])

            window.after(FRAME_DELAY_MS, tick)

        button_row = tk.Frame(window, bg=COLOR_BG)
        button_row.pack(pady=(0, 16))
        self.make_button(button_row, "Stop and Use", finish,
                         COLOR_OK).grid(row=0, column=0, padx=6)
        self.make_button(button_row, "Cancel", cancel,
                         COLOR_MUTED).grid(row=0, column=1, padx=6)

        window.protocol("WM_DELETE_WINDOW", cancel)
        window.transient(parent)
        window.grab_set()          # make the window modal
        tick()
        parent.wait_window(window)  # wait here until the window closes

        return collected

    # ------------------------------------------------------------------
    # Managing and removing employees
    # ------------------------------------------------------------------

    def open_manage_employees_window(self):
        """
        Show everybody who is registered, and allow an employee who has left
        to be removed together with their face images.
        """
        window = tk.Toplevel(self.root)
        window.title("Manage Employees")
        window.configure(bg=COLOR_BG)
        window.geometry("720x520")

        tk.Label(window, text="Registered Employees", bg=COLOR_BG,
                 fg=COLOR_TEXT, font=("Segoe UI", 15, "bold")).pack(pady=(14, 2))
        tk.Label(window,
                 text="Remove an employee when they leave. Their face images "
                      "are deleted permanently.",
                 bg=COLOR_BG, fg=COLOR_MUTED, font=("Segoe UI", 9)).pack()

        table_frame = tk.Frame(window, bg=COLOR_BG)
        table_frame.pack(fill="both", expand=True, padx=16, pady=12)

        columns = ["Employee ID", "Name", "Face Images", "Attendance Records"]
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("Manage.Treeview", background="#11161f",
                        fieldbackground="#11161f", foreground=COLOR_TEXT,
                        rowheight=28, borderwidth=0)
        style.configure("Manage.Treeview.Heading", background=COLOR_PANEL,
                        foreground=COLOR_ACCENT, font=("Segoe UI", 10, "bold"))

        tree = ttk.Treeview(table_frame, columns=columns, show="headings",
                            style="Manage.Treeview", selectmode="browse")
        for column in columns:
            tree.heading(column, text=column)
            tree.column(column, anchor="center", width=160)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical",
                                  command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        info_label = tk.Label(window, text="", bg=COLOR_BG, fg=COLOR_MUTED,
                              font=("Segoe UI", 9), wraplength=680,
                              justify="left")
        info_label.pack(padx=16, anchor="w")

        def load_employees():
            """Fill the table from the dataset folder."""
            for item in tree.get_children():
                tree.delete(item)
            employees = list_registered_employees()
            for employee in employees:
                tree.insert("", "end", iid=employee["id"], values=(
                    employee["id"],
                    employee["name"],
                    employee["images"],
                    count_attendance_records(employee["id"]),
                ))
            if not employees:
                info_label.configure(
                    text="Nobody is registered yet. Use 'Add Employee' first.",
                    fg=COLOR_WARN)
            else:
                info_label.configure(
                    text=f"{len(employees)} employee(s) registered. "
                         f"Select one to remove them.",
                    fg=COLOR_MUTED)
            return employees

        load_employees()

        # ---- Deleting ------------------------------------------------------

        def remove_selected():
            selection = tree.selection()
            if not selection:
                messagebox.showinfo(
                    "Nobody selected",
                    "Please select the employee you want to remove.",
                    parent=window)
                return

            employee_id = selection[0]
            values = tree.item(employee_id, "values")
            employee_name = values[1]
            image_count = values[2]
            record_count = values[3]

            confirm_window = tk.Toplevel(window)
            confirm_window.title("Remove Employee")
            confirm_window.configure(bg=COLOR_BG)
            confirm_window.resizable(False, False)

            tk.Label(confirm_window, text=f"Remove {employee_name}?",
                     bg=COLOR_BG, fg=COLOR_ERROR,
                     font=("Segoe UI", 14, "bold")).pack(pady=(18, 6), padx=26)

            tk.Label(confirm_window,
                     text=(f"Employee ID: {employee_id}\n"
                           f"{image_count} face image(s) will be deleted "
                           f"permanently.\n\n"
                           f"This cannot be undone. To register them again "
                           f"later,\ntheir photos would have to be captured "
                           f"from scratch."),
                     bg=COLOR_BG, fg=COLOR_TEXT, font=("Segoe UI", 10),
                     justify="left").pack(padx=26, pady=(0, 14))

            # Attendance history is a separate decision from face data. Most
            # organisations must keep the attendance record for a period even
            # after the person has left, so this is OFF by default.
            delete_records = tk.BooleanVar(value=False)
            tk.Checkbutton(
                confirm_window,
                text=f"Also delete their {record_count} attendance record(s)",
                variable=delete_records, bg=COLOR_BG, fg=COLOR_TEXT,
                selectcolor="#11161f", activebackground=COLOR_BG,
                activeforeground=COLOR_TEXT, font=("Segoe UI", 9),
            ).pack(padx=26, anchor="w")

            tk.Label(confirm_window,
                     text="Leave this unticked to keep the attendance history\n"
                          "for your records. Only the face data is removed.",
                     bg=COLOR_BG, fg=COLOR_MUTED, font=("Segoe UI", 8),
                     justify="left").pack(padx=(48, 26), anchor="w",
                                          pady=(0, 14))

            def do_delete():
                # The model file is about to change, so release the camera.
                if self.is_running:
                    self.stop_camera()

                result = delete_employee(employee_id,
                                         remove_attendance=delete_records.get())
                confirm_window.destroy()

                self.labels = load_dataset_labels()
                self.marked_today = get_ids_marked_today()
                self.refresh_summary()
                load_employees()

                message = (f"{result['name']} has been removed.\n\n"
                           f"Face images deleted: {result['deleted_images']}\n")
                if result["removed_records"]:
                    message += (f"Attendance records deleted: "
                                f"{result['removed_records']}\n")
                else:
                    message += "Attendance history kept.\n"

                self.log(f"{result['name']} (ID {result['id']}) removed - "
                         f"{result['deleted_images']} image(s) deleted.")

                # --- The trained model still contains this person -----------
                if result["employees_left"] == 0:
                    # Nobody is left, so throw the model away entirely.
                    # Leaving it in place would let a deleted person still be
                    # recognized, which is the whole thing we are preventing.
                    for path in (TRAINER_FILE, TRAINER_LABELS_FILE):
                        if os.path.exists(path):
                            os.remove(path)
                    self.recognizer = None
                    self.set_status("No employees registered", COLOR_WARN)
                    self.log("Trained model deleted - no employees left.")
                    messagebox.showinfo(
                        "Employee removed",
                        message + "\nNobody is registered any more, so the "
                                  "trained model has been deleted too.",
                        parent=window)
                    return

                retrain = messagebox.askyesno(
                    "Employee removed",
                    message + f"\nThe trained model still contains "
                              f"{result['name']}'s face until it is rebuilt.\n\n"
                              f"Retrain now?",
                    parent=window)
                if retrain:
                    self.retrain_model()

            button_row = tk.Frame(confirm_window, bg=COLOR_BG)
            button_row.pack(pady=(0, 18))
            self.make_button(button_row, "Delete Permanently", do_delete,
                             COLOR_ERROR).grid(row=0, column=0, padx=6)
            self.make_button(button_row, "Cancel", confirm_window.destroy,
                             COLOR_MUTED).grid(row=0, column=1, padx=6)

            confirm_window.transient(window)
            confirm_window.grab_set()

        # ---- Viewing somebody's stored images --------------------------------

        def view_photos():
            """Show the face images currently stored for the selected person."""
            selection = tree.selection()
            if not selection:
                messagebox.showinfo(
                    "Nobody selected",
                    "Please select an employee first.", parent=window)
                return

            employee_id = selection[0]
            employee_name = tree.item(employee_id, "values")[1]
            folder = find_employee_folder(employee_id)
            if folder is None or not os.path.isdir(folder):
                messagebox.showinfo(
                    "No images",
                    f"There are no stored images for {employee_name}.",
                    parent=window)
                return

            image_names = sorted(f for f in os.listdir(folder)
                                 if f.lower().endswith((".jpg", ".jpeg", ".png")))
            if not image_names:
                messagebox.showinfo("No images",
                                    f"The folder for {employee_name} is empty.",
                                    parent=window)
                return

            preview_window = tk.Toplevel(window)
            preview_window.title(f"Stored Images - {employee_name}")
            preview_window.configure(bg=COLOR_BG)

            tk.Label(preview_window,
                     text=f"{employee_name} - {len(image_names)} stored image(s)",
                     bg=COLOR_BG, fg=COLOR_TEXT,
                     font=("Segoe UI", 13, "bold")).pack(pady=(14, 4))
            tk.Label(preview_window, text=folder, bg=COLOR_BG, fg=COLOR_MUTED,
                     font=("Segoe UI", 8)).pack(pady=(0, 10))

            grid_frame = tk.Frame(preview_window, bg=COLOR_BG)
            grid_frame.pack(padx=16, pady=(0, 12))

            # Show the first 24 as small thumbnails - enough to check the
            # quality of the dataset without loading hundreds of files.
            thumbnails = []
            for index, image_name in enumerate(image_names[:24]):
                try:
                    thumb = Image.open(os.path.join(folder, image_name))
                    thumb.thumbnail((90, 90))
                    photo = ImageTk.PhotoImage(thumb)
                except (OSError, ValueError):
                    continue
                thumbnails.append(photo)   # keep a reference or Tk discards it
                tk.Label(grid_frame, image=photo, bg=COLOR_BG,
                         borderwidth=2, relief="flat").grid(
                             row=index // 8, column=index % 8, padx=3, pady=3)
            preview_window.thumbnails = thumbnails

            if len(image_names) > 24:
                tk.Label(preview_window,
                         text=f"(showing the first 24 of {len(image_names)})",
                         bg=COLOR_BG, fg=COLOR_MUTED,
                         font=("Segoe UI", 8)).pack()

            self.make_button(preview_window, "Close",
                             preview_window.destroy, COLOR_MUTED).pack(pady=14)
            preview_window.transient(window)

        # ---- Buttons ---------------------------------------------------------

        button_row = tk.Frame(window, bg=COLOR_BG)
        button_row.pack(pady=14)
        self.make_button(button_row, "View Photos", view_photos,
                         COLOR_ACCENT).grid(row=0, column=0, padx=5)
        self.make_button(button_row, "Remove Employee", remove_selected,
                         COLOR_ERROR).grid(row=0, column=1, padx=5)
        self.make_button(button_row, "Refresh", load_employees,
                         COLOR_ACCENT).grid(row=0, column=2, padx=5)
        self.make_button(button_row, "Close", window.destroy,
                         COLOR_MUTED).grid(row=0, column=3, padx=5)

        window.transient(self.root)

    # ------------------------------------------------------------------
    # Retraining from inside the application
    # ------------------------------------------------------------------

    def retrain_model(self):
        """
        Rebuild trainer/trainer.yml from everything currently in dataset/.
        This is the same work that train_model.py does, run from the GUI so you
        do not have to go back to the terminal after adding someone.
        """
        if not hasattr(cv2, "face"):
            messagebox.showerror(
                "Wrong OpenCV package",
                "cv2.face is missing. Install the contrib build:\n\n"
                "  pip install \"opencv-contrib-python<5.0.0\"")
            return

        if self.is_running:
            # The model file is about to be replaced, so stop reading frames.
            self.stop_camera()

        if not os.path.isdir(DATASET_DIR) or not any(
            os.path.isdir(os.path.join(DATASET_DIR, entry))
            for entry in os.listdir(DATASET_DIR)
        ):
            messagebox.showerror(
                "No dataset",
                "There are no employee images to train on.\n\n"
                "Add an employee first, using the 'Add Employee' button or:\n\n"
                "    python capture_faces.py")
            return

        self.set_status("Training the model, please wait...", COLOR_WARN)
        self.log("Retraining started...")
        self.root.update_idletasks()

        # Re-use the logic in train_model.py instead of duplicating it.
        # Make sure the project folder is importable, otherwise the import
        # fails when the app is launched from a different working directory.
        if BASE_DIR not in sys.path:
            sys.path.insert(0, BASE_DIR)

        try:
            import train_model
        except ImportError:
            messagebox.showerror(
                "train_model.py not found",
                "train_model.py must be in the same folder as app.py.")
            self.set_status("Retraining failed", COLOR_ERROR)
            return

        try:
            faces, ids, per_employee, skipped = train_model.collect_training_data(
                self.face_cascade)
        except (cv2.error, OSError) as error:
            messagebox.showerror("Training failed", str(error))
            self.set_status("Retraining failed", COLOR_ERROR)
            return

        if len(faces) == 0:
            messagebox.showerror(
                "Empty dataset",
                "No usable face images were found in the dataset folder.")
            self.set_status("Retraining failed", COLOR_ERROR)
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8)
        recognizer.train(faces, np.array(ids))

        os.makedirs(TRAINER_DIR, exist_ok=True)
        recognizer.write(TRAINER_FILE)

        # Keep the label list next to the model in step with the dataset.
        # The dataset copy is the authoritative one here (see load_dataset_labels).
        self.labels = load_dataset_labels()
        with open(TRAINER_LABELS_FILE, "w", encoding="utf-8") as file_handle:
            json.dump(self.labels, file_handle, indent=4, ensure_ascii=False)

        self.recognizer = None   # forces a reload the next time the camera starts
        self.refresh_summary()

        lines = []
        for employee_id in sorted(per_employee):
            name = self.labels.get(str(employee_id), f"ID {employee_id}")
            lines.append(f"  {employee_id}  {name}  -  "
                         f"{per_employee[employee_id]} images")
        report_text = (f"Trained on {len(faces)} face image(s) from "
                       f"{len(per_employee)} employee(s):\n\n"
                       + "\n".join(lines))
        if len(per_employee) < 2:
            report_text += ("\n\nWarning: only one employee is registered. "
                            "LBPH will match almost any face to that person. "
                            "Register at least two or three people.")

        self.set_status("Model retrained successfully", COLOR_OK)
        self.log(f"Retrained: {len(faces)} images, "
                 f"{len(per_employee)} employee(s).")
        messagebox.showinfo("Training complete", report_text)

    # ------------------------------------------------------------------
    # Attendance viewer
    # ------------------------------------------------------------------

    def view_attendance(self):
        """Open a second window with the CSV contents in a table."""
        window = tk.Toplevel(self.root)
        window.title("Attendance Records")
        window.configure(bg=COLOR_BG)
        window.geometry("760x460")

        tk.Label(window, text="Attendance Records", bg=COLOR_BG, fg=COLOR_TEXT,
                 font=("Segoe UI", 15, "bold")).pack(pady=(14, 2))

        path_label = tk.Label(window, text=ATTENDANCE_FILE, bg=COLOR_BG,
                              fg=COLOR_MUTED, font=("Segoe UI", 8))
        path_label.pack()

        table_frame = tk.Frame(window, bg=COLOR_BG)
        table_frame.pack(fill="both", expand=True, padx=16, pady=12)

        style = ttk.Style(window)
        # 'clam' is the theme that actually honours custom colours on Windows.
        style.theme_use("clam")
        style.configure("Attendance.Treeview",
                        background="#11161f", fieldbackground="#11161f",
                        foreground=COLOR_TEXT, rowheight=26, borderwidth=0)
        style.configure("Attendance.Treeview.Heading",
                        background=COLOR_PANEL, foreground=COLOR_ACCENT,
                        font=("Segoe UI", 10, "bold"))

        tree = ttk.Treeview(table_frame, columns=CSV_HEADER, show="headings",
                            style="Attendance.Treeview")
        for column in CSV_HEADER:
            tree.heading(column, text=column)
            tree.column(column, anchor="center", width=140)

        scrollbar = ttk.Scrollbar(table_frame, orient="vertical",
                                  command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        count_label = tk.Label(window, text="", bg=COLOR_BG, fg=COLOR_MUTED,
                               font=("Segoe UI", 9))
        count_label.pack()

        def load_rows():
            """(Re)fill the table from the CSV file."""
            for item in tree.get_children():
                tree.delete(item)
            rows = read_attendance_rows()
            for row in rows:
                # Pad short rows so the table never breaks on damaged data.
                padded = (row + [""] * len(CSV_HEADER))[:len(CSV_HEADER)]
                tree.insert("", "end", values=padded)
            today = datetime.now().strftime("%Y-%m-%d")
            today_count = sum(1 for row in rows if len(row) >= 3 and row[2] == today)
            count_label.configure(
                text=f"{len(rows)} record(s) in total  |  {today_count} today"
            )

        load_rows()

        button_row = tk.Frame(window, bg=COLOR_BG)
        button_row.pack(pady=12)
        self.make_button(button_row, "Refresh", load_rows,
                         COLOR_ACCENT).grid(row=0, column=0, padx=6)
        self.make_button(button_row, "Close", window.destroy,
                         COLOR_MUTED).grid(row=0, column=1, padx=6)

        window.transient(self.root)

    # ------------------------------------------------------------------
    # Exit
    # ------------------------------------------------------------------

    def on_exit(self):
        """Release the camera before closing so it is not left locked."""
        if self.is_running:
            self.stop_camera()
        if self.camera is not None:
            self.camera.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            # Some OpenCV builds have no GUI backend; there is nothing to close.
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    AttendanceApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
