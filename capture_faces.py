"""
capture_faces.py
----------------
Step 1 of the AI Facial Recognition Employee Attendance System.

This script builds the project's OWN local dataset. It asks for an Employee ID
and Employee Name, opens the webcam, detects the face in every frame using an
OpenCV Haar Cascade, crops the face region and saves it as a grayscale image.

No external dataset is downloaded. No internet connection is used.

Run with:
    python capture_faces.py
"""

import json
import os
import sys

import cv2

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

# Absolute path of the folder that contains this file. Using this instead of a
# relative path means the script works no matter which folder you run it from
# (VS Code sometimes runs scripts from the workspace root).
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LABELS_FILE = os.path.join(DATASET_DIR, "labels.json")

# How many face images to capture per employee. 20-30 is enough for LBPH.
SAMPLES_TO_CAPTURE = 30

# Every saved face is resized to this size so all training images are uniform.
FACE_IMAGE_SIZE = (200, 200)

# Camera index. 0 = default webcam. Change to 1 or 2 if you have several cameras.
CAMERA_INDEX = 0

# Pretrained Haar Cascade that ships with OpenCV. This is the "AI model" that
# answers the question: "where in this frame is a face?"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ----------------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------------

def ensure_directories():
    """Create the dataset folder if it does not exist yet."""
    os.makedirs(DATASET_DIR, exist_ok=True)


def load_labels():
    """
    Load the employee ID -> employee name mapping from dataset/labels.json.
    Returns an empty dictionary if the file does not exist or is damaged.
    """
    if not os.path.exists(LABELS_FILE):
        return {}
    try:
        with open(LABELS_FILE, "r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
        # Keys in JSON are always strings, which is exactly what we want.
        if isinstance(data, dict):
            return data
        print("Warning: labels.json is not a valid mapping. Starting a new one.")
        return {}
    except (json.JSONDecodeError, OSError):
        print("Warning: labels.json could not be read. Starting a new one.")
        return {}


def save_labels(labels):
    """Write the employee ID -> employee name mapping back to disk."""
    with open(LABELS_FILE, "w", encoding="utf-8") as file_handle:
        json.dump(labels, file_handle, indent=4, ensure_ascii=False)


def safe_folder_name(name):
    """
    Turn an employee name into something safe to use inside a folder name.
    'Ali Khan' -> 'Ali_Khan'
    """
    cleaned = "".join(ch for ch in name if ch.isalnum() or ch in (" ", "_", "-"))
    return cleaned.strip().replace(" ", "_")


def ask_employee_id(labels):
    """
    Ask the user for a numeric Employee ID and validate it.
    LBPH requires integer labels, so the ID must be a positive whole number.
    """
    while True:
        raw_value = input("Enter Employee ID: ").strip()

        if raw_value == "":
            print("  Employee ID cannot be empty. Please try again.")
            continue

        if not raw_value.isdigit():
            print("  Employee ID must be a positive whole number (1, 2, 3 ...).")
            continue

        employee_id = int(raw_value)
        if employee_id <= 0:
            print("  Employee ID must be greater than 0.")
            continue

        # Warn the user if this ID already belongs to somebody else.
        existing_name = labels.get(str(employee_id))
        if existing_name is not None:
            print(f"  Employee ID {employee_id} is already registered as "
                  f"'{existing_name}'.")
            answer = input("  Add more images to this employee? (y/n): ").strip().lower()
            if answer != "y":
                continue

        return employee_id


def ask_employee_name(labels, employee_id):
    """Ask for the employee name and validate that it is not empty."""
    existing_name = labels.get(str(employee_id))

    while True:
        raw_value = input("Enter Employee Name: ").strip()

        if raw_value == "":
            print("  Employee name cannot be empty. Please try again.")
            continue

        if safe_folder_name(raw_value) == "":
            print("  Please use letters or numbers in the name.")
            continue

        if existing_name is not None and raw_value != existing_name:
            print(f"  Note: ID {employee_id} was previously named "
                  f"'{existing_name}'. It will be renamed to '{raw_value}'.")

        return raw_value


def find_existing_folder(employee_id):
    """
    Look for a dataset folder that already belongs to this employee ID.
    Folders are named like '1_Ali', so we match on the '1_' prefix.
    """
    prefix = f"{employee_id}_"
    if not os.path.isdir(DATASET_DIR):
        return None
    for entry in os.listdir(DATASET_DIR):
        full_path = os.path.join(DATASET_DIR, entry)
        if os.path.isdir(full_path) and entry.startswith(prefix):
            return full_path
    return None


def open_camera():
    """
    Open the webcam and return the VideoCapture object, or None on failure.
    On Windows we use the DirectShow backend because it opens much faster.
    """
    if sys.platform.startswith("win"):
        capture = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(CAMERA_INDEX)

    if not capture.isOpened():
        capture.release()
        return None
    return capture


# ----------------------------------------------------------------------------
# Main capture routine
# ----------------------------------------------------------------------------

def capture_faces_for_employee(employee_id, employee_name, save_folder):
    """
    Open the webcam and save SAMPLES_TO_CAPTURE cropped face images.
    Returns the number of images that were actually saved.
    """
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print("ERROR: Could not load the Haar Cascade file.")
        print(f"Expected it at: {CASCADE_PATH}")
        return 0

    camera = open_camera()
    if camera is None:
        print("\nCould not open webcam.")
        print("Please check that your camera is connected and not being used "
              "by another application.")
        return 0

    # Continue numbering from whatever is already inside the folder so that a
    # second capture session adds to the dataset instead of overwriting it.
    already_saved = len([f for f in os.listdir(save_folder)
                         if f.lower().endswith(".jpg")])
    saved_count = 0

    print("\nCamera starting...")
    print("Look at the camera and move your head slightly: left, right, up, "
          "down. Change your expression a little.")
    print("Press 'q' at any time to stop early.\n")

    while saved_count < SAMPLES_TO_CAPTURE:
        success, frame = camera.read()
        if not success:
            print("Warning: could not read a frame from the camera.")
            break

        # Face detection works on grayscale images: it is faster and lighting
        # affects it less than colour.
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # detectMultiScale returns a list of (x, y, width, height) rectangles.
        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.2,     # how much the image is shrunk at each scale
            minNeighbors=5,      # higher = fewer false positives
            minSize=(80, 80),    # ignore very small faces (background noise)
        )

        for (x, y, width, height) in faces:
            # Crop the face region out of the grayscale frame and make every
            # sample the same size so training is consistent.
            face_region = gray_frame[y:y + height, x:x + width]
            face_region = cv2.resize(face_region, FACE_IMAGE_SIZE)

            saved_count += 1
            file_name = f"User.{employee_id}.{already_saved + saved_count}.jpg"
            cv2.imwrite(os.path.join(save_folder, file_name), face_region)

            # Draw feedback on the colour frame that is shown to the user.
            cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
            cv2.putText(frame, f"Saved {saved_count}/{SAMPLES_TO_CAPTURE}",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)

            # Only one face per frame is stored, otherwise a person walking
            # past in the background would pollute the dataset.
            break

        cv2.putText(frame, f"{employee_id} - {employee_name}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("Capturing Faces - press 'q' to quit", frame)

        # waitKey is also what makes the OpenCV window actually refresh.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Capture stopped by the user.")
            break

    camera.release()
    cv2.destroyAllWindows()
    return saved_count


def main():
    print("=" * 62)
    print("  AI Facial Recognition Attendance System - Face Capture")
    print("=" * 62)
    print("This will record face images of ONE employee.")
    print("Only capture images of people who have given their permission.\n")

    ensure_directories()
    labels = load_labels()

    employee_id = ask_employee_id(labels)
    employee_name = ask_employee_name(labels, employee_id)

    # Re-use the existing folder for this ID if there is one, otherwise create
    # a new folder named like '1_Ali'.
    save_folder = find_existing_folder(employee_id)
    if save_folder is None:
        folder_name = f"{employee_id}_{safe_folder_name(employee_name)}"
        save_folder = os.path.join(DATASET_DIR, folder_name)
    os.makedirs(save_folder, exist_ok=True)

    saved_count = capture_faces_for_employee(employee_id, employee_name,
                                             save_folder)

    if saved_count == 0:
        # Do not leave an empty folder behind - it would confuse train_model.py.
        if os.path.isdir(save_folder) and not os.listdir(save_folder):
            os.rmdir(save_folder)
        print("\nNo images were saved. Nothing has been registered.")
        print("Fix the problem above and run this script again.")
        return

    # Only record the employee in labels.json once we know images exist.
    labels[str(employee_id)] = employee_name
    save_labels(labels)

    print("\n" + "-" * 62)
    print(f"Saved {saved_count} face images for {employee_name} (ID {employee_id}).")
    print(f"Location: {save_folder}")
    print(f"Employee list updated: {LABELS_FILE}")
    print("-" * 62)
    print("\nRegistered employees so far:")
    for key in sorted(labels, key=lambda item: int(item)):
        print(f"  {key} -> {labels[key]}")
    print("\nNext step: register more people, then run:  python train_model.py")


if __name__ == "__main__":
    main()
