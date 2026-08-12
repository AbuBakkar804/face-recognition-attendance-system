"""
train_model.py
--------------
Step 2 of the AI Facial Recognition Employee Attendance System.

This script reads every image inside the dataset/ folder, learns the face
patterns of each employee with OpenCV's LBPH (Local Binary Patterns Histograms)
recognizer, and saves the trained model to trainer/trainer.yml.

Run with:
    python train_model.py
"""

import json
import os
import shutil

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
DATASET_LABELS_FILE = os.path.join(DATASET_DIR, "labels.json")

TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
TRAINER_FILE = os.path.join(TRAINER_DIR, "trainer.yml")
TRAINER_LABELS_FILE = os.path.join(TRAINER_DIR, "labels.json")

# Must match the size used in capture_faces.py.
FACE_IMAGE_SIZE = (200, 200)

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

def check_contrib_installed():
    """
    LBPHFaceRecognizer lives in the 'contrib' modules of OpenCV.
    If the user installed plain opencv-python it will be missing.
    """
    if not hasattr(cv2, "face"):
        print("ERROR: cv2.face is not available.")
        print("You installed 'opencv-python' instead of 'opencv-contrib-python'.")
        print("\nFix it with:")
        print("    pip uninstall -y opencv-python opencv-contrib-python")
        print("    pip install opencv-contrib-python")
        return False
    return True


def load_labels():
    """Load the employee ID -> name mapping created by capture_faces.py."""
    if not os.path.exists(DATASET_LABELS_FILE):
        return {}
    try:
        with open(DATASET_LABELS_FILE, "r", encoding="utf-8") as file_handle:
            data = json.load(file_handle)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def employee_id_from_folder(folder_name):
    """
    Dataset folders look like '1_Ali'. The part before the first underscore is
    the employee ID. Returns None if the folder does not follow the pattern.
    """
    if "_" not in folder_name:
        return None
    id_part = folder_name.split("_", 1)[0]
    if not id_part.isdigit():
        return None
    return int(id_part)


def collect_training_data(face_cascade):
    """
    Walk through the dataset folder and build two parallel lists:
      faces  -> grayscale numpy images of faces
      ids    -> the integer employee ID for each image

    Images saved by capture_faces.py are already cropped faces, so if the Haar
    Cascade cannot find a face inside them we simply use the whole image.
    """
    faces = []
    ids = []
    per_employee_count = {}
    skipped_files = 0

    folder_names = sorted(
        entry for entry in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, entry))
    )

    for folder_name in folder_names:
        employee_id = employee_id_from_folder(folder_name)
        if employee_id is None:
            print(f"  Skipping folder '{folder_name}' (name is not ID_Name).")
            continue

        folder_path = os.path.join(DATASET_DIR, folder_name)
        image_names = [f for f in os.listdir(folder_path)
                       if f.lower().endswith((".jpg", ".jpeg", ".png"))]

        for image_name in image_names:
            image_path = os.path.join(folder_path, image_name)

            # Read straight into grayscale: LBPH only works on grayscale.
            gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if gray_image is None:
                skipped_files += 1
                continue

            detected = face_cascade.detectMultiScale(
                gray_image, scaleFactor=1.2, minNeighbors=5, minSize=(50, 50)
            )

            if len(detected) > 0:
                # Use the biggest detected face in the image.
                x, y, width, height = max(detected, key=lambda box: box[2] * box[3])
                face_region = gray_image[y:y + height, x:x + width]
            else:
                # The file is already a tight face crop from capture_faces.py.
                face_region = gray_image

            face_region = cv2.resize(face_region, FACE_IMAGE_SIZE)

            faces.append(face_region)
            ids.append(employee_id)
            per_employee_count[employee_id] = per_employee_count.get(employee_id, 0) + 1

    return faces, ids, per_employee_count, skipped_files


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    print("=" * 62)
    print("  AI Facial Recognition Attendance System - Model Training")
    print("=" * 62)

    if not check_contrib_installed():
        return

    # --- Check that a dataset exists ----------------------------------------
    if not os.path.isdir(DATASET_DIR) or not os.listdir(DATASET_DIR):
        print("ERROR: No dataset found.")
        print(f"Expected employee images inside: {DATASET_DIR}")
        print("\nRegister at least two employees first:")
        print("    python capture_faces.py")
        return

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        print("ERROR: Could not load the Haar Cascade file.")
        print(f"Expected it at: {CASCADE_PATH}")
        return

    print(f"Reading images from: {DATASET_DIR}\n")
    faces, ids, per_employee_count, skipped_files = collect_training_data(face_cascade)

    if len(faces) == 0:
        print("ERROR: The dataset is empty - no usable face images were found.")
        print("\nRun this first and capture some images:")
        print("    python capture_faces.py")
        return

    labels = load_labels()

    print("Training images found:")
    for employee_id in sorted(per_employee_count):
        name = labels.get(str(employee_id), "Unknown name")
        print(f"  ID {employee_id:<3} {name:<20} {per_employee_count[employee_id]} images")
    if skipped_files:
        print(f"  ({skipped_files} unreadable file(s) were skipped)")

    if len(per_employee_count) < 2:
        print("\nWARNING: Only one employee is registered.")
        print("LBPH will then match almost any face to that single person.")
        print("Register at least 2-3 people for a meaningful demonstration.")

    # --- Train ---------------------------------------------------------------
    print("\nTraining the LBPH face recognizer...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,        # size of the local neighbourhood around each pixel
        neighbors=8,     # how many surrounding pixels are compared
        grid_x=8,        # the face is divided into 8 x 8 cells
        grid_y=8,        # a histogram is built for every cell
    )
    recognizer.train(faces, np.array(ids))

    # --- Save the model ------------------------------------------------------
    os.makedirs(TRAINER_DIR, exist_ok=True)
    recognizer.write(TRAINER_FILE)

    # Keep a copy of the ID -> name mapping next to the model so that app.py
    # only needs the trainer folder to run.
    if os.path.exists(DATASET_LABELS_FILE):
        shutil.copyfile(DATASET_LABELS_FILE, TRAINER_LABELS_FILE)
    else:
        with open(TRAINER_LABELS_FILE, "w", encoding="utf-8") as file_handle:
            json.dump(labels, file_handle, indent=4, ensure_ascii=False)

    print("\n" + "-" * 62)
    print("Training complete.")
    print(f"  Employees trained : {len(per_employee_count)}")
    print(f"  Total face images : {len(faces)}")
    print(f"  Model saved to    : {TRAINER_FILE}")
    print(f"  Labels saved to   : {TRAINER_LABELS_FILE}")
    print("-" * 62)
    print("\nNext step:  python app.py")


if __name__ == "__main__":
    main()
