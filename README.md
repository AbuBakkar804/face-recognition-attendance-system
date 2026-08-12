# AI Facial Recognition Employee Attendance System

A desktop application that uses a webcam to **detect** a face, **recognize** which
registered employee it belongs to, and **automatically mark their attendance** in
a CSV file.

Built with Python, OpenCV (Haar Cascade + LBPH), Tkinter and Pillow.
Runs completely offline. No cloud API. No large downloaded dataset.

---

## Table of contents

1. [What this project does](#1-what-this-project-does)
2. [Detection vs recognition](#2-detection-vs-recognition)
3. [Folder structure](#3-folder-structure)
4. [Installation](#4-installation)
5. [How to run](#5-how-to-run)
6. [How the AI works](#6-how-the-ai-works)
7. [Confidence threshold](#7-confidence-threshold-important)
8. [Attendance file](#8-attendance-file)
9. [Testing procedure](#9-testing-procedure)
10. [Demonstration scenario](#10-demonstration-scenario)
11. [Troubleshooting](#11-troubleshooting)
12. [Privacy and security note](#12-privacy-and-security-note)
13. [Limitations](#13-limitations)

---

## 1. What this project does

| Step | What happens |
|------|--------------|
| 1 | The webcam captures a live video frame |
| 2 | A Haar Cascade finds **where** faces are in the frame |
| 3 | The face is cropped, converted to grayscale and resized |
| 4 | The LBPH recognizer decides **who** the face belongs to |
| 5 | If the match is confident, the employee's name is shown |
| 6 | Attendance is written to `attendance/attendance.csv` |
| 7 | The same person is never recorded twice on the same day |
| 8 | Unrecognized people are labelled `Unknown` and are never marked |

---

## 2. Detection vs recognition

This is the most important distinction in the project.

**Face detection** answers: *"Is there a face here, and where is it?"*
It does not know who the person is. Handled by the Haar Cascade.

**Face recognition** answers: *"This face belongs to Ahmed."*
It compares the face against the registered employees. Handled by LBPH.

This project does **both**. Detection alone could not mark attendance, because
it cannot tell one person from another.

---

## 3. Folder structure

```
Face_Recognition_Attendance_System/
│
├── app.py                  # Main Tkinter application (run this)
├── capture_faces.py        # Step 1: build the employee dataset
├── train_model.py          # Step 2: train the LBPH model
├── requirements.txt        # Python packages
├── README.md               # This file
├── PROJECT_REPORT.md       # Academic report
│
├── dataset/                # Created automatically
│   ├── labels.json         # {"1": "Ali", "2": "Ahmed"}
│   ├── 1_Ali/              # User.1.1.jpg, User.1.2.jpg, ...
│   ├── 2_Ahmed/
│   └── 3_Hammad/
│
├── trainer/                # Created automatically
│   ├── trainer.yml         # The trained LBPH model
│   └── labels.json         # Copy of the employee list
│
└── attendance/             # Created automatically
    └── attendance.csv      # The attendance records
```

`dataset/`, `trainer/` and `attendance/` and all files inside them are created
by the scripts. You do not need to create anything by hand.

---

## 4. Installation

### 4.1 Check that Python is installed

Open a terminal (in VS Code: **Terminal → New Terminal**) and run:

```bash
python --version
```

You should see Python 3.8 or newer. If the command is not found, install Python
from python.org and tick **"Add Python to PATH"** during installation.

### 4.2 Go into the project folder

```bash
cd Face_Recognition_Attendance_System
```

### 4.3 Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of
your computer.

```bash
python -m venv .venv
```

### 4.4 Activate it

**Windows (Command Prompt):**

```bash
.venv\Scripts\activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

You will see `(.venv)` at the start of the prompt when it is active.

### 4.5 Install the requirements

```bash
pip install -r requirements.txt
```

This installs:

| Package | Why it is needed |
|---------|------------------|
| `opencv-contrib-python` | Camera access, Haar Cascade, **and LBPH** |
| `numpy` | Numeric arrays used for image data and labels |
| `Pillow` | Converts OpenCV frames into images Tkinter can display |

**Tkinter is not in requirements.txt on purpose.** It is part of the Python
standard library and is already installed on Windows and macOS. Only on
Debian/Ubuntu Linux does it need to be installed separately:

```bash
sudo apt install python3-tk
```

### 4.6 Why `opencv-contrib-python` and not `opencv-python`

The LBPH recognizer lives in `cv2.face`, which only ships in the **contrib**
build. If you install plain `opencv-python`, you will get:

```
AttributeError: module 'cv2' has no attribute 'face'
```

If that happens:

```bash
pip uninstall -y opencv-python opencv-contrib-python
pip install opencv-contrib-python
```

Never keep both packages installed at the same time.

---

## 5. How to run

There are three steps, in this order. Steps 1 and 2 are only repeated when you
add a new employee.

### Step 1 — Capture employee faces

```bash
python capture_faces.py
```

The script asks:

```
Enter Employee ID: 1
Enter Employee Name: Ali
```

The webcam window opens and saves 30 cropped face images into
`dataset/1_Ali/`. Move your head slowly left, right, up and down and change your
expression a little so the dataset contains some variety. Press `q` to stop
early.

**Run this once for each person.** Register at least 2–3 people, otherwise the
recognizer has nothing to compare against and will match almost anyone to the
single registered person.

### Step 2 — Train the model

```bash
python train_model.py
```

This reads every image in `dataset/`, trains the LBPH recognizer and saves:

- `trainer/trainer.yml` — the learned face patterns
- `trainer/labels.json` — the ID → name list

You must re-run this every time you add or remove an employee.

### Step 3 — Run the application

```bash
python app.py
```

The Tkinter window opens. Click **Start Camera**, stand in front of the webcam,
and your name plus a green box should appear. Attendance is written after the
system has seen you consistently for a few frames.

---

## 6. How the AI works

### 6.1 The pipeline

```
Webcam
   ↓
Capture Frame
   ↓
Convert to Grayscale
   ↓
Haar Cascade Face Detection
   ↓
Extract Face  (crop + resize to 200x200)
   ↓
LBPH Face Recognition
   ↓
Identify Employee
   ↓
Check Today's Attendance
   ↓
Mark Attendance
   ↓
Save to CSV
```

### 6.2 Face detection — Haar Cascade

A Haar Cascade is a classic computer-vision model that was trained on thousands
of face and non-face images. It slides a window across the picture and checks
simple light/dark patterns — for example, the eye region is usually darker than
the cheeks below it, and the bridge of the nose is usually brighter than the
eyes on either side.

It is called a *cascade* because the checks run in stages. A region that fails
an early, cheap stage is rejected immediately, so most of the background is
thrown away very fast. Only regions that pass every stage are reported as faces.

The model file ships with OpenCV, so nothing has to be downloaded:

```python
cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
```

The output is a list of rectangles `(x, y, width, height)`. That is all
detection gives us — positions, not identities.

### 6.3 Face recognition — LBPH

LBPH stands for **Local Binary Patterns Histograms**.

For every pixel in the grayscale face image, LBPH looks at the 8 pixels
surrounding it and writes down a `1` if a neighbour is brighter than the centre
and a `0` if it is darker. Reading those eight bits in order gives a number
between 0 and 255 that describes the local texture at that point.

The face is then split into an 8×8 grid of cells. For each cell, LBPH counts how
often each pattern number appears — that count is a histogram. Joining all 64
histograms together produces one long list of numbers: the **face signature**.

Recognition is then a comparison. The signature of the live face is compared
against the stored signatures from training, and the closest one wins.

Because the pattern only depends on whether a neighbour is *brighter or darker*
(not by how much), LBPH copes reasonably well with brightness changes.

### 6.4 What "training" means here

There is no neural network and no GPU. Training simply means: read every image,
compute its LBPH signature, and store all of those signatures together with the
employee ID they belong to. That is why it finishes in a couple of seconds.

### 6.5 What `trainer.yml` contains

A YAML file holding the histogram data for every training image, the label
(employee ID) of each one, and the LBPH settings (radius, neighbors, grid size).
It contains numbers, not pictures — you cannot look inside it and see faces.

### 6.6 How attendance is stored and duplicates prevented

When the app starts the camera, it reads `attendance.csv` and builds a set of
employee IDs that already have a record with **today's date**. Before writing a
new record, it checks that set. If the ID is already in it, the app shows
*"… is already marked present today"* and writes nothing. After a successful
write, the ID is added to the set, so recognizing the same person in the next
1,000 frames still produces exactly one row.

---

## 7. Confidence threshold (important)

```python
CONFIDENCE_THRESHOLD = 70   # near the top of app.py
```

**LBPH confidence is not a percentage.** It is a *distance*: how different the
live face is from the closest training face.

- **Lower = better match.** 0 would be a perfect match.
- **Higher = worse match.**

A face is accepted only when `confidence < CONFIDENCE_THRESHOLD`.

This is the opposite of neural-network confidence scores, where higher means
more certain. Do not confuse the two.

The right value depends on your camera, your lighting and how varied your
training images are, so it usually needs tuning:

| Problem you see | What to do |
|-----------------|------------|
| Strangers are recognized as employees | **Lower** it (try 60, then 50) |
| Real employees keep showing as `Unknown` | **Raise** it (try 80, then 85) |

The number displayed next to each name in the video is the live confidence
value — watch it for a few seconds and pick a threshold that sits comfortably
between your own scores and a stranger's scores.

Anything above about 90 is usually meaningless and should be treated as unknown.

---

## 8. Attendance file

`attendance/attendance.csv`:

```csv
Employee ID,Name,Date,Time,Status
1,Ali,2026-08-12,09:03:21,Present
2,Ahmed,2026-08-12,09:10:14,Present
```

It opens directly in Excel, Google Sheets or any text editor. The file and its
folder are created automatically the first time the app runs.

Click **View Attendance** in the app to see the same data in a table, with a
**Refresh** button.

---

## 9. Testing procedure

### Test 1 — Register the first employee

```bash
python capture_faces.py
```

Enter `ID: 1`, `Name: Ali`. Expected: a webcam window with a green box around
your face and a counter going up to `Saved 30/30`, then a summary in the
terminal and a new folder `dataset/1_Ali/` containing 30 `.jpg` files.

### Test 2 — Register 2 more people

Repeat with `ID: 2, Name: Ahmed` and `ID: 3, Name: Hammad`.
Expected: `dataset/labels.json` now contains all three names.

### Test 3 — Train

```bash
python train_model.py
```

Expected output:

```
Training images found:
  ID 1   Ali                  30 images
  ID 2   Ahmed                30 images
  ID 3   Hammad               30 images

Training the LBPH face recognizer...
Training complete.
```

and a new file `trainer/trainer.yml`.

### Test 4 — Recognition

```bash
python app.py
```

Click **Start Camera**. Expected: a green box with your name and a confidence
number, status `Attendance marked successfully`, and a new line in the activity
log.

### Test 5 — Duplicate prevention

Stay in front of the camera for 30 more seconds. Expected: the status changes to
`… is already marked present today` and `attendance.csv` still has only one row
for you.

### Test 6 — Unknown person

Ask someone who was never registered to stand in front of the camera. Expected:
a red box labelled `Unknown` and **no** new row in the CSV.

### Test 7 — Missing model

Rename the `trainer` folder and click **Start Camera**. Expected: a dialog
telling you to run `python train_model.py`. The app does not crash.

### Test 8 — Webcam unavailable

Open the camera in another app (for example the Windows Camera app), then click
**Start Camera**. Expected: the message *"Could not open webcam…"*. The app does
not crash.

### Test 9 — Empty dataset

Delete everything inside `dataset/` and run `python train_model.py`. Expected: a
clear error telling you to run `capture_faces.py` first.

### Test 10 — Invalid input

Run `python capture_faces.py` and type `abc` as the ID, then an empty name.
Expected: both are rejected with a message and the question is asked again.

---

## 10. Demonstration scenario

A three-minute demo for your instructor.

**Setup (before the demo):** register three people and train the model.

```
1 - Ali
2 - Ahmed
3 - Hammad
```

**Scene 1 — Recognition and marking**
Open `app.py`, click **Start Camera**, and stand in front of the camera.

```
Hammad
Attendance marked successfully
```

**Scene 2 — Duplicate prevention**
Stay where you are. Point out that the CSV is not growing.

```
Hammad is already marked present today
```

**Scene 3 — A second employee**
Ali steps in front of the camera and gets his own separate record.

```
Ali
Attendance marked successfully
```

**Scene 4 — Unknown person**
Someone unregistered steps in.

```
Unknown
```

No attendance is recorded.

**Scene 5 — The result**
Click **View Attendance** and show the table: one row per employee, with the
correct date and time, and nothing for the unknown person.

---

## 11. Troubleshooting

| Problem | Cause and fix |
|---------|---------------|
| `AttributeError: module 'cv2' has no attribute 'face'` | Wrong OpenCV package. `pip uninstall -y opencv-python opencv-contrib-python` then `pip install opencv-contrib-python` |
| `ModuleNotFoundError: No module named 'cv2'` | The virtual environment is not active, or requirements were installed elsewhere. Activate `.venv` and reinstall |
| `ModuleNotFoundError: No module named 'tkinter'` | Linux only: `sudo apt install python3-tk` |
| "Could not open webcam" | Another app is using the camera, or camera permission is off. Close Zoom/Teams/Camera. Windows: Settings → Privacy → Camera |
| Camera opens but the picture is black | Try `CAMERA_INDEX = 1` (or 2) near the top of `app.py` and `capture_faces.py` |
| No face is detected at all | Poor lighting, or you are too far away. Face the light source, sit 50–80 cm from the camera, remove hats/sunglasses |
| Everyone is recognized as the same person | Only one employee is registered, or the threshold is too high. Register more people, retrain, and lower `CONFIDENCE_THRESHOLD` |
| Your own face shows as `Unknown` | Raise `CONFIDENCE_THRESHOLD`, or recapture your images in the lighting you actually use |
| Attendance is not written | You must stay in frame for a few consecutive frames (`REQUIRED_CONSECUTIVE_HITS`), and you may already be marked for today |
| The window feels slow | Increase `FRAME_DELAY_MS` from 30 to 50, or close other camera-heavy apps |
| Changes to the dataset have no effect | You forgot to re-run `python train_model.py` |

---

## 12. Privacy and security note

This project processes **biometric data**. Face images are personal information
and must be handled responsibly.

- **Consent first.** Only capture images of people who have clearly agreed.
  Explain what the images are for before you record them.
- **Legitimate use only.** Use this system for attendance, not for surveillance,
  tracking or profiling.
- **Keep the data local.** Nothing is uploaded anywhere — there is no cloud
  service, no external sharing and no internet connection required after
  installation. Keep it that way.
- **Store it securely.** The `dataset/` folder contains real faces. Do not commit
  it to a public GitHub repository, and do not copy it onto shared drives.
  Restrict access to the machine that runs the system.
- **Delete when finished.** Remove an employee's folder from `dataset/` and
  retrain when they leave or withdraw consent. Delete the whole dataset when the
  project is over.
- **Attendance records are personal too.** `attendance.csv` shows people's
  movements. Treat it as confidential.

If you publish this project, add `dataset/` and `attendance/` to a `.gitignore`
file first.

---

## 13. Limitations

LBPH is an educational, local-only recognizer. It is genuinely doing face
recognition, but it is far weaker than modern deep-learning embeddings, and
accuracy is never 100%. It is affected by:

- **Lighting** — the biggest factor. Recognition drops sharply if the lighting is
  very different from the lighting used during capture.
- **Face angle** — the Haar Cascade is a *frontal* face detector. Strong side
  profiles are often not detected at all.
- **Appearance changes** — glasses, beards, heavy makeup, masks.
- **Camera quality** — low resolution and motion blur reduce accuracy.
- **Similar-looking people** — siblings and relatives can be confused.
- **No anti-spoofing** — a printed photo or a phone screen can fool the system.
  Do not use this for real security.
- **CSV storage** — fine for a demo, not for concurrent multi-user use.

See `PROJECT_REPORT.md` for suggested future improvements.
