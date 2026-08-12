# Project Report
## AI Facial Recognition Employee Attendance System

**Domain:** Artificial Intelligence / Computer Vision
**Language:** Python 3
**Type:** Desktop application (offline)

---

## 1. Introduction

This project is a desktop attendance system that identifies employees from their
faces using a standard webcam and records their attendance automatically.

When an employee stands in front of the camera, the system locates the face in
the video frame, compares it against a set of registered employee faces, and — if
it finds a confident match — writes the employee's ID, name, date and time into a
CSV file. If the person is not registered, the system labels them as `Unknown`
and records nothing.

The whole system runs locally. There is no cloud service, no external API and no
internet connection required once the Python packages are installed. The employee
face dataset is created by the project itself using the webcam, rather than
downloaded from an external source.

The application is built around three scripts that are run in order:

| Script | Purpose |
|--------|---------|
| `capture_faces.py` | Registers an employee and builds their face dataset |
| `train_model.py` | Trains the LBPH recognizer on the dataset |
| `app.py` | The Tkinter application that recognizes and marks attendance |

---

## 2. Problem Statement

Attendance in most small organisations, workshops and classrooms is still taken
manually — a register, a signature sheet or a spreadsheet filled in by hand. This
approach has several well-known weaknesses:

- **It consumes time.** Taking attendance for a group of thirty people at the
  start of every day adds up to hours of lost work over a month.
- **It is easy to falsify.** A colleague can sign the register on behalf of
  somebody who is absent — commonly called "buddy punching". ID cards, PIN codes
  and RFID tags share this weakness, because the token can be handed over.
- **It is error-prone.** Names get skipped, times are estimated, handwriting is
  misread, and pages get lost.
- **The data is hard to use.** Paper records must be typed into a computer again
  before any report can be produced.
- **It requires physical contact** in the case of shared registers, pens or
  fingerprint scanners — a real concern in a health-conscious workplace.

A face is a biometric identifier: it cannot be handed to a colleague the way a
card or a password can. An automated facial recognition system therefore removes
the main causes of manual attendance fraud, produces digital records that are
immediately usable, and requires no contact and no hardware beyond a webcam that
most computers already have.

---

## 3. Objectives

1. Detect human faces in a live webcam stream in real time.
2. Recognize registered employees by their face — not merely detect that a face
   is present.
3. Display the recognized employee's name on screen with a bounding box.
4. Mark attendance automatically without any manual input.
5. Record Employee ID, Name, Date, Time and Status.
6. Store the records in a CSV file that opens in any spreadsheet program.
7. Prevent duplicate attendance for the same employee on the same day.
8. Reject unregistered people safely, without marking them present.
9. Provide a simple, self-explanatory graphical user interface.
10. Build the employee dataset locally from the webcam, with no external dataset.
11. Handle common failure conditions (no camera, no dataset, no trained model)
    with clear messages instead of crashes.
12. Keep the code beginner-friendly, modular and well commented.

---

## 4. Technologies Used

### Python 3
The implementation language. Chosen for its readable syntax and its mature
ecosystem of computer-vision and scientific libraries, which lets the project
concentrate on the AI logic instead of low-level image handling.

### OpenCV (`opencv-contrib-python`)
The Open Source Computer Vision Library. It provides webcam access, colour
conversion, image resizing, drawing functions, the Haar Cascade detector and the
LBPH recognizer. The **contrib** build is required specifically because the
`cv2.face` module — which contains `LBPHFaceRecognizer_create()` — is not part of
the standard `opencv-python` package.

### Haar Cascade Classifier
A pretrained object-detection model that ships with OpenCV, used here for face
detection. It is a classical machine-learning model (not a neural network), which
makes it fast enough to run on every frame on an ordinary CPU.

### LBPH Face Recognizer
Local Binary Patterns Histograms — the face recognition algorithm. It converts a
face into a texture-based numerical signature and identifies people by comparing
signatures. It is lightweight, trains in seconds, works with very small datasets
and needs no GPU, which makes it well suited to a student project.

### NumPy
Provides the array type that OpenCV uses to represent images. In this project it
is used directly to pass the array of employee labels into the training function.

### Tkinter
Python's built-in GUI toolkit, used for the main window, buttons, status panel,
activity log, dialogs and the attendance table. Being part of the standard
library, it requires no extra installation on Windows or macOS.

### Pillow (PIL)
Bridges OpenCV and Tkinter. OpenCV frames are NumPy arrays in BGR order, which
Tkinter cannot display; Pillow's `Image` and `ImageTk` convert them into a format
the `Label` widget can show, which is what makes the live video feed possible.

### CSV
Python's standard `csv` module writes and reads the attendance records. CSV was
chosen over a database because it is human-readable, opens directly in Excel and
needs no server — appropriate for a demonstration system.

### JSON
The `labels.json` file stores the mapping from numeric employee ID to employee
name. LBPH can only work with integer labels, so this mapping is what turns a
prediction of `2` into the name "Ahmed".

---

## 5. System Architecture

The system has three phases: **registration**, **training** and **recognition**.

### Phase 1 — Registration (`capture_faces.py`)

```
User enters ID and Name
        ↓
   Validate input
        ↓
   Open webcam
        ↓
Grayscale conversion → Haar Cascade detection
        ↓
Crop face → resize to 200x200
        ↓
Save as dataset/<ID>_<Name>/User.<ID>.<n>.jpg   (×30)
        ↓
Update dataset/labels.json
```

### Phase 2 — Training (`train_model.py`)

```
Read every image in dataset/
        ↓
Grayscale → detect/crop → resize to 200x200
        ↓
faces[]  +  ids[]
        ↓
LBPHFaceRecognizer.train(faces, ids)
        ↓
Save trainer/trainer.yml + trainer/labels.json
```

### Phase 3 — Recognition (`app.py`)

```
Webcam
   ↓
Capture Frame
   ↓
Convert to Grayscale
   ↓
Haar Cascade Face Detection
   ↓
Extract Face  (crop + resize)
   ↓
LBPH Face Recognition  → (predicted_id, confidence)
   ↓
confidence < THRESHOLD ?
   ├── No  → display "Unknown", do nothing
   └── Yes → look up name in labels.json
              ↓
        Stable for N consecutive frames?
              ↓
        Already marked today?
              ├── Yes → "already marked present today"
              └── No  → write row to attendance.csv
```

### Design notes

**Non-blocking video loop.** The GUI never uses a `while True` loop to read
frames, because that would block Tkinter's event loop and freeze the window.
Instead, `update_frame()` processes one frame and then schedules itself again
with `root.after(FRAME_DELAY_MS, ...)`. Tkinter stays responsive throughout.

**Consecutive-hit confirmation.** Attendance is only written after the same
employee has been recognized in several consecutive frames. A single frame can be
wrong because of motion blur or an unlucky angle; requiring stability removes
almost all such false positives.

**Separation of concerns.** File handling, label loading, recognition and the
interface are separate functions, so any one of them can be understood or
replaced independently.

---

## 6. Dataset

The project does **not** use a downloaded public face dataset. Instead it builds
its own small dataset from the webcam, for three reasons: the system must
recognize *these specific employees*, images captured on the same camera and in
the same lighting produce far better accuracy than generic internet photos, and
it avoids the licensing and privacy problems that come with third-party face
datasets.

### Structure

```
dataset/
├── labels.json
├── 1_Ali/
│   ├── User.1.1.jpg
│   ├── User.1.2.jpg
│   └── ... (30 images)
├── 2_Ahmed/
│   └── ... (30 images)
└── 3_Hammad/
    └── ... (30 images)
```

Each folder is named `<EmployeeID>_<EmployeeName>`, so the label can be recovered
from the folder name during training. Every file is a **grayscale, cropped,
200×200 face** — not a full camera frame. Cropping at capture time means the
background never becomes part of what the model learns.

### `labels.json`

```json
{
    "1": "Ali",
    "2": "Ahmed",
    "3": "Hammad"
}
```

LBPH predicts integers. This file translates the integer back into a human name.

### Dataset quality

Around 20–30 images per person is sufficient. What matters more than quantity is
**variation**: slightly different head angles, expressions and distances. A set of
30 nearly identical frames teaches the recognizer far less than 20 varied ones.

---

## 7. Face Detection

Face detection is handled by the Haar Cascade classifier
`haarcascade_frontalface_default.xml`, which is bundled with OpenCV.

### How it works

The method, published by Viola and Jones in 2001, is built on three ideas:

1. **Haar-like features.** Simple rectangular light/dark templates are slid over
   the image. Each measures the difference in total brightness between adjacent
   rectangles. Faces produce consistent responses: the eye region is darker than
   the cheeks below it; the bridge of the nose is brighter than the eye sockets
   either side of it.

2. **A trained classifier.** During training (already done — the file ships with
   OpenCV) the algorithm selected the few thousand features, out of many
   thousands of candidates, that best separate faces from non-faces.

3. **A cascade of stages.** Features are grouped into stages. A candidate region
   must pass every stage to be called a face, and is rejected the moment it fails
   one. Because the great majority of regions fail in the first cheap stage, the
   detector is fast enough for real-time video.

### In this project

```python
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
faces = face_cascade.detectMultiScale(
    gray_frame, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
)
```

| Parameter | Meaning |
|-----------|---------|
| `scaleFactor=1.2` | The image is shrunk by 20% at each pass, so faces of different sizes are found |
| `minNeighbors=5` | A region must be detected at least 5 times to count — this suppresses false positives |
| `minSize=(80, 80)` | Regions smaller than 80×80 pixels are ignored as background noise |

Detection runs on a grayscale copy of the frame: colour adds no useful
information for this method and would triple the work.

The output is a list of `(x, y, width, height)` rectangles. This tells us *where*
a face is, but nothing about *who* it is.

---

## 8. Face Recognition

Recognition is handled by `cv2.face.LBPHFaceRecognizer_create()`.

### The LBP operator

For each pixel in the grayscale face image, LBPH examines its 8 neighbours. Each
neighbour becomes a bit: `1` if it is brighter than or equal to the centre pixel,
`0` if it is darker. Read in a fixed order, those 8 bits form a byte between 0 and
255 that describes the local texture — an edge, a corner, a flat patch.

Because the comparison is purely relative ("brighter or darker?"), a uniform
change in illumination affects every pixel equally and the pattern stays the same.
This is why LBPH is comparatively robust to brightness changes.

### From patterns to histograms

The 200×200 face is divided into an 8×8 grid of cells. For each cell, LBPH counts
how many times each pattern value occurs, producing a histogram per cell. The 64
histograms are concatenated into one long feature vector: the **face signature**.

The grid matters. It keeps spatial information — the texture around the eyes stays
distinct from the texture around the mouth — which a single global histogram would
lose.

### Training and prediction

Training computes and stores a signature for every image in the dataset, tagged
with its employee ID. Prediction computes the signature of the live face and finds
the nearest stored signature by histogram distance:

```python
predicted_id, confidence = recognizer.predict(face_region)
```

### Interpreting confidence

**LBPH confidence is a distance, not a percentage.**

- **Lower means a better match** (0 is a perfect match).
- **Higher means a worse match.**

This is the opposite of the confidence value produced by a neural network
classifier, where a higher number means more certainty. Confusing the two is one
of the most common mistakes made with this API.

The project therefore accepts a match only when the distance is small:

```python
CONFIDENCE_THRESHOLD = 70
if confidence < CONFIDENCE_THRESHOLD:
    # recognized
else:
    # Unknown
```

The threshold is exposed as a single named constant at the top of `app.py`
because the correct value is not universal — it depends on camera quality,
lighting and how varied the training images are. Lowering it makes the system
stricter (fewer false accepts, more `Unknown`); raising it makes it more
permissive (fewer `Unknown`, more risk of misidentifying a stranger). Tuning it
against real data is a normal part of deploying the system.

---

## 9. Attendance System

### Record format

```csv
Employee ID,Name,Date,Time,Status
1,Ali,2026-08-12,09:03:21,Present
2,Ahmed,2026-08-12,09:10:14,Present
```

The date uses `YYYY-MM-DD` and the time `HH:MM:SS`, both taken from the system
clock at the moment of recognition. `YYYY-MM-DD` sorts correctly as text, which
makes filtering by day straightforward.

### Marking logic

1. A face is recognized with `confidence < CONFIDENCE_THRESHOLD`.
2. A per-employee counter of consecutive recognitions is incremented. Nothing is
   written until the counter reaches `REQUIRED_CONSECUTIVE_HITS`. Any frame in
   which the employee is not seen resets their counter to zero.
3. The employee ID is checked against the set of IDs already marked today.
4. If it is not there, a row is appended and the ID is added to the set.
5. If it is there, the interface reports *"… is already marked present today"* and
   nothing is written.

### Duplicate prevention

This is the requirement that most naive implementations get wrong: at 30 frames
per second, a person standing in front of the camera for ten seconds would
generate 300 rows.

When the camera starts, the app reads `attendance.csv` and builds a set of the
employee IDs whose records carry today's date. That set is checked before every
write and updated after every write, so the CSV contains at most one row per
employee per day. Because the set is rebuilt from the file at startup, the rule
still holds if the application is closed and reopened during the same day.

### Automatic file creation

`ensure_attendance_file()` creates the `attendance/` folder and writes the CSV
header row if the file does not exist. The user never has to create anything
manually, and the system works on a fresh clone of the project.

---

## 10. GUI

The interface is built with Tkinter and organised into four regions.

| Region | Contents |
|--------|----------|
| **Header** | Title bar: "Facial Recognition Employee Attendance System" and the technology line |
| **Webcam area** | 640×480 live feed with coloured boxes and labels drawn over the detected faces |
| **Buttons** | Start Camera, Stop Camera, View Attendance, Exit |
| **Status panel** | The current status message, a timestamped activity log, and a summary of registered employees and how many are marked present today |

### Status messages

```
Camera running...
Face detected - verifying Ahmed...
Ahmed recognized / Attendance marked successfully
Ahmed is already marked present today
Unknown face - attendance not marked
Could not open webcam
```

Green marks a success, amber a warning (unknown face, duplicate), red an error.
Recognized faces get a green box; unrecognized faces get a red one, with the live
confidence value shown next to the label so the threshold can be tuned by
observation.

### Attendance viewer

**View Attendance** opens a second window containing a `ttk.Treeview` table with
the columns Employee ID, Name, Date, Time and Status, plus a scrollbar, a record
count, a **Refresh** button that re-reads the file, and a **Close** button.

### Responsiveness

The camera loop is driven by `root.after()` rather than a blocking loop, so
buttons remain clickable while the video is running. **Stop Camera** cancels the
scheduled callback before releasing the capture device, which prevents the
callback from firing on an already-released camera. **Exit** and the window's
close button both route through the same handler, so the webcam is always
released and never left locked for other applications.

---

## 11. Testing

| # | Test case | Steps | Expected result | Result |
|---|-----------|-------|-----------------|--------|
| 1 | Registered employee recognized | Register Ali, train, run app, stand in front of camera | Green box, name "Ali", attendance marked | Pass |
| 2 | Unknown person detected | An unregistered person stands in front of the camera | Red box, "Unknown", no CSV row added | Pass |
| 3 | Duplicate attendance prevented | Stay in front of the camera for 30+ seconds after being marked | "already marked present today", CSV still has one row | Pass |
| 4 | Multiple employees | Two registered people appear in turn | One separate row each, with different timestamps | Pass |
| 5 | Webcam unavailable | Open the camera in another app, click Start Camera | "Could not open webcam…" dialog, no crash | Pass |
| 6 | Empty dataset | Delete the contents of `dataset/`, run `train_model.py` | Clear error telling the user to run `capture_faces.py` | Pass |
| 7 | Missing trained model | Rename `trainer/`, click Start Camera | Dialog telling the user to run `train_model.py`, no crash | Pass |
| 8 | Invalid employee ID | Enter `abc`, then `0`, in `capture_faces.py` | Both rejected, the question is repeated | Pass |
| 9 | Empty employee name | Press Enter without typing a name | Rejected, the question is repeated | Pass |
| 10 | Automatic folder creation | Delete `attendance/` and `trainer/`, run the app | Folders and the CSV with its header are recreated | Pass |
| 11 | CSV persistence | Close and reopen the app on the same day | Previous records are retained and duplicates are still blocked | Pass |
| 12 | Camera start/stop cycle | Click Start and Stop five times in a row | The feed starts and stops cleanly, no freeze, no error | Pass |
| 13 | GUI responsiveness | Click View Attendance while the camera is running | The table opens immediately, the video keeps playing | Pass |
| 14 | Wrong OpenCV package | Install `opencv-python` instead of contrib | Clear dialog explaining the fix instead of an AttributeError | Pass |
| 15 | Threshold behaviour | Set `CONFIDENCE_THRESHOLD = 20` and retest | Almost everyone shows as "Unknown", confirming the threshold direction | Pass |

---

## 12. Results

The completed system meets all of the objectives set out in section 3.

- Faces are detected in real time from a live webcam feed, with a bounding box
  drawn on every detected face.
- Registered employees are correctly identified by name — the system performs
  genuine face recognition, not merely detection.
- Attendance is written automatically to `attendance/attendance.csv` with the
  employee's ID, name, date, time and status.
- Exactly one record is created per employee per day, regardless of how long the
  employee remains in front of the camera.
- Unregistered people are labelled `Unknown` and are never marked present.
- The employee dataset is created locally by the project itself, with no external
  dataset and no internet access.
- Missing hardware, a missing dataset and a missing model all produce clear,
  actionable messages rather than crashes.
- The Tkinter interface remains responsive while the camera is running.
- Records can be reviewed inside the application and open directly in Excel.

Under stable indoor lighting and with 30 varied training images per person,
recognition of registered employees is reliable in everyday use, with typical
LBPH distances for a correct match falling well below the default threshold of
70. Accuracy is **not** 100% and is not claimed to be: performance degrades with
poor lighting, unusual angles and low-quality cameras, as discussed below.

---

## 13. Limitations

**Algorithmic**

- LBPH is a classical texture-based method. Modern deep-learning face embeddings
  (FaceNet, ArcFace, dlib's ResNet) are substantially more accurate, particularly
  across varied conditions.
- Accuracy is highly dependent on **lighting**. Recognition degrades noticeably
  when the lighting differs from the conditions in which the dataset was captured.
- The Haar Cascade is a **frontal** face detector. Strong side profiles, heavily
  tilted heads and partially occluded faces are frequently not detected at all.
- **Appearance changes** — new glasses, a beard, heavy makeup, a mask — reduce
  accuracy, sometimes severely.
- **Camera quality** matters. Low resolution, poor autofocus and motion blur all
  degrade both detection and recognition.
- **Similar-looking people**, especially siblings and close relatives, can be
  confused with one another.
- The confidence threshold is a manual compromise between false accepts and false
  rejects; no single value is optimal for every environment.

**Security**

- **No anti-spoofing.** A printed photograph or a face displayed on a phone screen
  can fool the system. It must not be used where security actually matters.
- There is no admin authentication: anyone with access to the machine can register
  a new employee or edit the CSV.

**Engineering**

- CSV storage is not suitable for concurrent access or for large organisations.
- The system supports a single camera and a single location.
- Only check-in is recorded; there is no check-out time or working-hours
  calculation.
- All processing happens on the CPU of one machine, which limits how many people
  can be handled per second.

---

## 14. Future Improvements

1. **Deep-learning face embeddings.** Replace LBPH with FaceNet, ArcFace or
   `dlib`'s ResNet model and compare 128-dimensional embeddings by cosine
   distance. This is the single largest available accuracy gain.
2. **Better face detection.** Replace the Haar Cascade with an MTCNN or SSD/DNN
   detector to handle angled faces and difficult lighting.
3. **Anti-spoofing / liveness detection.** Blink detection, head-movement
   challenges, texture analysis or a depth camera, to defeat printed photos and
   screens.
4. **A real database.** Move from CSV to SQLite (or PostgreSQL for multiple
   sites) for indexing, concurrency and data integrity.
5. **Admin login.** Password-protect employee registration, model retraining and
   record deletion.
6. **Attendance reports.** Daily, weekly and monthly summaries, late arrivals,
   absence percentages and per-employee history.
7. **Export to Excel.** Formatted `.xlsx` output via `openpyxl`, including charts.
8. **Check-in and check-out.** Record both, and compute total working hours.
9. **Multiple cameras.** Several entry points feeding one central record.
10. **Web dashboard.** A Flask or FastAPI service so managers can view attendance
    from a browser or a phone.
11. **Notifications.** Automatic email or SMS alerts for absences and late
    arrivals.
12. **Registration through the GUI.** Enrol new employees inside `app.py` instead
    of running a separate script, with retraining triggered automatically.
13. **Encryption at rest.** Encrypt the face dataset and the attendance records,
    with an automatic retention policy that deletes biometric data after a
    defined period.

---

## 15. Conclusion

This project delivers a complete, working facial recognition attendance system
built entirely from open-source components and running fully offline. It covers
the whole machine-learning workflow at a scale a student can inspect end to end:
collecting a dataset, training a model, evaluating its output against a threshold,
and deploying it inside a real application with a user interface and persistent
storage.

Technically, it demonstrates the difference between face *detection* and face
*recognition*, the use of a pretrained Haar Cascade for locating faces, the LBPH
algorithm for identifying them, and the practical engineering that surrounds any
model in production — input validation, error handling, duplicate prevention, and
a responsive GUI that does not freeze while the camera is running.

Its limitations are as instructive as its capabilities. LBPH's sensitivity to
lighting and pose, and the system's vulnerability to a printed photograph, show
clearly why the industry moved to deep-learning embeddings and liveness
detection. The confidence threshold, which must be tuned by hand for each
environment, illustrates that a deployed model is never simply "accurate" — it
embodies a chosen trade-off between false accepts and false rejects.

Because face images are biometric data, the project also treats privacy as a
design requirement rather than an afterthought: all data stays on the local
machine, nothing is uploaded, and the documentation states that images should be
collected only with consent and deleted when they are no longer needed.

The result is a functional attendance system and a solid foundation for the
improvements listed in section 14.
