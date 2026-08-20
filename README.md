# AI Automated Bottle Inspection

An AI-based automated bottle inspection system using **YOLO object detection** and **OpenCV** to detect and classify bottle components and potential defects in real time.

## Overview

This project implements a low-cost computer vision system for automated bottle inspection. A camera observes bottles moving through an inspection area, while a YOLO object detection model identifies relevant bottle components and detects potential defects.

The system is designed to demonstrate how **artificial intelligence, computer vision, and automation** can be combined to perform quality inspection without relying on manual visual inspection.

### Current Detection Classes

The trained model detects three classes:

* **Bottle** — detects the bottle itself.
* **Cap** — detects a correctly positioned bottle cap.
* **Crooked cap** — detects a cap that is incorrectly positioned or misaligned.

The detection results can be used to determine whether a bottle passes or fails the inspection.

## How the System Works

The inspection process follows a simple computer vision pipeline:

1. **Image acquisition**
   A live camera captures images of bottles as they enter the inspection area.

2. **Object detection**
   The captured image is passed to a YOLO model trained specifically for this bottle inspection task.

3. **Detection and classification**
   The model identifies bottles, correctly positioned caps, and crooked caps.

4. **Inspection decision**
   The detected objects are used to determine whether the bottle passes the inspection or contains a detected defect.

5. **Result logging**
   Inspection results can be recorded together with a timestamp for later analysis.

### System Pipeline

```text
Camera
   │
   ▼
Image Capture
   │
   ▼
YOLO Object Detection
   │
   ├── Bottle
   ├── Cap
   └── Crooked Cap
   │
   ▼
Inspection Decision
   │
   ├── PASS
   └── FAIL
   │
   ▼
Inspection Log
```
## Technologies

* **Python** — main programming language
* **YOLOv8 (Ultralytics)** — object detection model
* **OpenCV** — camera access and real-time image processing
* **PyTorch** — machine learning framework used by YOLO
* **Roboflow** — dataset annotation and preparation
* **NumPy** — numerical and array-based image processing
* **Matplotlib** — visualization and analysis
* **Git & GitHub** — version control and project management

## Dataset and Model

The object detection model was trained using a custom dataset of bottle images. The images were annotated for the three detection classes used by the inspection system:

* `bottle`
* `cap`
* `crooked_cap`

The dataset was annotated and prepared using **Roboflow** and exported in YOLO format.

The model was trained using **Ultralytics YOLOv8**, starting from a pretrained YOLOv8 nano model (`yolov8n.pt`).

The training process included a manually defined training, validation, and test split.

### Model Training

The model was trained using the following general configuration:

* **Model:** YOLOv8n
* **Image size:** 640 × 640
* **Epochs:** 50
* **Batch size:** 8
* **Task:** Object detection

The best-performing trained weights are saved as `best.pt`.

## Project Structure

```text
ai-automated-bottle-inspection/
│
├── dataset/                 # Dataset used for training and evaluation
│
├── defects/                 # Images with detected defects
│
├── models/                  # Trained YOLO model weights
│
├── notebooks/               # Jupyter notebooks for training and experimentation
│
├── main.py                  # Main application entry point
│
├── .gitignore               # Files and folders excluded from version control
│
└── README.md                # Project documentation
```

The project is organized to separate the dataset, trained models, experimental notebooks, and application code.
## Installation

### 1. Clone the repository

Clone the repository from GitHub and navigate into the project directory:

```bash
git clone https://github.com/elmavdiu/ai-automated-bottle-inspection.git

cd ai-automated-bottle-inspection
```

### 2. Create a Conda environment

Create a dedicated Conda environment for the project:

```bash
conda create -n bottle_ai python=3.10
```

Activate the environment:

```bash
conda activate bottle_ai
```

### 3. Install the required dependencies

Install all required Python packages using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

The requirements file contains the Python dependencies needed to run the bottle inspection system, including **Ultralytics, OpenCV, PyTorch, NumPy, and Matplotlib**.

### 4. Verify the installation

Verify that the main dependencies were installed correctly:

```bash
python -c "import cv2, torch, ultralytics, numpy, matplotlib; print('Installation successful')"
```

If the command runs without errors, the environment is ready to run the project.

### 5. Run the application

Activate the Conda environment if it is not already active:

```bash
conda activate bottle_ai
```

Then run the main application:

```bash
python main.py
```

The application will start the bottle inspection system and use the trained YOLO model to perform real-time object detection through the connected camera.
## Usage

After completing the installation steps, the bottle inspection system can be started using the main application.

### 1. Connect the camera

Connect the camera that will be used for bottle inspection to the computer.

The camera index used by OpenCV may need to be adjusted depending on the connected cameras. In `main.py`, the camera is initialized with:

```python
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
```

The number `1` specifies the camera index. If the system does not open the intended camera, change this value to the appropriate camera index, for example:

```python
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
```

Typically, `0` refers to the first available camera, while `1` refers to the second. The correct index depends on the cameras connected to the computer.

### 2. Start the inspection system

Activate the Conda environment:

```bash
conda activate bottle_ai
```

Run the main application:

```bash
python main.py
```

The application will open a live camera feed and use the trained YOLO model to detect bottle components in real time.

### 3. Perform an inspection

Place a bottle within the camera's field of view.

The system detects:

* **Bottle**
* **Cap**
* **Crooked cap**

Based on the detected objects, the system determines whether the bottle passes the inspection or contains a detected defect.

### 4. Inspection results

The live camera feed displays the detected objects and their corresponding bounding boxes.

The inspection result is classified as:

```text
PASS
```

when no defect is detected, or:

```text
FAIL
```

when a crooked cap or another configured defect is detected.

Inspection results can also be recorded in a CSV log together with the corresponding timestamp.

### 5. Stopping the application

To stop the live inspection system, press **`q`** while the camera window is active.

The application will release the camera and terminate the inspection process.
## Results

The trained YOLO model is able to detect and classify the three bottle-related classes in real time:

* **Bottle**
* **Cap**
* **Crooked cap**

During operation, the model draws bounding boxes around detected objects and assigns each detection a class label and confidence score.

The detected objects are then used by the inspection logic to determine the condition of the bottle.

### Example Inspection Outcomes

**PASS**

A bottle with a correctly positioned cap is considered to have passed the configured inspection.

```text
Bottle detected
Cap detected
→ PASS
```

**FAIL**

A bottle with a detected crooked cap is considered to have failed the inspection.

```text
Bottle detected
Crooked cap detected
→ FAIL
```

The inspection results can also be logged with timestamps, allowing the results of multiple inspections to be recorded for later analysis.
## Limitations

Although the system demonstrates the use of AI-based computer vision for automated bottle inspection, it is currently a prototype and has several limitations.

### Dataset Size

The model was trained on a relatively small custom dataset. A larger and more diverse dataset would likely improve the model's ability to generalize to different bottle appearances, cap positions, lighting conditions, and backgrounds.

### Limited Defect Detection

The current model is configured to detect only one specific bottle defect: a **crooked or misaligned cap**.

Other potential defects, such as missing caps, damaged bottles, incorrect fill levels, or damaged labels, are not currently included in the detection classes.

### Camera and Environment Dependence

The system is designed for a controlled inspection environment. Changes in lighting, camera position, background, viewing angle, or bottle placement may affect detection performance.

### Prototype-Level Automation

The current system demonstrates the computer vision and inspection logic but does not include a fully automated industrial conveyor system, bottle positioning mechanism, or physical sorting/rejection mechanism.

### Model Performance

The model's predictions depend on the quality and diversity of the training data. Although the system can perform real-time detection, further evaluation on a larger independent test dataset would be required before considering the system suitable for industrial quality control.
## Demo

### Real-Time Detection

![Real-time bottle inspection](Report_final/figures/results/inspected_good.png)

The system detects the bottle and cap in real time and displays the corresponding
bounding boxes and confidence scores.

### Defect Detection

![Crooked cap detection](Report_final/figures/results/inspected_crooked.png)

A crooked cap is detected and classified as a defect, resulting in a FAIL inspection.
## Future Improvements

Possible future improvements include:

- Expanding the dataset with more images and greater variation in lighting,
  bottle orientation, and backgrounds.
- Adding additional defect classes such as missing caps, damaged bottles,
  and incorrect fill levels.
- Implementing automated bottle positioning and conveyor-belt integration.
- Adding an automatic rejection mechanism for defective bottles.
- Improving inspection reliability through additional camera views or sensors.
- Evaluating the model using a larger independent test dataset and reporting
  metrics such as precision, recall, and mAP.
- Optimizing the system for deployment on low-cost edge hardware.