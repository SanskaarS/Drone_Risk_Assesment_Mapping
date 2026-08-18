VOID DRONE - AI Risk Assessment & Mapping

An AI-powered drone scanning system that uses a DJI Tello drone,
computer vision, and object detection to scan an environment, identify
objects, estimate their distance, and generate a spatial risk map.

The system combines YOLOv8m-seg with optional OWL-ViT detection
and provides a Flask web dashboard for controlling the drone and viewing
scan results.

Features

Connects to and controls a DJI Tello drone

Live camera stream through the Tello video feed

AI-based object detection using YOLOv8m-seg

Optional zero-shot object detection using OWL-ViT

Object detection deduplication using IoU

Distance estimation from detected object bounding boxes

Risk scoring based on:

Object type

Estimated distance from the drone

Five risk levels:

CRITICAL

HIGH

MEDIUM

LOW

MINIMAL

Automated 360-degree scanning

Captures 8 viewpoints at 45-degree intervals

Selects sharper frames using a blur score

Saves raw and processed detection frames

Generates a 2D spatial map of detected objects

Displays risk levels directly on the map

Flask API for drone control, scanning, status, frames, and map data

Runs the Flask server on port 5000

How It Works

The scanning pipeline works in several stages:

DJI Tello Drone
       |
       v
Camera Frames
       |
       v
Frame Quality Selection
       |
       +-------------------+
       |                   |
       v                   v
    YOLOv8m-seg         OWL-ViT
       |                   |
       +---------+---------+
                 |
                 v
        Detection Deduplication
                 |
                 v
          Distance Estimation
                 |
                 v
            Risk Scoring
                 |
                 v
          Spatial Coordinates
                 |
          +------+------+
          |             |
          v             v
   Detected Frames   Spatial Map

1. Drone Scan

The drone rotates through eight positions:

0°

45°

90°

135°

180°

225°

270°

315°

At each position, the system captures several frames and selects the
sharpest frame using a Laplacian-based blur score.

2. Object Detection

Each captured frame is processed with YOLOv8m-seg.

If OWL-ViT is available locally, it is also used to detect a broader set
of user-defined objects such as desks, cabinets, projectors,
whiteboards, safety equipment, and other classroom or laboratory
objects.

Detections from both models are combined and overlapping detections are
removed using Intersection over Union (IoU).

3. Distance Estimation

The system estimates object distance from the detected bounding box
width.

The calculation uses an estimated real-world object width and a
calibrated focal length:

distance = (real object width × focal length) / bounding box width

The current implementation uses a focal length of approximately 455.3.

Because this is an image-based estimate, the distance should be treated
as an approximation rather than a precise measurement.

4. Risk Assessment

Every detected object receives a base risk score.

The final risk score combines the object's base risk with a proximity
factor. Objects that are closer to the drone receive a higher proximity
contribution.

Risk levels are:

Risk Level     Score Range

CRITICAL       0.75 - 1.00
HIGH           0.55 - 0.74
MEDIUM         0.35 - 0.54
LOW            0.15 - 0.34
MINIMAL        0.00 - 0.14

People receive the highest base risk score because they are treated as
the highest-priority obstacle.

5. Spatial Mapping

Detected objects are converted into approximate 2D coordinates using
their estimated distance and viewing angle.

The generated map contains:

Drone position

Distance range rings

Detected objects

Object labels

Risk levels

Risk scores

<img width="800" height="800" alt="map" src="https://github.com/user-attachments/assets/1eeb7933-b54c-4986-8836-4c8987c25b57" />


The map is saved as:

detected_frames/map.png

Project Structure

A typical project structure looks like:

DroneProject/
├── main Python file
├── templates/
│   └── index.html
├── raw_frames/
│   └── captured scan frames
├── detected_frames/
│   ├── processed detection frames
│   └── map.png
├── yolov8m-seg.pt
└── README.md

The application creates raw_frames and detected_frames automatically
if they do not already exist.

Requirements

The project uses Python and the following major libraries:

Python

Flask

OpenCV

NumPy

PyTorch

djitellopy

Ultralytics

Transformers for optional OWL-ViT support

A DJI Tello drone is required for the physical scanning functionality.

The YOLO model file is also required:

yolov8m-seg.pt

OWL-ViT is optional. The application checks whether the required
Transformers components are available and disables OWL-ViT if they
cannot be loaded.

Installation

1. Clone the repository

git clone https://github.com/SanskaarS/Drone_Risk_Assesment_Mapping.git
cd Drone_Risk_Assesment_Mapping

2. Create a virtual environment

Windows:

python -m venv venv
venv\Scripts\activate

macOS/Linux:

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

Install the required Python packages:

pip install flask opencv-python numpy torch djitellopy ultralytics transformers

Depending on your computer and PyTorch setup, you may need to install
the appropriate PyTorch build separately.

4. Add the YOLO model

Place the YOLO model file in the project root:

yolov8m-seg.pt

The application loads it directly with:

YOLO("yolov8m-seg.pt")

5. OWL-ViT

OWL-ViT support is optional.

The current application is configured to load the model locally and
forces Hugging Face/Transformers into offline mode. This means the
required OWL-ViT model files must already be available locally if you
want to use OWL-ViT.

Running the Application

Connect your computer to the DJI Tello's Wi-Fi network, then start the
Flask application:

python app.py

Replace app.py with the actual Python filename if your main file has a
different name.

The server runs on:

http://localhost:5000

The Flask application listens on all network interfaces using port
5000.

API Endpoints

Endpoint                Method                  Purpose

/                     GET                     Loads the web dashboard

/api/status           GET                     Returns drone and scan
status

/api/map              GET                     Returns the spatial map
data

/api/connect          POST                    Connects to the Tello
and starts its video
stream

/api/takeoff          POST                    Commands the drone to
take off

/api/land             POST                    Commands the drone to
land

/api/emergency        POST                    Sends an emergency
command

/api/scan             POST                    Starts an automated
scan

/api/frames           GET                     Returns captured raw
and detected frames

Scan Process

When a scan is started, the system:

Clears previous scan data.

Rotates the drone through eight viewpoints.

Captures multiple frames at each viewpoint.

Selects a sharper frame from the available samples.

Saves the raw frames.

Lands the drone.

Runs YOLOv8m-seg and optional OWL-ViT detection.

Removes duplicate detections.

Estimates object distances.

Calculates risk scores.

Converts detections into approximate spatial coordinates.

Saves annotated detection frames.

Generates the final spatial risk map.

Risk Model

The risk system uses an object-specific base score and a distance
modifier.

Conceptually:

Final Risk = Base Object Risk × 0.60
           + Proximity Risk × 0.40

The result is capped at 1.0.

Objects closer to the drone receive a larger proximity contribution.
This allows the same object to become more important to the risk
assessment as the drone gets closer to it.

Frame Quality

The scanner uses the variance of the Laplacian to estimate image
sharpness.

Higher values indicate a sharper image, allowing the system to select a
better frame before running object detection.

This is useful because the drone can experience motion and camera blur
while rotating.

Safety

This project controls a physical drone. Always operate the drone
responsibly and follow applicable laws, regulations, manufacturer
instructions, and local safety requirements.

Test the system in a controlled environment and maintain a safe area
around the drone and people.

The risk map is an AI-based estimation and should not be treated as a
guaranteed collision-avoidance system.

Technologies

Python - Core application

Flask - Web server and API

OpenCV - Image processing and visualization

YOLOv8m-seg - Object detection

OWL-ViT - Optional zero-shot object detection

PyTorch - Machine learning inference

NumPy - Numerical processing

djitellopy - DJI Tello control

HTML/CSS/JavaScript - Web dashboard

Current Limitations

Distance estimation depends on estimated object widths and camera
calibration.

The spatial map is a 2D approximation of the environment.

Object detection accuracy depends on lighting, camera quality, model
confidence, and object visibility.

OWL-ViT requires its model files to be available locally because the
application uses offline mode.

The system is designed for controlled scanning rather than
guaranteed autonomous collision avoidance.

Project Goal

The goal of VOID DRONE is to combine autonomous drone scanning with
computer vision and risk assessment to create a visual representation of
potential obstacles in an environment.

The project demonstrates how drone telemetry, computer vision, object
detection, geometric estimation, and a web interface can be combined
into a single real-time robotics application.
