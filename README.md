# 🖐️ Hand Gesture Controlled Pong Game

A real-time computer vision game where players control paddles using hand movements captured through a webcam.
The system uses **MediaPipe Hand Landmarker (Tasks API)** for accurate hand tracking and integrates it with a classic Pong-style game built using OpenCV.

---

## Overview

This project demonstrates the integration of **computer vision, real-time video processing, and interactive game logic**.
Hand gestures are detected and translated into paddle movements, enabling a touchless gameplay experience.

The application runs entirely locally using a webcam and does not require any external UI frameworks.

---

## Core Features

* Real-time hand tracking using MediaPipe Tasks API
* Detection of up to two hands simultaneously
* Left and right hand mapped to opposite paddles
* Smooth paddle control based on hand position
* Collision detection with dynamic ball physics
* Score tracking system
* Game over state with restart functionality
* Overlay-based rendering using transparent PNG assets
* Live camera preview integrated into the game screen

---

## Technologies Used

* Python 3
* OpenCV
* MediaPipe (Tasks API – Hand Landmarker)
* cvzone
* NumPy

---

## How It Works

1. Webcam captures live video frames
2. Frames are processed using MediaPipe Hand Landmarker
3. Hand landmarks are converted into bounding boxes
4. Hand position controls paddle movement
5. Ball physics and collision detection update each frame
6. UI elements (background, paddles, ball) are rendered using image overlays

---

## Project Structure

```id="pj3s82"
main.py                  # Main game logic
hand_landmarker.task     # MediaPipe hand tracking model
Resources/
 ├── Background.png
 ├── Ball.png
 ├── bat1.png
 ├── bat2.png
 └── gameOver.png
```

---

## Setup Instructions

### 1. Clone the Repository

```bash id="k2x91p"
git clone https://github.com/your-username/hand-gesture-pong.git
cd hand-gesture-pong
```

### 2. Install Dependencies

```bash id="p9s1aa"
pip install opencv-python mediapipe cvzone numpy
```

### 3. Download Required Model

Download the MediaPipe hand tracking model:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Place the file in the same directory as `main.py`.

---

## Running the Application

```bash id="s1a82m"
python main.py
```

---

## Controls

* Move your **right hand** → controls the **left paddle**
* Move your **left hand** → controls the **right paddle**
* Press **Q** → Quit the game
* Press **R** → Restart after game over

---

## Requirements

* Webcam (required)
* Python 3.8+
* Good lighting for accurate hand detection

---

## Limitations

* Performance depends on camera quality and lighting conditions
* IP-based or offline system (no network dependency, but no multiplayer)
* No sound effects or advanced physics system
* Hand detection may drop under occlusion or fast motion

---

## Possible Improvements

* Add sound effects and UI feedback
* Implement difficulty levels (ball speed scaling)
* Add multiplayer scoring system or AI opponent
* Improve tracking stability with smoothing filters
* Full-screen UI and better graphics pipeline

---

## Author

Rifaqat Islam
