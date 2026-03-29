import cv2
import cvzone
import numpy as np
import time
import math
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.core.base_options import BaseOptions
import os
import sys

# ------------------------------------------------------------
# Custom HandDetector using MediaPipe Tasks API
# ------------------------------------------------------------
class HandDetector:
    def __init__(self, detectionCon=0.8, maxHands=2, model_path='hand_landmarker.task'):
        self.detectionCon = detectionCon
        self.maxHands = maxHands
        self.model_path = model_path
        self.results = None

        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"ERROR: Hand landmark model not found at {model_path}")
            print("Please download it from:")
            print("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
            sys.exit(1)

        # Configure HandLandmarker
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=maxHands,
            min_hand_detection_confidence=detectionCon,
            min_hand_presence_confidence=detectionCon,
            min_tracking_confidence=detectionCon
        )
        self.detector = HandLandmarker.create_from_options(options)

    def findHands(self, img, flipType=False, draw=True):
        """
        Detects hands, optionally draws landmarks, and returns a list of hand dictionaries.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        timestamp_ms = int(time.time() * 1000)

        self.results = self.detector.detect_for_video(mp_image, timestamp_ms)

        hands = []
        if self.results and self.results.hand_landmarks:
            h, w, _ = img.shape

            for idx, hand_landmarks in enumerate(self.results.hand_landmarks):
                # Extract pixel coordinates for bounding box
                x_coords = [lm.x * w for lm in hand_landmarks]
                y_coords = [lm.y * h for lm in hand_landmarks]
                x_min = int(min(x_coords))
                x_max = int(max(x_coords))
                y_min = int(min(y_coords))
                y_max = int(max(y_coords))
                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

                # Get handedness
                handedness = "Unknown"
                if self.results.handedness:
                    handedness = self.results.handedness[idx][0].category_name

                hand = {
                    'bbox': bbox,
                    'type': handedness,
                    'lmList': hand_landmarks
                }
                hands.append(hand)

                # Draw landmarks if requested
                if draw:
                    self._draw_landmarks(img, hand_landmarks)

        return hands, img

    def _draw_landmarks(self, img, hand_landmarks):
        """Draws hand landmarks and connections."""
        h, w, _ = img.shape
        connections = [
            (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
            (0,9),(9,10),(10,11),(11,12), (0,13),(13,14),(14,15),(15,16),
            (0,17),(17,18),(18,19),(19,20), (5,9),(9,13),(13,17)
        ]
        for start, end in connections:
            x1 = int(hand_landmarks[start].x * w)
            y1 = int(hand_landmarks[start].y * h)
            x2 = int(hand_landmarks[end].x * w)
            y2 = int(hand_landmarks[end].y * h)
            cv2.line(img, (x1, y1), (x2, y2), (255, 255, 255), 2)
        for lm in hand_landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(img, (cx, cy), 3, (255, 0, 255), cv2.FILLED)

# ------------------------------------------------------------
# Helper function to load images with error checking
# ------------------------------------------------------------
def load_image(path, name, with_alpha=False):
    """Load image; with_alpha=True for overlay images, else BGR."""
    flag = cv2.IMREAD_UNCHANGED if with_alpha else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        print(f"ERROR: Could not load {name} from {path}")
        print("Make sure the 'Resources' folder exists and contains all required images.")
        sys.exit(1)
    return img

# ------------------------------------------------------------
# Main Game Code
# ------------------------------------------------------------
# Determine script directory
script_dir = os.path.dirname(os.path.abspath(__file__))
resources_dir = os.path.join(script_dir, "Resources")

# Load images (background and gameOver as BGR; ball/bats with alpha)
imgBackground = load_image(os.path.join(resources_dir, "Background.png"), "Background.png", with_alpha=False)
imgGameOver = load_image(os.path.join(resources_dir, "gameOver.png"), "gameOver.png", with_alpha=False)
imgBall = load_image(os.path.join(resources_dir, "Ball.png"), "Ball.png", with_alpha=True)
imgBat1 = load_image(os.path.join(resources_dir, "bat1.png"), "bat1.png", with_alpha=True)
imgBat2 = load_image(os.path.join(resources_dir, "bat2.png"), "bat2.png", with_alpha=True)

# Resize background to match camera frame (1280x720)
imgBackground = cv2.resize(imgBackground, (1280, 720))

# Hand Detector (model path)
detector = HandDetector(detectionCon=0.8, maxHands=2, model_path=os.path.join(script_dir, 'hand_landmarker.task'))

# Camera setup
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

# Game variables
ballPos = [100, 100]
speedX = 15
speedY = 15
gameOver = False
score = [0, 0]

while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame from camera")
        break

    img = cv2.flip(img, 1)          # mirror image
    imgRaw = img.copy()

    # Find hands
    hands, img = detector.findHands(img, flipType=False, draw=True)

    # Overlay background (ensure both images are 3-channel BGR and same size)
    img = cv2.addWeighted(img, 0.2, imgBackground, 0.8, 0)

    # Process hands
    if hands:
        for hand in hands:
            x, y, w_box, h_box = hand['bbox']
            h1, w1, _ = imgBat1.shape
            y1 = y - h1 // 2
            y1 = np.clip(y1, 20, 415)

            # Swap controls because image is flipped
            if hand['type'] == "Left":
                # Left hand -> controls RIGHT bat
                img = cvzone.overlayPNG(img, imgBat2, (1195, y1))
                if 1195 - 50 < ballPos[0] < 1195 and y1 < ballPos[1] < y1 + h1:
                    speedX = -speedX
                    ballPos[0] -= 30
                    score[1] += 1

            if hand['type'] == "Right":
                # Right hand -> controls LEFT bat
                img = cvzone.overlayPNG(img, imgBat1, (59, y1))
                if 59 < ballPos[0] < 59 + w1 and y1 < ballPos[1] < y1 + h1:
                    speedX = -speedX
                    ballPos[0] += 30
                    score[0] += 1

    # Game Over check
    if ballPos[0] < 40 or ballPos[0] > 1200:
        gameOver = True

    if gameOver:
        img = imgGameOver
        cv2.putText(img, str(score[1] + score[0]).zfill(2), (585, 360),
                    cv2.FONT_HERSHEY_COMPLEX, 2.5, (200, 0, 200), 5)
    else:
        # Move ball
        if ballPos[1] >= 500 or ballPos[1] <= 10:
            speedY = -speedY

        ballPos[0] += speedX
        ballPos[1] += speedY

        # Draw ball
        img = cvzone.overlayPNG(img, imgBall, ballPos)

        # Display scores
        cv2.putText(img, str(score[0]), (300, 650),
                    cv2.FONT_HERSHEY_COMPLEX, 3, (255, 255, 255), 5)
        cv2.putText(img, str(score[1]), (900, 650),
                    cv2.FONT_HERSHEY_COMPLEX, 3, (255, 255, 255), 5)

    # Mini raw view
    img[580:700, 20:233] = cv2.resize(imgRaw, (213, 120))

    cv2.imshow("Image", img)
    key = cv2.waitKey(1)

    # Quit on 'Q'
    if key == ord('q'):
        break

    # Reset on 'r'
    if key == ord('r'):
        ballPos = [100, 100]
        speedX = 15
        speedY = 15
        gameOver = False
        score = [0, 0]
        imgGameOver = cv2.imread(os.path.join(resources_dir, "gameOver.png"))

# Cleanup
cap.release()
cv2.destroyAllWindows()