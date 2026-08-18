import cv2
import mediapipe as mp
from djitellopy import Tello
import time
import numpy as np

# ---------------- DRONE SETUP ----------------
drone = Tello()
drone.connect()
print("Battery:", drone.get_battery())

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

# IMPORTANT: Mac camera backend fix
cap = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)

finger_history = []

# ---------------- FINGER COUNT ----------------
def count_fingers(hand_landmarks):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # Thumb
    if abs(hand_landmarks.landmark[tips[0]].x -
           hand_landmarks.landmark[tips[0] - 1].x) > 0.04:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers
    for i in range(1, 5):
        if hand_landmarks.landmark[tips[i]].y < hand_landmarks.landmark[tips[i] - 2].y - 0.02:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

# ---------------- COMMAND MAP ----------------
def get_command(fingers):
    if fingers == 0:
        return "STOP"
    elif fingers == 5:
        return "HOVER"
    elif fingers == 2:
        return "FORWARD"
    elif fingers == 1:
        return "UP"
    elif fingers == 3:
        return "LEFT"
    elif fingers == 4:
        return "RIGHT"
    else:
        return "UNKNOWN"

# ---------------- DRONE CONTROL ----------------
def execute_command(command):
    if command == "FORWARD":
        drone.send_rc_control(0, 20, 0, 0)

    elif command == "LEFT":
        drone.send_rc_control(-20, 0, 0, 0)

    elif command == "RIGHT":
        drone.send_rc_control(20, 0, 0, 0)

    elif command == "UP":
        drone.send_rc_control(0, 0, 20, 0)

    elif command == "STOP" or command == "HOVER":
        drone.send_rc_control(0, 0, 0, 0)

# ---------------- SURVEY / MAPPING MODE ----------------
def survey_room(drone, cap):
    images = []
    print("Starting room survey...")

    # slow rotation for better stitching
    drone.send_rc_control(0, 0, 0, 15)

    start_time = time.time()

    while time.time() - start_time < 20:  # adjust for full 360°
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (640, 480))
            images.append(frame)

        time.sleep(0.15)

    # stop rotation
    drone.send_rc_control(0, 0, 0, 0)

    print(f"Captured {len(images)} frames. Stitching...")

    if len(images) < 5:
        print("Not enough images to stitch.")
        return

    stitcher = cv2.Stitcher_create()
    status, panorama = stitcher.stitch(images)

    if status == cv2.Stitcher_OK:
        print("Survey complete!")
        cv2.imshow("Room Panorama", panorama)
        cv2.waitKey(0)
        cv2.destroyWindow("Room Panorama")
    else:
        print("Stitching failed. Try slower rotation or better lighting.")

# ---------------- MAIN LOOP ----------------
flying = False

while True:
    success, img = cap.read()
    if not success:
        print("Camera error")
        break

    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    command = "NONE"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            finger_count = count_fingers(hand_landmarks)

            finger_history.append(finger_count)
            if len(finger_history) > 5:
                finger_history.pop(0)

            stable_count = max(set(finger_history), key=finger_history.count)
            command = get_command(stable_count)

            cv2.putText(img, f'Command: {command}', (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # execute movement only if flying
    if flying:
        execute_command(command)

    cv2.putText(img, "T=Takeoff | L=Land | S=Survey | ESC=Exit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Gesture Drone Control", img)

    key = cv2.waitKey(1) & 0xFF

    # ---------------- CONTROLS ----------------
    if key == ord('t'):
        drone.takeoff()
        flying = True

    elif key == ord('l'):
        drone.land()
        flying = False

    elif key == ord('s'):
        if flying:
            survey_room(drone, cap)
        else:
            print("Takeoff first before survey mode")

    elif key == 27:  # ESC
        if flying:
            drone.land()
        break

# ---------------- CLEANUP ----------------
cap.release()
cv2.destroyAllWindows()