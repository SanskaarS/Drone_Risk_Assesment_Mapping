import os
import time
import cv2
import numpy as np
import torch

from djitellopy import Tello
from ultralytics import YOLO
from transformers import OwlViTProcessor, OwlViTForObjectDetection


# =========================================================
# OFFLINE MODE (IMPORTANT)
# =========================================================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


# =========================================================
# LOAD MODELS (LOCAL ONLY)
# =========================================================
print("[INFO] Loading YOLOv8...")
yolo = YOLO("yolov8n.pt")
print("[INFO] YOLO ready ✔")

print("[INFO] Loading OWL-ViT...")
processor = OwlViTProcessor.from_pretrained(
    "google/owlvit-base-patch32",
    local_files_only=True
)

owl_model = OwlViTForObjectDetection.from_pretrained(
    "google/owlvit-base-patch32",
    local_files_only=True
)
print("[INFO] OWL-ViT ready ✔")


# =========================================================
# DRONE SETUP
# =========================================================
drone = Tello()
drone.connect()
print("[INFO] Battery:", drone.get_battery())

drone.streamoff()
drone.streamon()
frame_reader = drone.get_frame_read()


# =========================================================
# YOLO DETECTION
# =========================================================
def yolo_detect(img):

    results = yolo(img)[0]

    for box in results.boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        if conf > 0.3:
            label = yolo.names[cls]

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(img, label, (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    return img


# =========================================================
# OWL-ViT (FIXED API)
# =========================================================
def owl_detect(img, prompts):

    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        inputs = processor(
            text=[prompts],
            images=rgb,
            return_tensors="pt"
        )

        outputs = owl_model(**inputs)

        target_sizes = torch.tensor([rgb.shape[:2]])

        results = owl_model.post_process_object_detection(
            outputs,
            threshold=0.15,
            target_sizes=target_sizes
        )[0]

        for score, label, box in zip(
            results["scores"],
            results["labels"],
            results["boxes"]
        ):
            x1, y1, x2, y2 = map(int, box.tolist())
            name = prompts[label]

            cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 2)
            cv2.putText(img, name, (x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

    except Exception as e:
        print("[OWL ERROR - skipped]:", e)

    return img


# =========================================================
# STABLE 360 SCAN
# =========================================================
def scan_room():

    print("[INFO] Scanning room...")

    frames = []

    for i in range(36):

        drone.send_rc_control(0, 0, 0, 20)
        time.sleep(0.2)
        drone.send_rc_control(0, 0, 0, 0)

        time.sleep(0.3)

        frame = frame_reader.frame

        if frame is not None:
            frame = cv2.resize(frame, (640, 480))
            frames.append(frame.copy())

    print("[INFO] Frames captured:", len(frames))
    return frames


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():

    drone.takeoff()
    time.sleep(2)

    frames = scan_room()

    print("[INFO] Stitching panorama...")

    stitcher = cv2.Stitcher_create()
    status, pano = stitcher.stitch(frames)

    if status != cv2.Stitcher_OK:
        print("[ERROR] Stitch failed")
        drone.land()
        return

    cv2.imwrite("panorama.jpg", pano)

    print("[INFO] YOLO running...")
    yolo_img = yolo_detect(pano.copy())

    print("[INFO] OWL-ViT running...")
    prompts = ["chair", "table", "sofa", "printer", "laptop", "bottle"]

    final = owl_detect(yolo_img, prompts)

    cv2.imwrite("final.jpg", final)

    # =====================================================
    # GUARANTEED DISPLAY (THIS FIXES YOUR “UI MISSING” ISSUE)
    # =====================================================
    cv2.imshow("DRONE RESULT", final)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("[INFO] Landing...")
    drone.land()


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()