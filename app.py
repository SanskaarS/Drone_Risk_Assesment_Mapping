import os
import time
import threading
import cv2
import numpy as np
import torch
import math

from flask import Flask, Response, jsonify, render_template, send_from_directory
from djitellopy import Tello
from ultralytics import YOLO

try:
    from transformers import OwlViTProcessor, OwlViTForObjectDetection
    OWL_AVAILABLE = True
except ImportError:
    OWL_AVAILABLE = False

# Force HuggingFace models to run completely offline
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw_frames")
DETECTED_DIR = os.path.join(BASE_DIR, "detected_frames")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(DETECTED_DIR, exist_ok=True)

app = Flask(__name__)

drone = None
frame_reader = None
spatial_map = []

status = {
    "connected": False,
    "airborne": False,
    "battery": 0,
    "scanning": False,
    "scan_phase": "",
    "scan_progress": 0,
    "scan_total": 0,
    "frame_count": 0,
    "last_error": ""
}

YOLO_REMAP = {
    "tv": "monitor/screen",
    "laptop": "laptop",
    "keyboard": "keyboard",
    "mouse": "computer mouse",
    "cell phone": "phone",
    "book": "book/notebook",
    "chair": "chair",
    "couch": "sofa/couch",
    "potted plant": "plant",
    "bottle": "bottle",
    "cup": "cup/mug",
    "backpack": "backpack",
    "suitcase": "bag/suitcase",
    "clock": "clock",
    "scissors": "scissors",
    "remote": "remote control",
    "sink": "sink",
    "refrigerator": "fridge",
    "microwave": "microwave",
    "person": "person",
    "dining table": "table",
}

OWL_PROMPTS = [
    "office chair", "student chair", "desk chair", "stool",
    "desk", "table", "lab table", "bookshelf", "cabinet", "filing cabinet",
    "sofa", "couch",
    "computer monitor", "desktop monitor", "laptop computer",
    "computer keyboard", "computer mouse", "desktop computer tower",
    "tablet", "smartphone", "webcam",
    "projector", "projector screen", "smartboard", "whiteboard",
    "speaker", "headset",
    "printer", "scanner", "router", "power strip", "USB hub",
    "stapler", "scissors", "ruler", "calculator",
    "pen holder", "notebook", "textbook", "binder", "folder",
    "microscope", "beaker", "fire extinguisher", "first aid kit",
    "safety goggles",
    "door", "window", "clock", "ceiling light", "desk lamp",
    "bulletin board", "whiteboard eraser",
    "backpack", "laptop bag",
    "water bottle", "trash can", "recycling bin",
    "hand sanitizer", "tissue box",
]

OBJECT_WIDTHS = {
    "monitor/screen": 0.55,
    "computer monitor": 0.55,
    "desktop monitor": 0.55,
    "laptop": 0.35,
    "laptop computer": 0.35,
    "keyboard": 0.45,
    "computer keyboard": 0.45,
    "computer mouse": 0.10,
    "phone": 0.08,
    "smartphone": 0.08,
    "tablet": 0.20,
    "book/notebook": 0.22,
    "notebook": 0.22,
    "textbook": 0.22,
    "chair": 0.60,
    "office chair": 0.60,
    "student chair": 0.50,
    "desk chair": 0.60,
    "stool": 0.40,
    "couch": 1.80,
    "sofa": 1.80,
    "sofa/couch": 1.80,
    "plant": 0.30,
    "potted plant": 0.30,
    "bottle": 0.08,
    "water bottle": 0.08,
    "cup/mug": 0.10,
    "backpack": 0.35,
    "laptop bag": 0.40,
    "suitcase": 0.50,
    "bag/suitcase": 0.50,
    "clock": 0.25,
    "scissors": 0.15,
    "remote": 0.18,
    "remote control": 0.18,
    "person": 0.45,
    "table": 1.20,
    "dining table": 1.40,
    "desk": 1.20,
    "lab table": 1.40,
    "trash can": 0.30,
    "recycling bin": 0.30,
    "door": 0.90,
    "window": 1.00,
}

# ── Risk Assessment ────────────────────────────────────────────────────────────

# Base risk scores per object type (0.0–1.0)
# Reflects both collision danger and flight-path obstruction likelihood
RISK_TABLE = {
    # People — always highest priority
    "person":               0.95,
    # Structural obstructions
    "door":                 0.85,
    "wall":                 0.90,
    "ceiling light":        0.75,
    "window":               0.70,
    "projector screen":     0.60,
    "smartboard":           0.55,
    "projector":            0.65,
    "desk lamp":            0.55,
    "bulletin board":       0.40,
    "whiteboard":           0.35,
    # Large furniture
    "bookshelf":            0.70,
    "cabinet":              0.65,
    "filing cabinet":       0.65,
    "table":                0.70,
    "dining table":         0.70,
    "desk":                 0.70,
    "lab table":            0.70,
    "chair":                0.65,
    "office chair":         0.65,
    "student chair":        0.60,
    "desk chair":           0.65,
    "stool":                0.55,
    "couch":                0.60,
    "sofa":                 0.60,
    "sofa/couch":           0.60,
    # Electronics / equipment
    "monitor/screen":       0.45,
    "computer monitor":     0.45,
    "desktop monitor":      0.45,
    "desktop computer tower": 0.40,
    "printer":              0.45,
    "scanner":              0.40,
    "router":               0.35,
    "power strip":          0.30,
    "speaker":              0.35,
    "microscope":           0.40,
    "beaker":               0.30,
    "laptop":               0.30,
    "laptop computer":      0.30,
    "webcam":               0.20,
    "tablet":               0.20,
    "keyboard":             0.20,
    "computer keyboard":    0.20,
    # Safety items
    "fire extinguisher":    0.50,
    "first aid kit":        0.20,
    "safety goggles":       0.10,
    # Containers / bins
    "trash can":            0.35,
    "recycling bin":        0.35,
    "bag/suitcase":         0.25,
    "backpack":             0.30,
    "laptop bag":           0.30,
    # Small items — minimal obstruction risk
    "plant":                0.30,
    "potted plant":         0.30,
    "clock":                0.20,
    "scissors":             0.25,
    "phone":                0.15,
    "smartphone":           0.15,
    "book/notebook":        0.15,
    "notebook":             0.15,
    "textbook":             0.15,
    "bottle":               0.10,
    "water bottle":         0.10,
    "cup/mug":              0.10,
    "remote control":       0.10,
    "computer mouse":       0.15,
    "stapler":              0.15,
    "pen holder":           0.10,
    "tissue box":           0.10,
    "hand sanitizer":       0.10,
    "calculator":           0.15,
    "ruler":                0.10,
    "binder":               0.15,
    "folder":               0.10,
    "USB hub":              0.15,
}

# (min_score, label, BGR color)
RISK_LEVELS = [
    (0.75, "CRITICAL", (0,   0,  220)),   # red
    (0.55, "HIGH",     (0,  60,  255)),   # orange-red
    (0.35, "MEDIUM",   (0, 140,  255)),   # orange
    (0.15, "LOW",      (0, 220,  200)),   # yellow-green
    (0.00, "MINIMAL",  (0, 200,   80)),   # green
]


def calculate_risk(label: str, distance: float):
    """Return (risk_score 0.0–1.0, level_str, bgr_color)."""
    base = RISK_TABLE.get(label, 0.25)   # unknown objects get mild default

    # Proximity modifier — closer objects are more dangerous regardless of type
    if distance <= 0.5:
        prox = 1.0
    elif distance <= 1.0:
        prox = 0.85
    elif distance <= 1.5:
        prox = 0.65
    elif distance <= 2.5:
        prox = 0.45
    elif distance <= 4.0:
        prox = 0.25
    else:
        prox = 0.10

    score = min(1.0, base * 0.60 + prox * 0.40)

    for threshold, level, color in RISK_LEVELS:
        if score >= threshold:
            return round(score, 2), level, color

    return round(score, 2), "MINIMAL", (0, 200, 80)


# ── Detection models ───────────────────────────────────────────────────────────

print("[INFO] Loading YOLOv8m-seg ...")
yolo_model = YOLO("yolov8m-seg.pt")
print("[INFO] YOLO ready")

owl_processor = None
owl_model_obj = None

if OWL_AVAILABLE:
    try:
        print("[INFO] Loading OWL-ViT ...")
        owl_processor = OwlViTProcessor.from_pretrained(
            "google/owlvit-base-patch32", local_files_only=True)
        owl_model_obj = OwlViTForObjectDetection.from_pretrained(
            "google/owlvit-base-patch32", local_files_only=True)
        print("[INFO] OWL-ViT ready")
    except Exception as e:
        print(f"[WARN] OWL-ViT failed: {e}")
        OWL_AVAILABLE = False


def run_yolo(img):
    results = yolo_model(img, verbose=False)[0]
    dets = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if conf < 0.30:
            continue
        raw = yolo_model.names[cls]
        label = YOLO_REMAP.get(raw, raw)
        dets.append((x1, y1, x2, y2, conf, label, (0, 220, 90)))
    return dets


def run_owl(img):
    if not OWL_AVAILABLE or owl_processor is None:
        return []
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        inputs = owl_processor(text=[OWL_PROMPTS], images=rgb, return_tensors="pt")
        with torch.no_grad():
            outputs = owl_model_obj(**inputs)
        target_sizes = torch.tensor([rgb.shape[:2]])
        res = owl_model_obj.post_process_object_detection(
            outputs, threshold=0.15, target_sizes=target_sizes)[0]
        dets = []
        for score, label_idx, box in zip(res["scores"], res["labels"], res["boxes"]):
            x1, y1, x2, y2 = map(int, box.tolist())
            li = int(label_idx)
            if li >= len(OWL_PROMPTS):
                continue
            name = OWL_PROMPTS[li]
            dets.append((x1, y1, x2, y2, float(score), name, (200, 80, 255)))
        return dets
    except Exception as e:
        print("[OWL ERROR]", e)
        return []


def box_iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def deduplicate(dets, iou_thresh=0.60):
    dets = sorted(dets, key=lambda d: d[4], reverse=True)
    kept = []
    for d in dets:
        suppress = False
        for k in kept:
            iou = box_iou(d[:4], k[:4])
            if d[5] == k[5] and iou > 0.40:
                suppress = True; break
            if iou > 0.75:
                suppress = True; break
        if not suppress:
            kept.append(d)
    return kept


def draw_detections(img, dets):
    for (x1, y1, x2, y2, conf, label, color, *extra) in dets:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        if extra:
            dist = extra[0]
            text = f"{label} {conf:.0%} [{dist:.2f}m]"
        else:
            text = f"{label} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, text, (x1 + 3, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def get_frame_safe():
    try:
        return frame_reader.frame if frame_reader else None
    except:
        return None


def blur_score(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def get_fresh_frame(timeout=2.0):
    start = time.time()
    old = None
    try:
        old = frame_reader.frame.copy() if frame_reader.frame is not None else None
    except:
        pass
    while time.time() - start < timeout:
        try:
            frame = frame_reader.frame
            if frame is not None:
                if old is None or not np.array_equal(frame, old):
                    return frame.copy()
        except:
            pass
        time.sleep(0.02)
    return None


def flush_buffer(duration=0.5):
    end = time.time() + duration
    while time.time() < end:
        get_frame_safe()
        time.sleep(0.02)


def capture_best_frame(samples=3):
    best, best_score = None, -1
    for _ in range(samples):
        f = get_fresh_frame(timeout=1.5)
        if f is None:
            continue
        f = cv2.resize(f, (640, 480))
        s = blur_score(f)
        if s > best_score:
            best_score = s
            best = f.copy()
        time.sleep(0.05)
    return best


def warm_stream(count=3):
    for _ in range(count):
        get_fresh_frame(timeout=1.5)
        time.sleep(0.05)


def safe_drone_cmd(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        status["last_error"] = str(e)
        print("[DRONE ERROR]", e)
        return None


# ── Spatial map generation with risk coloring ──────────────────────────────────

def generate_spatial_map():
    map_img = np.zeros((800, 800, 3), dtype=np.uint8)

    # Range rings
    for r_meters in range(1, 6):
        r_pixels = int(r_meters * 70)
        cv2.circle(map_img, (400, 400), r_pixels, (50, 50, 50), 1)
        cv2.putText(map_img, f"{r_meters}m", (405, 400 - r_pixels + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)

    # Drone marker
    cv2.circle(map_img, (400, 400), 7, (0, 0, 255), -1)
    cv2.putText(map_img, "Drone", (410, 405),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

    # Draw legend in top-left corner
    legend_items = [
        ("CRITICAL", (0,   0,  220)),
        ("HIGH",     (0,  60,  255)),
        ("MEDIUM",   (0, 140,  255)),
        ("LOW",      (0, 220,  200)),
        ("MINIMAL",  (0, 200,   80)),
    ]
    lx, ly = 10, 10
    cv2.putText(map_img, "RISK LEVEL", (lx, ly + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    for i, (lbl, col) in enumerate(legend_items):
        y = ly + 30 + i * 20
        cv2.circle(map_img, (lx + 6, y), 5, col, -1)
        cv2.putText(map_img, lbl, (lx + 16, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    # Plot each detected object
    for item in spatial_map:
        px = int(400 + (item["x"] * 70))
        py = int(400 - (item["y"] * 70))
        if not (0 <= px < 800 and 0 <= py < 800):
            continue

        risk_score = item.get("risk_score", 0.25)
        risk_level = item.get("risk_level", "LOW")

        # Resolve dot color from risk level
        dot_color = (0, 200, 80)  # fallback green
        for threshold, level, color in RISK_LEVELS:
            if risk_score >= threshold:
                dot_color = color
                break

        # Dot size scales slightly with risk
        dot_radius = 5 + int(risk_score * 5)
        cv2.circle(map_img, (px, py), dot_radius, dot_color, -1)
        cv2.circle(map_img, (px, py), dot_radius + 1, (200, 200, 200), 1)  # thin outline

        # Label: object name + risk score
        tag = f"{item['label']} [{risk_level} {risk_score:.2f}]"
        cv2.putText(map_img, tag, (px + dot_radius + 3, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, dot_color, 1, cv2.LINE_AA)

    cv2.imwrite(os.path.join(DETECTED_DIR, "map.png"), map_img)


# ── Scan routine ───────────────────────────────────────────────────────────────

def do_scan():
    global status, spatial_map

    spatial_map.clear()
    for f in os.listdir(RAW_DIR):
        os.remove(os.path.join(RAW_DIR, f))
    for f in os.listdir(DETECTED_DIR):
        os.remove(os.path.join(DETECTED_DIR, f))

    STEPS = 8
    ROTATE_DEG = 45

    status.update(scanning=True, scan_phase="rotating",
                  scan_progress=0, scan_total=STEPS, frame_count=0, last_error="")

    captured = []

    print(f"\n[SCAN] Phase 1: rotating + capturing ({STEPS} positions)")

    for i in range(STEPS):
        angle = i * ROTATE_DEG
        print(f"[SCAN]  {i+1}/{STEPS}  angle={angle}°")

        safe_drone_cmd(drone.send_rc_control, 0, 0, 0, 0)
        time.sleep(0.5)
        flush_buffer(0.5)
        warm_stream(count=3)
        frame = capture_best_frame(samples=3)

        if frame is not None:
            path = os.path.join(RAW_DIR, f"frame_{i+1:03d}.jpg")
            cv2.imwrite(path, frame)
            captured.append((angle, frame, i + 1))
            print(f"[SCAN]  ✔ frame {i+1} saved")
        else:
            print(f"[SCAN]  ✗ frame {i+1} was None — skipped")

        status["scan_progress"] = i + 1
        status["frame_count"] = len(captured)

        if i < STEPS - 1:
            print(f"[SCAN]  ↻ rotating {ROTATE_DEG}°")
            safe_drone_cmd(drone.rotate_clockwise, ROTATE_DEG)
            time.sleep(0.5)
            flush_buffer(0.5)

    safe_drone_cmd(drone.send_rc_control, 0, 0, 0, 0)
    time.sleep(0.5)
    print(f"[SCAN] Phase 1 done — {len(captured)}/{STEPS} frames captured")

    print("[SCAN] Phase 2: landing")
    status["scan_phase"] = "landing"
    safe_drone_cmd(drone.land)
    status["airborne"] = False
    time.sleep(3)
    print("[SCAN] Drone landed")

    print(f"[SCAN] Phase 3: detecting objects in {len(captured)} frames")
    status.update(scan_phase="detecting", scan_progress=0,
                  scan_total=len(captured), frame_count=0)

    focal_length = 455.3

    for idx, (angle, frame, f_num) in enumerate(captured):
        print(f"[SCAN]  detecting {idx+1}/{len(captured)}  ({angle}°)")

        img = frame.copy()
        yolo_dets = run_yolo(img)
        owl_dets = run_owl(img)
        all_dets = deduplicate(yolo_dets + owl_dets, iou_thresh=0.60)

        mapped_dets = []

        for (x1, y1, x2, y2, conf, label, color) in all_dets:
            box_width = max(1, x2 - x1)
            real_width = OBJECT_WIDTHS.get(label, 0.35)
            distance = (real_width * focal_length) / box_width

            box_cx = (x1 + x2) / 2.0
            angle_offset_rad = math.atan((box_cx - 320.0) / focal_length)
            total_angle_rad = math.radians(angle) + angle_offset_rad

            x_coord = distance * math.sin(total_angle_rad)
            y_coord = distance * math.cos(total_angle_rad)

            # ── Risk assessment ──────────────────────────────────────────────
            risk_score, risk_level, risk_color = calculate_risk(label, distance)

            spatial_map.append({
                "label":      label,
                "distance":   round(distance, 2),
                "angle":      round(math.degrees(total_angle_rad) % 360, 1),
                "x":          round(x_coord, 2),
                "y":          round(y_coord, 2),
                "risk_score": risk_score,
                "risk_level": risk_level,
            })

            # Use risk color for bounding box overlay instead of model color
            mapped_dets.append((x1, y1, x2, y2, conf, label, risk_color, distance))

        img = draw_detections(img, mapped_dets)
        cv2.putText(img, f"{angle}° — {len(mapped_dets)} object(s)",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 220, 0), 2, cv2.LINE_AA)

        out = os.path.join(DETECTED_DIR, f"detected_{f_num:03d}.jpg")
        cv2.imwrite(out, img)

        status["scan_progress"] = idx + 1
        status["frame_count"] = idx + 1
        print(f"[SCAN]  ✔ {len(mapped_dets)} objects at {angle}°")

    generate_spatial_map()
    status.update(scanning=False, scan_phase="")
    print("[SCAN] ██ COMPLETE ██\n")


# ─────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/raw_frames/<path:filename>")
def serve_raw(filename):
    return send_from_directory(RAW_DIR, filename)


@app.route("/detected_frames/<path:filename>")
def serve_detected(filename):
    return send_from_directory(DETECTED_DIR, filename)


@app.route("/api/status")
def api_status():
    if drone and status["connected"]:
        try:
            status["battery"] = drone.get_battery()
        except:
            pass
    full_status = status.copy()
    full_status["flying"] = status["airborne"]
    full_status["surveying"] = status["scanning"]
    return jsonify(full_status)


@app.route("/api/map")
def api_map():
    return jsonify(spatial_map)


@app.route("/api/connect", methods=["POST"])
def api_connect():
    global drone, frame_reader
    try:
        print("[CONNECT] Initialising Tello...")
        drone = Tello()
        drone.connect()
        try:
            batt = drone.get_battery()
        except:
            batt = -1
        try:
            drone.streamoff()
        except:
            pass
        time.sleep(0.5)

        drone.streamon()
        try:
            drone.set_video_bitrate(drone.BITRATE_1MBPS)
        except:
            pass

        time.sleep(1.5)
        frame_reader = drone.get_frame_read()
        flush_buffer(1.0)
        status.update(connected=True, battery=batt, last_error="")
        print(f"[CONNECT] OK  battery={batt}%")
        return jsonify({"ok": True, "battery": batt})
    except Exception as e:
        import traceback; traceback.print_exc()
        status["last_error"] = str(e)
        return jsonify({"ok": False, "error": str(e), "msg": str(e)}), 500


@app.route("/api/takeoff", methods=["POST"])
def api_takeoff():
    if not drone:
        return jsonify({"ok": False, "error": "Not connected", "msg": "Not connected"}), 400
    safe_drone_cmd(drone.takeoff)
    time.sleep(2)
    status["airborne"] = True
    return jsonify({"ok": True})


@app.route("/api/land", methods=["POST"])
def api_land():
    if not drone:
        return jsonify({"ok": False, "error": "Not connected", "msg": "Not connected"}), 400
    safe_drone_cmd(drone.land)
    status["airborne"] = False
    return jsonify({"ok": True})


@app.route("/api/emergency", methods=["POST"])
def api_emergency():
    if drone:
        try:
            drone.emergency()
        except:
            pass
    status["airborne"] = False
    return jsonify({"ok": True})


@app.route("/api/scan", methods=["POST"])
def api_scan():
    if not drone or not status["connected"]:
        return jsonify({"ok": False, "error": "Not connected", "msg": "Not connected"}), 400
    if not status["airborne"]:
        return jsonify({"ok": False, "error": "Drone not airborne", "msg": "Drone not airborne"}), 400
    if status["scanning"]:
        return jsonify({"ok": False, "error": "Scan already running", "msg": "Scan already running"}), 400
    threading.Thread(target=do_scan, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/frames")
def api_frames():
    raw = sorted(os.listdir(RAW_DIR))
    detected = sorted(os.listdir(DETECTED_DIR))
    return jsonify({
        "raw": raw,
        "detected": detected,
        "total_raw": len(raw),
        "total_det": len(detected)
    })


@app.route("/api/shutdown", methods=["POST"])
def shutdown():
    if drone:
        for fn in [lambda: drone.send_rc_control(0, 0, 0, 0),
                   drone.land, drone.streamoff]:
            try:
                fn()
            except:
                pass
    status.update(airborne=False, connected=False, scanning=False)
    return jsonify({"ok": True})


if __name__ == "__main__":
    print("\n" + "=" * 44)
    print("    VOID DRONE  |  AI SCANNER  |  v3.3-Risk")
    print("    YOLOv8m-seg  +  OWL-ViT")
    print("    Risk assessment on spatial map")
    print("=" * 44 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)