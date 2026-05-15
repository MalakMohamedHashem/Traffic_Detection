"""
realtime_detection.py
=====================
Real-time traffic detection using a trained YOLOv8 model (4 classes).

Classes detected:
    0 — truck
    1 — green light
    2 — stop sign
    3 — speed limit 50

Features:
  - Webcam OR video file input via OpenCV VideoCapture
  - Per-frame bounding boxes, class labels, confidence scores
  - Live FPS counter on each frame
  - Confidence threshold trackbar (OpenCV slider)
  - Visual + audible alert when a STOP SIGN is detected

Usage:
    # Webcam (default)
    python realtime_detection.py

    # Video file
    python realtime_detection.py --source path/to/video.mp4

    # Custom weights
    python realtime_detection.py --weights path/to/best.pt
"""

import cv2
import time
import argparse
import threading
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed.")
    print("       Run: pip install ultralytics")
    exit(1)

# ── 4-Class Config ─────────────────────────────────────────────────────────────
CLASS_NAMES = [
    'truck',           # 0
    'green light',     # 1
    'stop sign',       # 2
    'speed limit 50',  # 3
]

# BGR color per class
PALETTE_BGR = [
    ( 60,  76, 231),  # truck          — red/blue
    ( 46, 204, 113),  # green light    — green
    ( 18, 156, 243),  # stop sign      — orange
    (219, 152,  52),  # speed limit 50 — blue
]

# Classes that trigger the alert overlay
ALERT_CLASSES = {'stop sign'}
ALERT_COLOR   = (0, 0, 255)   # BGR red


# ── Beep (non-blocking) ────────────────────────────────────────────────────────
def beep_alert():
    def _beep():
        try:
            import winsound
            winsound.Beep(1000, 300)
        except ImportError:
            try:
                import os
                os.system('play -nq -t alsa synth 0.3 sine 1000 2>/dev/null')
            except Exception:
                print('\a', end='', flush=True)
    threading.Thread(target=_beep, daemon=True).start()


# ── Args ────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description='4-Class Traffic Detector')
    parser.add_argument('--source',  type=str, default='0',
                        help='Video source: 0=webcam, or path to video file')
    parser.add_argument('--weights', type=str,
                        default='traffic_detection_4class/config_B_small_4cls/weights/best.pt',
                        help='Path to trained YOLOv8 weights (.pt)')
    parser.add_argument('--imgsz',  type=int,   default=640)
    parser.add_argument('--iou',    type=float, default=0.45)
    parser.add_argument('--device', type=str,   default='0',
                        help='Device: "0" for GPU 0, "cpu" for CPU')
    return parser.parse_args()


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # ── Load model ──────────────────────────────────────────────────────────────
    weights_path = Path(args.weights)
    if not weights_path.exists():
        # Try nano fallback
        fallback = Path('traffic_detection_4class/config_A_nano_4cls/weights/best.pt')
        if fallback.exists():
            print(f'WARNING: {weights_path} not found — using fallback: {fallback}')
            weights_path = fallback
        else:
            print(f'ERROR: No weights found at {weights_path}')
            print('Train the model first by running NoteBook.ipynb (Steps 6-7).')
            return

    print(f'Loading model : {weights_path}')
    model = YOLO(str(weights_path))

    # Verify it has exactly 4 classes
    if len(model.names) != 4:
        print(f'WARNING: Model has {len(model.names)} classes, expected 4.')
        print(f'  Model classes: {model.names}')
    else:
        print(f'Model loaded  : 4 classes → {list(model.names.values())}')

    # ── Open source ─────────────────────────────────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f'ERROR: Cannot open source: {args.source}')
        return

    # ── Window + trackbar ────────────────────────────────────────────────────────
    WIN = '4-Class Traffic Detector  |  Q = quit'
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 1280, 720)
    CONF_INIT = 35
    cv2.createTrackbar('Confidence %', WIN, CONF_INIT, 95, lambda x: None)

    # ── State ────────────────────────────────────────────────────────────────────
    fps_history    = []
    alert_frames   = 0
    last_beep_time = 0
    BEEP_COOLDOWN  = 3.0

    # Class hit counters (for on-screen stats)
    hit_counts = {name: 0 for name in CLASS_NAMES}

    print('\nDetector running. Press Q to quit.')

    while True:
        ret, frame = cap.read()
        if not ret:
            print('Stream ended or frame not available.')
            break

        conf_thresh = max(cv2.getTrackbarPos('Confidence %', WIN) / 100.0, 0.05)

        # ── Inference ─────────────────────────────────────────────────────────────
        t0 = time.time()
        results = model.predict(
            frame, conf=conf_thresh, iou=args.iou,
            imgsz=args.imgsz, device=args.device, verbose=False
        )
        t1 = time.time()

        fps_history.append(1.0 / max(t1 - t0, 1e-6))
        if len(fps_history) > 30:
            fps_history.pop(0)
        fps = sum(fps_history) / len(fps_history)

        # ── Draw detections ───────────────────────────────────────────────────────
        boxes        = results[0].boxes
        alert_active = False

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cls   = int(box.cls[0])
                conf  = float(box.conf[0])
                name  = CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else f'cls_{cls}'
                color = PALETTE_BGR[cls % len(PALETTE_BGR)]

                # Bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Label background + text
                label = f'{name}  {conf:.0%}'
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw + 6, y1), color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

                # Stat counter
                if name in hit_counts:
                    hit_counts[name] += 1

                if name in ALERT_CLASSES:
                    alert_active = True

        # ── Stop-sign alert ───────────────────────────────────────────────────────
        if alert_active:
            alert_frames = 20
            now = time.time()
            if now - last_beep_time > BEEP_COOLDOWN:
                beep_alert()
                last_beep_time = now

        if alert_frames > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], 60), ALERT_COLOR, -1)
            frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)
            cv2.putText(frame, '⚠  STOP SIGN DETECTED',
                        (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (255, 255, 255), 2, cv2.LINE_AA)
            alert_frames -= 1

        # ── Sidebar: per-class detection stats ────────────────────────────────────
        sidebar_x = frame.shape[1] - 220
        cv2.rectangle(frame, (sidebar_x - 8, 70), (frame.shape[1] - 4, 180),
                      (20, 20, 20), -1)
        for i, name in enumerate(CLASS_NAMES):
            color = PALETTE_BGR[i]
            cv2.putText(frame, f'{name}: {hit_counts[name]}',
                        (sidebar_x, 95 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        # ── HUD: FPS + detections ─────────────────────────────────────────────────
        n_det    = len(boxes) if boxes is not None else 0
        hud_text = f'FPS: {fps:.1f}  |  Det: {n_det}  |  Conf: {conf_thresh:.0%}  |  GPU'
        hud_y    = frame.shape[0] - 12
        cv2.putText(frame, hud_text, (10, hud_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

        cv2.imshow(WIN, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    print('\n=== Session Stats ===')
    for name, count in hit_counts.items():
        print(f'  {name:20s}: {count} detections')
    print('Detector stopped.')


if __name__ == '__main__':
    main()
