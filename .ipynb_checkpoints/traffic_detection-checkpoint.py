import cv2
import time
import torch
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# ─────────────────────────────────────────────
#  غير المسارين دول بس
# ─────────────────────────────────────────────

VIDEO_PATH = r"C:\Users\User\Downloads\traffic4class_project\traffic4class_project\14025986_3840_2160_29fps.mp4"

# ضع هنا مسار ملف best.pt بتاعك
# مثال: r"C:\Users\User\traffic_detection_4class\config_B_yolov8s\weights\best.pt"
MODEL_PATH = r"ضع_مسار_best.pt_هنا"

# ─────────────────────────────────────────────

CLASS_NAMES = ['truck', 'green light', 'stop sign', 'speed limit 50']

# BGR colors
COLORS = [
    (60,  76,  231),   # truck        — red
    (113, 204,  46),   # green light  — green
    ( 18, 156, 243),   # stop sign    — orange
    (219, 152,  52),   # speed lim 50 — blue
]

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device : {DEVICE}')

# ── Load model ────────────────────────────────
model = YOLO(MODEL_PATH)
print('Model loaded.')

# ── Open video ────────────────────────────────
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f'ERROR: cannot open video:\n{VIDEO_PATH}')
    exit()

WINDOW = 'Traffic Detection  |  Q = quit  |  SPACE = pause'
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW, 1280, 720)

# Confidence trackbar (0-100 → 0.0-1.0)
def nothing(x): pass
cv2.createTrackbar('Confidence %', WINDOW, 30, 100, nothing)

prev_time = time.time()
paused    = False

print('Press  Q  to quit,  SPACE  to pause/resume.')

while True:
    key = cv2.waitKey(1) & 0xFF

    # ── Keyboard ──────────────────────────────
    if key == ord('q'):
        print('Quit.')
        break
    if key == ord(' '):
        paused = not paused

    if paused:
        cv2.putText(
            frame if 'frame' in dir() else np.zeros((540, 960, 3), dtype=np.uint8),
            'PAUSED — press SPACE to resume',
            (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3
        )
        cv2.imshow(WINDOW, frame if 'frame' in dir() else np.zeros((540, 960, 3), dtype=np.uint8))
        continue

    # ── Read frame ────────────────────────────
    ok, frame = cap.read()
    if not ok:
        print('End of video.')
        break

    frame = cv2.resize(frame, (960, 540))

    conf_thresh = cv2.getTrackbarPos('Confidence %', WINDOW) / 100.0
    if conf_thresh < 0.05:
        conf_thresh = 0.05          # minimum to avoid noise

    # ── Inference ─────────────────────────────
    results    = model.predict(source=frame, conf=conf_thresh,
                               device=DEVICE, verbose=False)
    detections = results[0].boxes

    # ── Draw detections ───────────────────────
    if detections is not None:
        for det in detections:
            x1, y1, x2, y2 = map(int, det.xyxy[0])
            cls_id = int(det.cls[0])
            conf   = float(det.conf[0])

            if cls_id >= len(CLASS_NAMES):
                continue

            color = COLORS[cls_id]
            label = f'{CLASS_NAMES[cls_id]}  {conf:.0%}'

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 8, y1), color, -1)

            # Label text
            cv2.putText(frame, label, (x1 + 4, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # ── FPS ───────────────────────────────────
    now       = time.time()
    elapsed   = now - prev_time
    fps       = 1 / elapsed if elapsed > 0 else 0
    prev_time = now

    cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f'Conf: {conf_thresh:.0%}', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f'Device: {DEVICE}', (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

    cv2.imshow(WINDOW, frame)

cap.release()
cv2.destroyAllWindows()
print('Done.')
