# Finger Count: show your hand; press Q or Escape to quit.
import math
from collections import Counter, deque
import cv2
import mediapipe as mp

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
def angle(a, b, c):
    u = (a[0] - b[0], a[1] - b[1])
    v = (c[0] - b[0], c[1] - b[1])
    denom = math.hypot(*u) * math.hypot(*v)
    if denom == 0:
        return 0.0
    cosine = (u[0] * v[0] + u[1] * v[1]) / denom
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))

def count_fingers(points):
    wrist = points[0]
    palm = distance(wrist, points[9])
    count = 0
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        straight = angle(points[mcp], points[pip], points[dip]) > 150
        away = distance(points[tip], wrist) > distance(points[pip], wrist) + 0.08 * palm
        count += int(straight and away)
    thumb_straight = angle(points[2], points[3], points[4]) > 145
    thumb_out = distance(points[4], points[17]) > distance(points[3], points[17]) + 0.2 * palm
    return count + int(thumb_straight and thumb_out)

from pathlib import Path
import time
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

EDGES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20))

def main():
    model = Path(__file__).with_name("hand_landmarker.task")
    if not model.exists():
        print("Missing hand_landmarker.task in the project folder.")
        return
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    hands = vision.HandLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the camera. Check camera access and try again.")
        hands.close()
        return
    history = deque(maxlen=5)
    last_timestamp = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame unavailable.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
            last_timestamp = timestamp
            result = hands.detect_for_video(image, timestamp)
            height, width = frame.shape[:2]
            total = 0
            if result.hand_landmarks:
                for hand in result.hand_landmarks:
                    points = [(lm.x * width, lm.y * height) for lm in hand]
                    total += count_fingers(points)
                    pixels = [(int(x), int(y)) for x, y in points]
                    for a, b in EDGES:
                        cv2.line(frame, pixels[a], pixels[b], (80, 230, 180), 2)
                    for point in pixels:
                        cv2.circle(frame, point, 4, (255, 255, 255), -1)
                history.append(total)
                count = Counter(history).most_common(1)[0][0]
                label = f"Fingers: {count}"
            else:
                history.clear()
                label = "Show your hand"
            cv2.rectangle(frame, (10, 10), (350, 65), (35, 35, 35), -1)
            cv2.putText(frame, label, (22, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (80, 230, 180), 2)
            cv2.putText(frame, "Q / Esc to quit", (15, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Finger Count", frame)
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    