# drawing.py - draws face, body, hands and objects on the video frame
import cv2
import numpy as np
from collections import deque
from mediapipe.tasks.python import vision
import measure
import config

HAND_LINES = vision.HandLandmarksConnections.HAND_CONNECTIONS
POSE_LINES = vision.PoseLandmarksConnections.POSE_LANDMARKS
FACE_LINES = vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS

FINGERTIPS = (4, 8, 12, 16, 20)

_history = {}   # last 30 measurements for each hand / face / body


# ---------------------------------------------------------------- drawing
def to_pixels(points, frame):
    """Landmarks are 0-1. Change them to pixel positions."""
    h, w = frame.shape[:2]
    return [(int(p.x * w), int(p.y * h)) for p in points]


def draw_lines(frame, pts, connections, color, thickness=1):
    for c in connections:
        if c.start < len(pts) and c.end < len(pts):
            cv2.line(frame, pts[c.start], pts[c.end], color, thickness)


def draw_hand(frame, landmarks, label=""):
    pts = to_pixels(landmarks, frame)
    draw_lines(frame, pts, HAND_LINES, (255, 255, 255), 2)
    for i, p in enumerate(pts):
        if i in FINGERTIPS:
            cv2.circle(frame, p, 6, (0, 0, 255), -1)      # red fingertips
        else:
            cv2.circle(frame, p, 4, (0, 255, 0), -1)      # green points
    if label:
        cv2.putText(frame, label, (pts[0][0], pts[0][1] + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


def draw_hands(frame, hand_result):
    if hand_result is None:
        return
    for n, landmarks in enumerate(hand_result.hand_landmarks):
        label = ""
        if n < len(hand_result.handedness) and hand_result.handedness[n]:
            label = hand_result.handedness[n][0].category_name
        draw_hand(frame, landmarks, label)


def draw_pose(frame, holistic):
    if holistic is None or not holistic.pose_landmarks:
        return
    pts = to_pixels(holistic.pose_landmarks, frame)
    draw_lines(frame, pts, POSE_LINES, (0, 165, 255), 2)   # orange
    for p in pts:
        cv2.circle(frame, p, 3, (0, 165, 255), -1)


def draw_face(frame, holistic):
    if holistic is None or not holistic.face_landmarks:
        return
    pts = to_pixels(holistic.face_landmarks, frame)
    draw_lines(frame, pts, FACE_LINES, (0, 255, 255), 1)   # yellow
    for p in pts:
        cv2.circle(frame, p, 1, (255, 255, 255), -1)       # small white dots


def draw_objects(frame, objects):
    if not objects:
        return
    for d in objects:
        box = d.bounding_box
        x, y = int(box.origin_x), int(box.origin_y)
        w, h = int(box.width), int(box.height)
        cat = d.categories[0]
        text = f"{cat.category_name} {cat.score:.2f}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)   # blue box
        cv2.putText(frame, text, (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)


# ------------------------------------------------------------ smoothing
def _flat_values(data, prefix=""):
    """Turn the results into a simple dictionary: name -> value."""
    out = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}{key}"
            if isinstance(value, dict):
                out.update(_flat_values(value, name + " "))
            else:
                out[name] = value
    return out


def _smooth(key, flat):
    """Average the decimal numbers over the last 30 frames."""
    hist = _history.setdefault(key, deque(maxlen=30))
    hist.append(flat)
    result = {}
    for name, value in flat.items():
        if isinstance(value, float):
            values = [h[name] for h in hist
                      if isinstance(h.get(name), float)]
            result[name] = sum(values) / len(values)
        else:
            result[name] = value        # fingers_up etc. stay as they are
    return result


def _draw_panel(frame, lines, x, y_top, box_w=340, font_size=0.7, gap=30):
    """Dark box with white text."""
    box_h = gap * len(lines) + 15
    overlay = frame.copy()
    cv2.rectangle(overlay, (x - 5, y_top), (x + box_w, y_top + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    y = y_top + 30
    for line in lines:
        cv2.putText(frame, line, (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_size, (255, 255, 255), 2)
        y += gap


# ------------------------------------------------------- hand numbers
def draw_measurements(frame, hand_result):
    """Hand measurements (in cm) on the right side of the window."""
    if hand_result is None or not hand_result.hand_world_landmarks:
        for key in [k for k in _history if k not in ("face", "body")]:
            del _history[key]           # no hand: forget old hand numbers
        return

    box_w = 340
    x_start = frame.shape[1] - box_w - 10      # start on the right side

    for n, world in enumerate(hand_result.hand_world_landmarks):
        points_cm = [(p.x * 100 * config.HAND_SCALE,
                      p.y * 100 * config.HAND_SCALE,
                      p.z * 100 * config.HAND_SCALE) for p in world]
        data = measure.hand_measurements(points_cm)

        label = ""
        if n < len(hand_result.handedness) and hand_result.handedness[n]:
            label = hand_result.handedness[n][0].category_name

        smooth = _smooth(f"{n}-{label}", _flat_values(data))
        lines = [f"{label} hand (cm)"]
        for name, value in smooth.items():
            if isinstance(value, float):
                lines.append(f"{name}: {value:.1f}")
            else:
                lines.append(f"{name}: {value}")

        _draw_panel(frame, lines, x_start, 60, box_w)
        x_start -= box_w + 10           # second hand goes further left
        

# ------------------------------------------------ face and body numbers
def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _eye_ratio(pts, ids):
    """Eye open ratio. Big = open eye, small = closed eye."""
    p1, p2, p3, p4, p5, p6 = [pts[i] for i in ids]
    return (_dist(p2, p6) + _dist(p3, p5)) / (2 * _dist(p1, p4) + 1e-6)


def _angle_3d(a, b, c):
    """Angle at point b, in degrees."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    v1, v2 = a - b, c - b
    cos_value = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_value, -1, 1))))


def _face_values(holistic, frame):
    pts = to_pixels(holistic.face_landmarks, frame)
    return {
        "right eye ratio": _eye_ratio(pts, (33, 160, 158, 133, 153, 144)),
        "left eye ratio": _eye_ratio(pts, (362, 385, 387, 263, 373, 380)),
        "mouth open ratio": _dist(pts[13], pts[14]) / (_dist(pts[61], pts[291]) + 1e-6),
    }


def _body_values(holistic):
    world = holistic.pose_world_landmarks          # metres -> change to cm
    if not world or len(world) < 33:
        return {}
    p = [(q.x * 100 * config.BODY_SCALE,
          q.y * 100 * config.BODY_SCALE,
          q.z * 100 * config.BODY_SCALE) for q in world]
    return {
        "left elbow angle (deg)": _angle_3d(p[11], p[13], p[15]),
        "right elbow angle (deg)": _angle_3d(p[12], p[14], p[16]),
        "shoulder width (cm)": float(np.linalg.norm(np.array(p[11]) - np.array(p[12]))),
    }


def draw_face_body_measurements(frame, holistic, show):
    """Face and body numbers, in a box at the bottom-right of the window."""
    lines = []

    if holistic is not None and show["face"] and holistic.face_landmarks:
        raw = _face_values(holistic, frame)
        smooth = _smooth("face", raw)
        eyes_closed = (raw["right eye ratio"] + raw["left eye ratio"]) / 2 < config.EYE_CLOSED_LIMIT
        lines.append("Face")
        lines.append(f"eyes: {'closed' if eyes_closed else 'open'}")
        for name, value in smooth.items():
            lines.append(f"{name}: {value:.2f}")
    else:
        _history.pop("face", None)

    body_raw = _body_values(holistic) if (holistic is not None and show["pose"]) else {}
    if body_raw:
        smooth = _smooth("body", body_raw)
        lines.append("Body")
        for name, value in smooth.items():
            lines.append(f"{name}: {value:.1f}")
    else:
        _history.pop("body", None)

    if lines:
        box_h = 30 * len(lines) + 15
        x = frame.shape[1] - 340 - 10
        y_top = frame.shape[0] - box_h - 10
        _draw_panel(frame, lines, x, y_top)


# ------------------------------------------------------------ main call
def draw_everything(frame, holistic, hand_result, objects, show):
    """show = the switches from keys 1-4."""
    if show["face"]:
        draw_face(frame, holistic)
    if show["pose"]:
        draw_pose(frame, holistic)
    if show["hands"]:
        draw_hands(frame, hand_result)
        draw_measurements(frame, hand_result)
    if show["objects"]:
        draw_objects(frame, objects)
    draw_face_body_measurements(frame, holistic, show)