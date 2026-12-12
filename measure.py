"""Measurements from landmarks. Every point is a tuple (x, y) or (x, y, z)."""
import math

FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
           "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}

RIGHT_EYE = (33, 160, 158, 133, 153, 144)      # face points used for the eye aspect ratio
LEFT_EYE = (362, 385, 387, 263, 373, 380)


def dist(a, b):
    """Straight-line distance between two points."""
    return math.dist(a, b)


def angle(a, b, c):
    """Angle in degrees AT point b, between the lines b->a and b->c. 180 = straight, 90 = bent."""
    v1 = [p - q for p, q in zip(a, b)]
    v2 = [p - q for p, q in zip(c, b)]
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = max(-1.0, min(1.0, sum(p * q for p, q in zip(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos))


# ---------- HAND (21 points) ----------
def hand_to_cm(world_landmarks):
    """Hand 'world' landmarks are in metres. Multiply by 100 to get centimetres."""
    return [(p.x * 100, p.y * 100, p.z * 100) for p in world_landmarks]


def finger_length(hand, name):
    """Length of one finger = sum of its 3 bone segments (base -> tip)."""
    idx = FINGERS[name]
    return sum(dist(hand[i], hand[j]) for i, j in zip(idx, idx[1:]))


def finger_bend(hand, name):
    """Bend angle at the middle joint. About 180 = straight finger, smaller = bent."""
    idx = FINGERS[name]
    return angle(hand[idx[0]], hand[idx[1]], hand[idx[2]])


def finger_is_up(hand, name):
    """A finger is 'up' if its tip is farther from the wrist than its middle joint."""
    idx = FINGERS[name]
    if name == "thumb":                                  # thumb moves sideways: compare with the pinky base
        return dist(hand[idx[3]], hand[17]) > dist(hand[idx[2]], hand[17])
    return dist(hand[idx[3]], hand[0]) > dist(hand[idx[1]], hand[0])


def hand_measurements(hand):
    """Dictionary with the main hand measurements. hand = list of 21 points (cm)."""
    m = {f"{n}_length": finger_length(hand, n) for n in FINGERS}
    m["palm_width"] = dist(hand[5], hand[17])            # index base -> pinky base
    m["palm_length"] = dist(hand[0], hand[9])            # wrist -> middle finger base
    m["index_ring_ratio"] = m["index_length"] / m["ring_length"]    # ratio: no units, more stable than cm
    m["fingers_up"] = sum(finger_is_up(hand, n) for n in FINGERS)
    return m


# ---------- FACE (478 points, use PIXEL points) ----------
def eye_aspect_ratio(face, idx):
    """Small number = eye closed. Used for blink and drowsiness detection."""
    p1, p2, p3, p4, p5, p6 = (face[i] for i in idx)
    return (dist(p2, p6) + dist(p3, p5)) / (2.0 * dist(p1, p4))


def mouth_open_ratio(face):
    """Mouth opening (inner lips 13-14) divided by mouth width (corners 61-291)."""
    return dist(face[13], face[14]) / dist(face[61], face[291])


# ---------- BODY (33 points, use PIXEL points) ----------
def elbow_angle(pose, side="left"):
    s, e, w = (11, 13, 15) if side == "left" else (12, 14, 16)
    return angle(pose[s], pose[e], pose[w])


def shoulder_width(pose):
    return dist(pose[11], pose[12])