"""Run this file:  /usr/local/bin/python3.11 main.py
Keys: 1 = face on/off, 2 = body on/off, 3 = hands on/off, 4 = objects on/off,
      m = print hand measurements, q = quit
"""
import sys
import time

import cv2

import config
from camera import open_camera
from detectors import EverythingDetector
from drawing import draw_everything
from measure import hand_to_cm, hand_measurements


def check_models():
    missing = [(p, u) for p, u in ((config.HOLISTIC_MODEL, config.HOLISTIC_URL),
                                   (config.HAND_MODEL, config.HAND_URL),
                                   (config.OBJECT_MODEL, config.OBJECT_URL)) if not p.exists()]
    if missing:
        print("Model file(s) missing. Run these commands, then start again:\n")
        print(f"  mkdir -p '{config.MODELS_DIR}'")
        for path, url in missing:
            print(f"  curl -L -o '{path}' {url}")
        sys.exit(1)


def print_hand_measurements(hand_result, frame):
    """Print measurements for every hand the model found."""
    h, w = frame.shape[:2]
    n_hands = len(hand_result.hand_landmarks)
    if n_hands == 0:
        print("The model found no hand. Show an open hand, fingers apart, in good light.")
        return
    for n in range(n_hands):
        side = hand_result.handedness[n][0].category_name                # "Left" or "Right"
        world = hand_result.hand_world_landmarks[n]                      # 21 points in metres
        if world:
            hand, unit = hand_to_cm(world), "cm"
        else:                                                            # fallback: pixels
            hand, unit = [(p.x * w, p.y * h) for p in hand_result.hand_landmarks[n]], "pixels"
        print(f"--- {side} hand ({unit}) ---")
        for name, value in hand_measurements(hand).items():
            print(f"{name}: {value:.2f}")


def main():
    check_models()
    cap = open_camera()
    detector = EverythingDetector()
    show = {"face": True, "pose": True, "hands": True, "objects": True}
    keys = {ord("1"): "face", ord("2"): "pose", ord("3"): "hands", ord("4"): "objects"}

    start = time.monotonic()
    frame_number = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No frame received")
                break

            timestamp_ms = int((time.monotonic() - start) * 1000)      # must keep increasing
            holistic, hand_result, objects = detector.detect(frame, timestamp_ms, frame_number)
            draw_everything(frame, holistic, hand_result, objects, show)
            frame_number += 1

            on = " ".join(f"{k}:{'on' if v else 'off'}" for k, v in show.items())
            cv2.putText(frame, f"{on}  (keys 1-4,, q = quit)", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.imshow("Everything detector", frame)

            key = cv2.waitKey(1) & 0xFF                                # read the key once per frame
            if key == ord("q"):
                break
            if key in keys:
                show[keys[key]] = not show[keys[key]]
            
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()