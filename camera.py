"""Open the Mac camera."""
import sys

import cv2

import config


def open_camera():
    cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        sys.exit(
            f"Cannot open camera {config.CAMERA_INDEX}.\n"
            "- Try another number in config.py (CAMERA_INDEX = 2)\n"
            "- macOS: allow Terminal / VS Code in System Settings > Privacy & Security > Camera"
        )
    return cap