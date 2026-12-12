"""Settings in one place. Change values here, not in the other files."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

HOLISTIC_MODEL = MODELS_DIR / "holistic_landmarker.task"
OBJECT_MODEL = MODELS_DIR / "efficientdet_lite0_float16.tflite"
HAND_MODEL = MODELS_DIR / "hand_landmarker.task"

HOLISTIC_URL = "https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task"
OBJECT_URL = ("https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0"
              "/resolve/main/efficientdet_lite0_float16.tflite")
HAND_URL = ("https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full"
            "/resolve/main/hand_landmarker.task")

CAMERA_INDEX = 1             # 0 = iPhone in your case; try 1, then 2, for the Mac camera
HAND_SCALE = 1.0          # change after you compare with a ruler
BODY_SCALE = 1.0          # same, for shoulder width
EYE_CLOSED_LIMIT = 0.2    # eye ratio below this = closed
OBJECT_EVERY_N_FRAMES = 3    # run the object detector every 3rd frame (faster)
OBJECT_MIN_SCORE = 0.4       # ignore objects below this confidence
OBJECT_MAX_RESULTS = 10      # show at most this many objects