cat > README.md <<'EOF'
# Face, Body and Hand Detection

Real-time face, body, hand and object detection from a webcam, with live measurements.
Built with Python, OpenCV and MediaPipe. Made for learning computer vision (Master 2 OIVM, UPEC).

## What it does
- Face: 478 landmarks (mesh, eyes, lips, iris)
- Body: 33 pose landmarks
- Hands: 21 landmarks per hand, with Left/Right label
- Objects: 80 everyday classes (EfficientDet-Lite0, COCO)
- Live measurements on the video window:
  - Hand: finger lengths, palm width and length, index/ring ratio, fingers up (cm, averaged over 30 frames)
  - Face: eye open/closed ratio, mouth open ratio
  - Body: elbow angles, shoulder width

## Keys
| Key | Action |
|---|---|
| 1 | face on/off |
| 2 | body on/off |
| 3 | hands and hand measurements on/off |
| 4 | objects on/off |
| q | quit |

## Project structure
```
main.py        camera loop and keys
config.py      paths, model links, camera index, calibration numbers
camera.py      opens the camera
detectors.py   loads the MediaPipe models and runs them
drawing.py     draws points, lines, boxes and measurement panels
measure.py     distances, angles, finger lengths, ratios
```

## Install
```bash
pip install mediapipe numpy
mkdir models
curl -L -o models/holistic_landmarker.task https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task
curl -L -o models/hand_landmarker.task https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task
curl -L -o models/efficientdet_lite0_float16.tflite https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/resolve/main/efficientdet_lite0_float16.tflite
```

## Run
```bash
python main.py
```
On a Mac, an iPhone can open as camera 0 (Continuity Camera). If you see the phone,
change `CAMERA_INDEX` in `config.py` (try 1 or 2).

## Calibration
The cm values are estimates from the model. To fit them to your own hand, measure the
width across your knuckles with a ruler, compare it with `palm_width` on the screen,
and set `HAND_SCALE = ruler / screen` in `config.py`.

## Limits
- Measurements are estimates, not ruler-exact. Best with an open, flat hand, fully in the picture.
- A 2D webcam has no depth, and there is no liveness check. It is not safe for security use.
- Holistic did not find a hand alone in view, so a separate hand model is used as well.

## Notes
Models are downloaded separately and have their own licences. No images or video are saved.

## License
MIT. See `LICENSE`.

## Author
Mohammad Rakibul Hasan, Master 2 OIVM, UPEC.
EOF