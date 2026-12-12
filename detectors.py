"""The three models: Holistic (face + body), Hand landmarker (hands), Object detector."""
import cv2
import mediapipe as mp

import config

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode


class EverythingDetector:
    def __init__(self):
        self.holistic = mp.tasks.vision.HolisticLandmarker.create_from_options(
            mp.tasks.vision.HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(config.HOLISTIC_MODEL)),
                running_mode=RunningMode.VIDEO,
            )
        )
        self.hands = mp.tasks.vision.HandLandmarker.create_from_options(    # finds hands on its own
            mp.tasks.vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(config.HAND_MODEL)),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
            )
        )
        self.objects = mp.tasks.vision.ObjectDetector.create_from_options(
            mp.tasks.vision.ObjectDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(config.OBJECT_MODEL)),
                running_mode=RunningMode.VIDEO,
                max_results=config.OBJECT_MAX_RESULTS,
                score_threshold=config.OBJECT_MIN_SCORE,
            )
        )
        self.last_objects = []          # remember the last objects, so we can skip frames

    def detect(self, frame_bgr, timestamp_ms, frame_number):
        """Return (holistic_result, hand_result, list_of_object_detections) for one frame."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)             # OpenCV is BGR, MediaPipe wants RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        holistic_result = self.holistic.detect_for_video(mp_image, timestamp_ms)
        hand_result = self.hands.detect_for_video(mp_image, timestamp_ms)

        if frame_number % config.OBJECT_EVERY_N_FRAMES == 0:        # only every Nth frame
            self.last_objects = self.objects.detect_for_video(mp_image, timestamp_ms).detections
        return holistic_result, hand_result, self.last_objects

    def close(self):
        self.holistic.close()
        self.hands.close()
        self.objects.close()