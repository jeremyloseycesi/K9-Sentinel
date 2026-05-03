"""
Concrete camera implementation using OpenCV.
"""
import cv2
import numpy as np
from src.hardware.interfaces import CameraInterface


class OpenCVCamera(CameraInterface):
    """OpenCV camera wrapper."""

    def __init__(self, camera_index: int = 1, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        print(f"📹 Camera opened on index {camera_index}")

    def read_frame(self) -> tuple[bool, np.ndarray]:
        """Return (success, frame)"""
        return self.cap.read()

    def release(self):
        if self.cap:
            self.cap.release()