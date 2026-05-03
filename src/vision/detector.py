"""
Vision layer for K9 Sentinel.
Clean wrapper around the custom YOLO dog-pose model.
"""
from ultralytics import YOLO
import numpy as np
from typing import Any, Optional


class YoloPoseDetector:
    """Wrapper for the custom-trained dog-pose YOLO model."""

    def __init__(self, model_path: str = "best.pt", conf_threshold: float = 0.35):
        print(f"Loading custom dog-pose model from {model_path}...")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        print("✅ YOLO dog-pose model loaded successfully.")

    def detect(self, frame: np.ndarray) -> Optional[Any]:
        """Run inference and return the first result (or None)."""
        if frame is None:
            return None
            
        results = self.model(
            frame,
            imgsz=640,
            verbose=False,
            conf=self.conf_threshold
        )
        return results[0] if results else None