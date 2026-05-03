"""
Domain layer — Core business logic for K9 Sentinel.
Panting scoring and distress evaluation (the "sauce").
"""
import cv2
import numpy as np
from typing import Dict, Tuple, Any


class PantingScorer:
    """Scores canine distress using pose keypoints + tongue blob detection."""

    def __init__(self, hold_frames: int = 5, alpha: float = 0.20):
        self.hold_frames = hold_frames
        self.alpha = alpha
        
        # Internal state
        self.level = "NORMAL"
        self.score = 0.0
        self._pending_level = "NORMAL"
        self._pending_count = 0

    def update(self, frame: np.ndarray, yolo_result: Any, temp_c: float) -> Dict:
        """Main entry point — called every frame."""
        if yolo_result is None or yolo_result.keypoints is None:
            self._update_pending("NORMAL")
            return self._emit()

        # Core scoring (keypoints + color-based tongue detection)
        raw_score = self._calculate_raw_score(frame, yolo_result, temp_c)
        
        # EMA smoothing
        self.score = self.alpha * raw_score + (1 - self.alpha) * self.score
        
        # Map to state with hysteresis
        new_level = self._score_to_level(self.score)
        self._update_pending(new_level)
        
        return self._emit()

    def _calculate_raw_score(self, frame: np.ndarray, result: Any, temp_c: float) -> float:
        """Combine mouth openness, tongue blob, and temperature."""
        kpts = result.keypoints.xy[0]
        vis = result.keypoints.conf[0]

        # Use reliable nose (16) and chin (17) from StanfordExtra dataset
        if vis[16] < 0.5 or vis[17] < 0.5:
            return 0.0

        nose = kpts[16]
        chin = kpts[17]
        mouth_openness = abs(nose[1] - chin[1])

        # Simple tongue blob detection in mouth region
        tongue_score = self._detect_tongue_blob(frame, nose, chin)

        visual_score = (mouth_openness / 35.0) + (tongue_score * 6.0)
        temp_score = max(0.0, (temp_c - 39.0) * 2.5)

        return min(10.0, visual_score + temp_score)

    def _detect_tongue_blob(self, frame: np.ndarray, nose, chin) -> float:
        """Simple but effective pink/red tongue detection."""
        # TODO: Implement robust tongue blob detection using color (as we discussed)
        # For now return 0 — we'll improve this after you test a few frames
        return 0.0

    def _score_to_level(self, score: float) -> str:
        if score >= 7.5:
            return "CRITICAL"
        elif score >= 4.0:
            return "WARNING"
        else:
            return "NORMAL"

    def _update_pending(self, new_level: str):
        """Hysteresis logic — level must persist for N frames."""
        if new_level == self._pending_level:
            self._pending_count += 1
        else:
            self._pending_level = new_level
            self._pending_count = 1

        if self._pending_count >= self.hold_frames:
            self.level = self._pending_level

    def _emit(self) -> Dict:
        return {
            "level": self.level,
            "score": round(self.score, 1),
            "signals": {
                "panting": 0.0,   # will be filled in later
                "posture": 0.0,
                "head_droop": 0.0,
            }
        }