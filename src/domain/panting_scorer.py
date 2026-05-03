"""
Domain layer — K9 Sentinel distress scoring.
Logic ported from web_stream3.py DogHealthAnalyzer.
All thresholds configurable via config.yaml under `scoring:`.
"""
import cv2
import numpy as np
from typing import Any, Dict, Optional, Tuple

KPT_CONF_MIN = 0.25


class PantingScorer:
    """
    Three signals combined into a 0–100 composite score:
      panting    – largest pink/red blob in head bbox region (tongue extension)
      posture    – bbox aspect ratio; wide/flat = collapsed
      head_droop – topmost confident keypoint Y relative to bbox height

    Tight level thresholds (from web_stream3.py) so signals register quickly.
    All weights and thresholds live in config.yaml.
    """

    def __init__(self, hold_frames: int = 5, alpha: float = 0.20, scoring: dict = None):
        self.hold_frames = hold_frames
        self.alpha       = alpha

        s = scoring or {}
        self._w_panting  = s.get("w_panting",  45.0)
        self._w_head     = s.get("w_head",     30.0)
        self._w_posture  = s.get("w_posture",  25.0)

        lw  = s.get("level_watch",    10)
        lwa = s.get("level_warning",  15)
        lc  = s.get("level_critical", 27)
        self._levels = [(lw, "NORMAL"), (lwa, "WATCH"), (lc, "WARNING"), (101, "CRITICAL")]

        self._s: Dict[str, float] = {
            "score": 0.0, "panting": 0.0, "posture": 0.0, "head": 0.0
        }
        self.level          = "NORMAL"
        self._pending_level = "NORMAL"
        self._pending_count = 0

        self._tongue_tip: Optional[Tuple[int, int]]              = None
        self._tongue_search: Optional[Tuple[int, int, int, int]] = None
        self._tongue_ext: Optional[float]                        = None

    # ── Public ──────────────────────────────────────────────────────────────

    def update(self, frame: np.ndarray, yolo_result: Any, temp_c: float = 22.0) -> Dict:
        self._tongue_tip = self._tongue_search = self._tongue_ext = None

        if yolo_result is None or yolo_result.boxes is None or len(yolo_result.boxes) == 0:
            self._s = {k: v * 0.94 for k, v in self._s.items()}
            self._update_pending("NORMAL")
            return self._emit()

        idx = int(yolo_result.boxes.conf.argmax().item())
        x1, y1, x2, y2 = map(int, yolo_result.boxes.xyxy[idx].tolist())

        panting = self._tongue_blob(frame, x1, y1, x2, y2)
        head    = self._droop_topmost(yolo_result, idx, y1, y2)
        posture = self._posture(x1, y1, x2, y2)

        raw = panting * self._w_panting + head * self._w_head + posture * self._w_posture

        a = self.alpha
        self._s["score"]   = a * raw            + (1 - a) * self._s["score"]
        self._s["panting"] = a * panting * 100  + (1 - a) * self._s["panting"]
        self._s["posture"] = a * posture * 100  + (1 - a) * self._s["posture"]
        self._s["head"]    = a * head    * 100  + (1 - a) * self._s["head"]

        new_level = next((lv for thr, lv in self._levels if self._s["score"] < thr), "CRITICAL")
        self._update_pending(new_level)
        return self._emit()

    # ── Signal detectors ────────────────────────────────────────────────────

    def _tongue_blob(self, frame: np.ndarray, x1, y1, x2, y2) -> float:
        """Largest pink/red blob in top 55% of bbox. Returns 0–1."""
        bw, bh = x2 - x1, y2 - y1
        sx1 = max(0, x1 + int(bw * 0.10))
        sx2 = min(frame.shape[1], x2 - int(bw * 0.10))
        sy1 = max(0, y1)
        sy2 = min(frame.shape[0], y1 + int(bh * 0.55))
        self._tongue_search = (sx1, sy1, sx2, sy2)

        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0

        roi = frame[sy1:sy2, sx1:sx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = (
            cv2.inRange(hsv, np.array([  0,  60, 100]), np.array([ 16, 255, 255]))
          | cv2.inRange(hsv, np.array([155,  60, 100]), np.array([180, 255, 255]))
          | cv2.inRange(hsv, np.array([  0,  20, 160]), np.array([ 20,  90, 255]))
        )
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        if n < 2:
            return 0.0

        min_px = max(80, bw * bh * 0.004)
        blobs = [(stats[i, cv2.CC_STAT_AREA], i)
                 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_px]
        if not blobs:
            return 0.0

        area, li = max(blobs)
        tip_y = int(sy1 + stats[li, cv2.CC_STAT_TOP] + stats[li, cv2.CC_STAT_HEIGHT])
        tip_x = int(sx1 + centroids[li][0])
        self._tongue_tip = (tip_x, tip_y)

        ext = (tip_y - y1) / max(bh, 1)
        self._tongue_ext = ext

        head_px     = (sx2 - sx1) * (sy2 - sy1)
        area_score  = min(1.0, area / max(head_px * 0.15, 1))
        depth_score = min(1.0, max(0.0, (ext - 0.10) / 0.40))
        return float(area_score * 0.35 + depth_score * 0.65)

    @staticmethod
    def _droop_topmost(yolo_result: Any, idx: int, y1: int, y2: int) -> float:
        """Topmost confident keypoint Y. Low in frame = drooping head = toward 1."""
        if yolo_result.keypoints is None:
            return 0.0
        kd = yolo_result.keypoints.data
        if idx >= len(kd):
            return 0.0
        kpts = kd[idx]
        upper = y1 + (y2 - y1) * 0.60
        best_y = None
        for ki in range(len(kpts)):
            x, y, conf = float(kpts[ki][0]), float(kpts[ki][1]), float(kpts[ki][2])
            if conf >= KPT_CONF_MIN and y1 <= y < upper:
                if best_y is None or y < best_y:
                    best_y = y
        if best_y is None:
            return 0.0
        norm = (best_y - y1) / max(y2 - y1, 1)
        return float(max(0.0, min(1.0, (norm - 0.15) / 0.40)))

    @staticmethod
    def _posture(x1, y1, x2, y2) -> float:
        """Wide/flat bbox = collapsed dog = toward 1."""
        ar = (x2 - x1) / max(y2 - y1, 1)
        return float(min(1.0, max(0.0, (ar - 1.4) / 1.8)))

    # ── Internal ────────────────────────────────────────────────────────────

    def _update_pending(self, new_level: str):
        if new_level == self._pending_level:
            self._pending_count += 1
        else:
            self._pending_level = new_level
            self._pending_count = 1
        if self._pending_count >= self.hold_frames:
            self.level = self._pending_level

    def _emit(self) -> Dict:
        return {
            "level":  self.level,
            "score":  round(float(self._s["score"]), 1),
            "signals": {
                "panting":    round(float(self._s["panting"]),  1),
                "posture":    round(float(self._s["posture"]),  1),
                "head_droop": round(float(self._s["head"]),     1),
                "agitation":  0.0,
            },
            "tongue_ext": round(self._tongue_ext, 2) if self._tongue_ext is not None else None,
            "_tip":    self._tongue_tip,
            "_search": self._tongue_search,
        }
