#!/usr/bin/env python3
"""
K9 Sentinel - Main Application
"""
import threading
import time
import cv2
import numpy as np

import src.dashboard.app as dashboard

from src.hardware.camera import OpenCVCamera
from src.hardware.sensor import SHT31Sensor
from src.alert.meshtastic_radio import MeshtasticRadio
from src.vision.detector import YoloPoseDetector
from src.domain.panting_scorer import PantingScorer
from src.utils.config import load_config

# BGR colors for OpenCV overlay
_LEVEL_COLOR = {
    "NORMAL":   (34,  197,  94),
    "WATCH":    (234, 179,   8),
    "WARNING":  (249, 115,  22),
    "CRITICAL": (239,  68,  68),
}

_LEVEL_DETAIL = {
    "panting":    "Extended tongue / heavy panting detected",
    "posture":    "Flat body posture detected",
    "head_droop": "Head drooping / low energy",
}


def _draw_health_overlay(frame: np.ndarray, health: dict) -> np.ndarray:
    """Draw colored border, status badge, tongue search box, and tongue tip."""
    level  = health["level"]
    score  = health["score"]
    color  = _LEVEL_COLOR[level]
    h, w   = frame.shape[:2]
    border = 4 if level in ("WARNING", "CRITICAL") else 2

    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, border * 2)

    label = f"{level}  {score:.0f}"
    fs, tk = 0.62, 2
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, tk)
    pad = 5
    x0 = max(5, w - tw - pad * 2 - 8)
    y0 = 8
    cv2.rectangle(frame, (x0, y0), (x0 + tw + pad * 2, y0 + th + bl + pad + 2), color, -1)
    cv2.putText(frame, label, (x0 + pad, y0 + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 15, 15), tk, cv2.LINE_AA)

    search = health.get("_search")
    if search:
        cv2.rectangle(frame, (search[0], search[1]), (search[2], search[3]), (80, 60, 40), 1)

    tip = health.get("_tip")
    if tip:
        tx, ty = tip
        tip_color = (0, 230, 255)
        cv2.circle(frame, (tx, ty), 5, tip_color, -1)
        cv2.circle(frame, (tx, ty), 7, tip_color, 1)
        ext = health.get("tongue_ext")
        ext_txt = f"ext {ext:.2f}" if ext is not None else "tip"
        cv2.putText(frame, ext_txt, (tx + 9, ty + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, tip_color, 1, cv2.LINE_AA)

    return frame


class K9SentinelApplication:
    def __init__(self):
        self.config = load_config()

        self.camera = OpenCVCamera(
            camera_index=self.config["camera"]["index"],
            width=self.config["camera"]["width"],
            height=self.config["camera"]["height"]
        )
        self.sensor = SHT31Sensor()
        self.radio = MeshtasticRadio()

        self.detector = YoloPoseDetector(
            model_path=self.config["model"]["path"],
            conf_threshold=self.config["model"]["conf_threshold"]
        )
        self.scorer = PantingScorer(
            hold_frames=self.config["alert"]["hold_frames"],
            alpha=self.config["alert"]["alpha"],
            scoring=self.config.get("scoring", {})
        )

        # Sensor runs on a background thread to avoid blocking inference
        self._sensor_lock = threading.Lock()
        self._sensor_cache = {"temperature_c": 22.0, "humidity_pct": 45.0}

        self._prev_level = "NORMAL"
        print("🚀 K9 Sentinel initialized.")

    def _sensor_loop(self):
        """Read SHT31 every 3 s in background — sensor.read() blocks 500 ms."""
        while True:
            try:
                data = self.sensor.read()
                with self._sensor_lock:
                    self._sensor_cache.update(data)
            except Exception as e:
                print(f"⚠️ Sensor error: {e}")
            time.sleep(3.0)

    def _start_background_threads(self):
        """Start sensor and dashboard threads."""
        threading.Thread(target=self._sensor_loop, daemon=True).start()
        print("🌡️  Sensor thread started (reads every 3 s).")

        threading.Thread(
            target=dashboard.run_dashboard,
            kwargs={"host": self.config["dashboard"]["host"],
                    "port": self.config["dashboard"]["port"]},
            daemon=True
        ).start()
        print(f"🌐 Dashboard → http://0.0.0.0:{self.config['dashboard']['port']}")
        print("Press Ctrl+C to stop.\n")

    def _process_frame(self, frame: np.ndarray) -> tuple:
        """Process a single frame and return annotated frame and health data."""
        # Sync conf threshold from dashboard slider
        conf = dashboard.get_conf_threshold()
        if conf != self.detector.conf_threshold:
            self.detector.conf_threshold = conf

        yolo_result = self.detector.detect(frame)

        with self._sensor_lock:
            sensor_data = dict(self._sensor_cache)
        temp_c = sensor_data["temperature_c"]

        health = self.scorer.update(frame, yolo_result, temp_c)

        # Build annotated frame with YOLO overlay + health overlay
        annotated = yolo_result.plot() if yolo_result is not None else frame.copy()
        _draw_health_overlay(annotated, health)

        dogs = (len(yolo_result.boxes)
                if yolo_result is not None and yolo_result.boxes is not None
                else 0)

        return annotated, health, temp_c, sensor_data, dogs

    def _handle_level_change(self, health: dict, temp_c: float):
        """Handle health level transitions and send alerts."""
        if health["level"] == self._prev_level:
            return

        signals = health.get("signals", {})
        if signals:
            top_signal = max(signals, key=signals.get)
            detail = _LEVEL_DETAIL.get(top_signal, "Distress signals detected")
        else:
            detail = "Returned to normal" if health["level"] == "NORMAL" else "Distress detected"

        dashboard.alert_log.appendleft({
            "time":   time.strftime("%H:%M:%S"),
            "level":  health["level"],
            "score":  health["score"],
            "detail": detail,
        })

        if health["level"] in ("WARNING", "CRITICAL"):
            self.radio.send_alert(
                level=health["level"],
                message=f"Score: {health['score']:.1f} | Temp: {temp_c:.1f}°C"
            )

        self._prev_level = health["level"]

    def _update_dashboard(self, annotated: np.ndarray, health: dict, temp_c: float, 
                         sensor_data: dict, dogs: int, frame_count: int, start_time: float):
        """Update dashboard with current frame and stats."""
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 72])
        dashboard.update_frame(buf.tobytes())

        dashboard.stats.update({
            "fps":           round(frame_count / (time.time() - start_time), 1),
            "dogs":          dogs,
            "frame_count":   frame_count,
            "health":        health,
            "temperature_c": temp_c,
            "humidity_pct":  sensor_data["humidity_pct"],
        })

    def run(self):
        self._start_background_threads()

        frame_count = 0
        start_time  = time.time()

        try:
            while True:
                success, frame = self.camera.read_frame()
                if not success:
                    time.sleep(0.01)
                    continue

                annotated, health, temp_c, sensor_data, dogs = self._process_frame(frame)
                self._handle_level_change(health, temp_c)

                frame_count += 1
                self._update_dashboard(annotated, health, temp_c, sensor_data, dogs, 
                                      frame_count, start_time)

        except KeyboardInterrupt:
            print("\n🛑 Shutting down...")
        finally:
            self.camera.release()
            self.sensor.close()
            self.radio.close()


if __name__ == "__main__":
    app = K9SentinelApplication()
    app.run()