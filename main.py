#!/usr/bin/env python3
"""
K9 Sentinel - Main Application
Clean orchestrator using dependency injection.
"""
import threading
import time
import cv2
from src.hardware.camera import OpenCVCamera
from src.hardware.sensor import SHT31Sensor
from src.hardware.interfaces import RadioInterface
from src.vision.detector import YoloPoseDetector
from src.domain.panting_scorer import PantingScorer
from src.alert.meshtastic_radio import MeshtasticRadio
from src.dashboard.app import run_dashboard
from src.utils.config import load_config


class K9SentinelApplication:
    """Main application orchestrator."""

    def __init__(self):
        self.config = load_config()

        # Hardware
        self.camera = OpenCVCamera(
            camera_index=self.config["camera"]["index"],
            width=self.config["camera"]["width"],
            height=self.config["camera"]["height"]
        )
        self.sensor = SHT31Sensor()                    # Real SHT31 sensor
        self.radio: RadioInterface = MeshtasticRadio() # Meshtastic node

        # Vision + Domain
        self.detector = YoloPoseDetector(
            model_path=self.config["model"]["path"],
            conf_threshold=self.config["model"]["conf_threshold"]
        )
        self.scorer = PantingScorer(
            hold_frames=self.config["alert"]["hold_frames"],
            alpha=self.config["alert"]["alpha"]
        )

        print("🚀 K9 Sentinel Application initialized and ready.")

    def run(self):
        """Main capture + processing loop."""
        print("📹 Starting camera capture...")

        dashboard_thread = threading.Thread(
            target=run_dashboard,
            kwargs={
                "host": self.config["dashboard"]["host"],
                "port": self.config["dashboard"]["port"]
            },
            daemon=True
        )
        dashboard_thread.start()

        print(f"🌐 Dashboard running at http://0.0.0.0:{self.config['dashboard']['port']}")
        print("Press Ctrl+C to stop.\n")

        try:
            while True:
                success, frame = self.camera.read_frame()
                if not success:
                    time.sleep(0.05)
                    continue

                # 1. Run detection
                yolo_result = self.detector.detect(frame)

                # 2. Read real sensor
                sensor_data = self.sensor.read()
                temp_c = sensor_data["temperature_c"]

                # 3. Score health
                health = self.scorer.update(frame, yolo_result, temp_c)

                # 4. Send alert if needed
                if health["level"] in ("WARNING", "CRITICAL"):
                    self.radio.send_alert(
                        level=health["level"],
                        message=f"Score: {health['score']:.1f} | Temp: {temp_c:.1f}°C"
                    )

                # TODO: Update shared dashboard state here (latest_frame, stats, alert_log)

                time.sleep(0.033)  # ~30 FPS target

        except KeyboardInterrupt:
            print("\n🛑 Shutting down K9 Sentinel...")
        finally:
            self.camera.release()
            self.sensor.close()
            self.radio.close()


if __name__ == "__main__":
    app = K9SentinelApplication()
    app.run()