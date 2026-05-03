#!/usr/bin/env python3
"""
K9 Sentinel - Main Application
Clean, modular entry point following SOLID principles.
"""
import threading
import time
import cv2
from src.hardware.interfaces import CameraInterface, SensorInterface, RadioInterface
from src.vision.detector import YoloPoseDetector
from src.domain.panting_scorer import PantingScorer
from src.alert.meshtastic_radio import MeshtasticRadio
from src.dashboard.app import run_dashboard
from src.utils.config import load_config


class K9SentinelApplication:
    """Main orchestrator for the entire K9 Sentinel system."""

    def __init__(self):
        self.config = load_config()
        
        # Hardware
        self.camera: CameraInterface = None  # Will be set to OpenCV capture
        self.sensor: SensorInterface = None
        self.radio: RadioInterface = MeshtasticRadio()
        
        # Vision & Domain
        self.detector = YoloPoseDetector(
            model_path=self.config["model"]["path"],
            conf_threshold=self.config["model"]["conf_threshold"]
        )
        self.scorer = PantingScorer(
            hold_frames=self.config["alert"]["hold_frames"],
            alpha=self.config["alert"]["alpha"]
        )
        
        print("🚀 K9 Sentinel Application initialized.")

    def run(self):
        """Main capture + processing loop."""
        print("📹 Starting camera capture...")
        cap = cv2.VideoCapture(self.config["camera"]["index"])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config["camera"]["width"])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config["camera"]["height"])

        if not cap.isOpened():
            print("❌ Failed to open camera!")
            return

        # Start dashboard in background thread
        dashboard_thread = threading.Thread(
            target=run_dashboard,
            kwargs={"host": self.config["dashboard"]["host"],
                    "port": self.config["dashboard"]["port"]},
            daemon=True
        )
        dashboard_thread.start()

        print("✅ K9 Sentinel is running. Open http://nedronjetson.local:5000")
        print("Press Ctrl+C to stop.\n")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                # 1. Run detection
                yolo_result = self.detector.detect(frame)

                # 2. Read sensor (temperature)
                temp_c = 38.5  # TODO: Replace with real sensor reading

                # 3. Score health
                health = self.scorer.update(frame, yolo_result, temp_c)

                # 4. Send alert if needed
                if health["level"] in ("WARNING", "CRITICAL"):
                    self.radio.send_alert(
                        level=health["level"],
                        message=f"Score: {health['score']:.1f} | Temp: {temp_c:.1f}°C"
                    )

                # TODO: Update shared dashboard state here (latest_frame, stats, etc.)

                time.sleep(0.033)  # ~30 FPS target

        except KeyboardInterrupt:
            print("\n🛑 Shutting down K9 Sentinel...")
        finally:
            cap.release()
            self.radio.close()


if __name__ == "__main__":
    app = K9SentinelApplication()
    app.run()