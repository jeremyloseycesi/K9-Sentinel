"""
Alert layer for K9 Sentinel.
Concrete implementation of RadioInterface using Meshtastic.
"""
from src.hardware.interfaces import RadioInterface
from meshtastic import serial_interface
import serial.tools.list_ports
import time


class MeshtasticRadio(RadioInterface):
    """Sends alerts over Meshtastic LoRa mesh."""

    def __init__(self):
        self.interface = None
        self._connect()

    def _connect(self):
        """Auto-detect and connect to the Meshtastic node (RAK4631 or Heltec)."""
        ports = list(serial.tools.list_ports.comports())
        meshtastic_port = None

        for port in ports:
            if any(x in port.description for x in ["ACM", "USB", "RAK", "CP210", "CH9102", "Heltec"]):
                meshtastic_port = port.device
                break

        if not meshtastic_port:
            print("❌ No Meshtastic device found. Plug in RAK4631 or Heltec.")
            return

        try:
            self.interface = serial_interface.SerialInterface(meshtastic_port)
            print(f"✅ Meshtastic connected on {meshtastic_port}")
        except Exception as e:
            print(f"❌ Failed to connect to Meshtastic: {e}")

    def send_alert(self, level: str, message: str) -> bool:
        """Send alert over Meshtastic mesh."""
        if not self.interface:
            print("⚠️ Meshtastic not connected")
            return False

        try:
            full_message = f"K9 SENTINEL [{level}] {message}"
            self.interface.sendText(full_message, wantAck=True)
            print(f"📡 ALERT SENT → {level}: {message}")
            return True
        except Exception as e:
            print(f"❌ Failed to send Meshtastic alert: {e}")
            return False

    def close(self):
        """Clean shutdown."""
        if self.interface:
            try:
                self.interface.close()
            except Exception:
                pass