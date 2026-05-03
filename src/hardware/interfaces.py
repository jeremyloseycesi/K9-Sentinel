"""
Hardware abstraction interfaces for K9 Sentinel.
All concrete hardware implementations must follow these protocols.
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Protocol


class CameraInterface(Protocol):
    """Anything that can provide camera frames."""
    def read_frame(self) -> tuple[bool, np.ndarray]:
        """Return (success, frame)"""
        ...


class SensorInterface(Protocol):
    """Temperature + humidity sensor."""
    def read(self) -> Dict[str, float]:
        """Return {'temperature_c': float, 'humidity_pct': float}"""
        ...


class RadioInterface(ABC):
    """Anything that can send alerts (Meshtastic today, military radio tomorrow)."""

    @abstractmethod
    def send_alert(self, level: str, message: str) -> bool:
        """Send alert. Return True if successful."""
        ...

    def close(self):
        """Optional cleanup."""
        pass
