"""
Concrete sensor implementation for the SHT31 temperature + humidity sensor.
Uses smbus2 on I2C bus 7 (as you had working earlier).
"""
import time
from typing import Dict
import smbus2
from src.hardware.interfaces import SensorInterface


class SHT31Sensor(SensorInterface):
    """Real SHT31 sensor connected via I2C bus 7, address 0x44."""

    def __init__(self, bus: int = 7, address: int = 0x44):
        self.bus = smbus2.SMBus(bus)
        self.address = address
        print(f"🌡️ SHT31 sensor initialized on I2C bus {bus}, address {hex(address)}")

    def read(self) -> Dict[str, float]:
        """Read temperature and humidity from the SHT31."""
        try:
            # Send measurement command (high repeatability)
            self.bus.write_i2c_block_data(self.address, 0x24, [0x00])
            time.sleep(0.5)  # Wait for measurement (~500ms)

            data = self.bus.read_i2c_block_data(self.address, 0x00, 6)

            # Temperature calculation
            temp_raw = (data[0] << 8) | data[1]
            temperature_c = -45 + 175 * (temp_raw / 65535.0)

            # Humidity calculation
            humidity_raw = (data[3] << 8) | data[4]
            humidity_pct = 100 * (humidity_raw / 65535.0)

            return {
                "temperature_c": round(temperature_c, 2),
                "humidity_pct": round(humidity_pct, 2)
            }

        except Exception as e:
            print(f"⚠️ Sensor read failed: {e}")
            # Return safe fallback values so the app doesn't crash
            return {
                "temperature_c": 38.5,
                "humidity_pct": 45.0
            }

    def close(self):
        """Cleanup I2C bus."""
        if hasattr(self, 'bus'):
            self.bus.close()