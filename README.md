# K9 Sentinel – AI Canine Safety Monitor

**Real-time off-grid distress detection for Military Working Dogs and K9 handlers**

**xTech National Security Hackathon 2026** • May 2–3, San Francisco

## The Problem
Military Working Dogs (MWDs) continue to suffer preventable heatstroke and medical distress during transport and field operations. A recent DoD Inspector General report documented **4 MWD deaths** and **22 heat injuries** due to inadequate monitoring in kennels.

Handlers currently rely on manual checks and basic temperature alarms — which are insufficient in austere, disconnected environments.

## The Solution
**K9 Sentinel** is a rugged portable edge-AI system that:
- Uses computer vision (custom YOLO dog-posei model) to detect panting intensity, tongue extension, posture collapse, and head droop
- Fuses vision data with real-time temperature/humidity
- Scores distress on a medically-informed scale (Normal / Warning / Critical)
- Sends instant alerts over **Meshtastic LoRa mesh** (fully off-grid)
- Modular to support other military communication tools or system

No cloud. No cellular. Works in any vehicle, helicopter, or forward operating base.

## Key Features
- Portable — clips to any standard military airline-approved crate (AR 190-12 compliant)
- Edge AI running on NVIDIA Jetson Orin Nano Super
- Real-time multi-sensor fusion
- Meshtastic off-grid alerting (easily swappable for tactical MANET radios)
- Live handler dashboard (accessible via local WiFi or phone)

## Tech Stack
- **Hardware**: NVIDIA Jetson Orin Nano Super + Waveshare camera + SHT31 sensor + Meshtastic (RAK4631 + Heltec)
- **AI**: Custom fine-tuned YOLO11/YOLO26 dog-pose model (StanfordExtra dataset)
- **Software**: Python 3, Ultralytics, OpenCV, Flask, Meshtastic Python library
- **Deployment**: Fully edge / off-grid

## Repository Notice
This is a **temporary hackathon prototype** (May 2–3, 2026).  
The core IP is in the trained dog-pose model and the panting/heat-stress scoring algorithm.  
All rights reserved. No license granted for reuse.

For questions or collaboration: bryan@nedronlabs.com

---

**Built by Bryan Norden**  
Founder, Nedron Labs • Active SAR K9 Handler
