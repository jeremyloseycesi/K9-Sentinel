# K9 Sentinel — Hackathon Build Log
## xTech National Security Hackathon — May 2–3, 2026 · SHACK 15, San Francisco

**Team:** Bryan Norden — Nedron Labs · SAR K9 Handler  
**Hardware:** NVIDIA Jetson Orin Nano Super · Waveshare IMX219 camera · SHT31 sensor · Meshtastic RAK4631

---

## System Overview

K9 Sentinel is a real-time edge-AI distress monitor for Military Working Dogs. It runs entirely on-device — no cloud, no cellular — and pushes alerts to a handler's phone or tablet over local WiFi.

**Detection pipeline:**
1. USB camera → YOLO dog-pose model (`best.pt`) → bounding box + keypoints
2. Three distress signals scored per frame:
   - **Tongue extension** — largest pink/red blob in head bbox region (0–100)
   - **Body posture** — bounding-box aspect ratio; flat/wide = collapsed (0–100)
   - **Head droop** — topmost confident keypoint Y relative to bbox height (0–100)
3. Signals EMA-smoothed (α=0.20) and level-held (5 frames) to prevent flicker
4. Temperature/humidity from SHT31 fused into composite score
5. Level: **NORMAL / WATCH / WARNING / CRITICAL**
6. Alerts fired over Meshtastic LoRa mesh — off-grid, works in any vehicle or FOB

**Dashboard:** Flask MJPEG stream + live stats, accessible from any browser on the local network (`http://nedronjetson.local:5000`)

---

## Hardware Config

| Component | Config |
|---|---|
| Camera | USB · index 0 · 640×480 |
| SHT31 sensor | I2C bus 7 · address 0x44 |
| Meshtastic | RAK4631 · auto-detected on serial |
| Dashboard | 0.0.0.0:5000 |

---

## Build Status

### Completed
- [x] Jetson setup — JetPack flashed, CUDA confirmed, SSH working
- [x] Camera — USB camera confirmed, 640×480, live feed in dashboard
- [x] SHT31 sensor — I2C bus 7, live temp/humidity readings
- [x] YOLO model — `best.pt` loaded, dog detection + pose keypoints working
- [x] Distress scoring — tongue blob, posture, head droop all active
- [x] Flask dashboard — MJPEG stream, health status, signal bars, alert log
- [x] Meshtastic alert — fires on WARNING/CRITICAL, graceful fallback if unplugged
- [x] Stream lag fixed — sensor reads decoupled to background thread, annotated frame served
- [x] Confidence slider — live threshold adjustment from dashboard
- [x] Git hygiene — `.gitignore` covers datasets, models, videos, venv

### In Progress
- [ ] Score threshold calibration — current thresholds too aggressive (tongue out alone shouldn't trigger WATCH)
- [ ] Duration-based scoring — signals need time-weighting, not just instantaneous score
- [ ] Video ground-truth analysis — running `analyze_video.py` against real footage to calibrate

### To Do
- [ ] Autostart on boot — systemd service
- [ ] Demo video recorded — 90s clean run: normal → collapse → alert fires
- [ ] Scorer redesign — multi-signal gating + duration weighting (see Scoring section below)

---

## Scoring Redesign (In Progress)

### Problem with current model
- Tongue extension alone can push score past WATCH (>30) immediately
- No concept of duration — 1 second of panting = 10 minutes of panting
- Clinical reality: a dog panting is the **default state** for a warm dog; distress is about combination + duration

### Target behavior
| Level | Trigger |
|---|---|
| NORMAL | Any single signal, or nothing sustained |
| WATCH | 2+ signals elevated for >30s, OR temp >38.5°C alone |
| WARNING | 2+ signals elevated for >90s, OR temp >40°C + any signal |
| CRITICAL | 3 signals sustained + elevated temp, OR collapse posture alone |

### Calibration process
1. Transfer real dog footage to Jetson
2. Run `python3 analyze_video.py <video> 1` for full-resolution signal trace
3. Identify what scores fire on healthy panting vs actual distress postures
4. Set thresholds from observed data, not estimates

---

## File Structure

```
k9monitor/
├── main.py                    # Entry point — orchestrates all threads
├── config.yaml                # All tunable parameters
├── analyze_video.py           # Offline signal calibration tool
├── src/
│   ├── hardware/
│   │   ├── camera.py          # OpenCV USB camera wrapper
│   │   ├── sensor.py          # SHT31 I2C (bus 7) reader
│   │   └── interfaces.py      # Abstract interfaces
│   ├── vision/
│   │   └── detector.py        # YOLO pose inference wrapper
│   ├── domain/
│   │   └── panting_scorer.py  # Distress scoring — core IP
│   ├── alert/
│   │   └── meshtastic_radio.py
│   └── dashboard/
│       ├── app.py             # Flask routes + MJPEG stream
│       └── views/index.html   # Handler dashboard UI
```

---

## Running the System

```bash
# Activate venv
source venv/bin/activate

# Start everything
python3 main.py
# Dashboard → http://nedronjetson.local:5000

# Analyze a video for threshold calibration
python3 analyze_video.py test_dog.MP4
python3 analyze_video.py test_dog.MP4 1 38.5   # full res, 38.5°C simulated temp
```

---

## Demo Script

> "The DoD Inspector General published a report earlier this year: 4 military working dogs dead, 22 heat injuries — from conditions handlers had no way to monitor. I'm a SAR K9 handler. I've been that handler. This is what we're fixing."

*[point to Jetson, camera, sensor]*

> "Running right now. No cloud, no cell signal. Everything on this device. Dog is active — status green. Temperature and humidity live."

*[trigger collapse scenario]*

> "Simulating a collapse. Watch the handler's phone."

*[alert fires]*

> "Under three seconds. Works in any vehicle — Humvee, MRAP, helicopter, FOB. Clips to any airline-approved crate, which is exactly what Army doctrine requires. No existing system does this."

---

*Nedron Labs · Bryan Norden · bryan@nedronlabs.com*
