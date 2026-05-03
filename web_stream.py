#!/usr/bin/env python3
"""
K9 Monitor – Live Web Stream with Health Alerts
Open http://nedronjetson.local:5000 on your Mac.
"""

from pathlib import Path
from flask import Flask, Response, request, send_from_directory
from ultralytics import YOLO
import cv2
import numpy as np
import threading
import time
import json
import collections

app = Flask(__name__)


class _NumpyEncoder(json.JSONEncoder):
    """Convert numpy scalars/arrays that OpenCV/numpy leave in dicts."""
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)

# ── Keypoint config ───────────────────────────────────────────────────
# Set to True for the first run to print all keypoint positions to terminal
# so you can identify which index is actually the nose in your best.pt.
DEBUG_KEYPOINTS = True
DEBUG_FRAMES    = 90   # how many frames to print keypoint debug output

KPT_CONF_MIN = 0.25

# ── Alert level thresholds (distress score 0–100) ────────────────────
# Each tuple is (score_upper_bound, level_name)
LEVELS = [(30, "NORMAL"), (55, "WATCH"), (75, "WARNING"), (101, "CRITICAL")]

LEVEL_CV = {             # BGR values for OpenCV drawing
    "NORMAL":   (94, 197,  34),
    "WATCH":    ( 8, 179, 234),
    "WARNING":  (22, 115, 249),
    "CRITICAL": (68,  68, 239),
}

# ── Shared state ─────────────────────────────────────────────────────
lock           = threading.Lock()
latest_frame   = None
conf_threshold = [0.35]
stats = {
    "fps": 0.0, "dogs": 0, "frame_count": 0, "running": False,
    "health": {
        "level": "NORMAL", "score": 0.0,
        "signals": {"panting": 0.0, "posture": 0.0, "head_droop": 0.0},
    },
}
alert_log: collections.deque = collections.deque(maxlen=12)

# ── HTML ──────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>K9 Sentinel – Health Alerts</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --normal:   #22c55e;
    --watch:    #eab308;
    --warning:  #f97316;
    --critical: #ef4444;
    --bg:       #090909;
    --surface:  #111;
    --border:   #1e1e1e;
    --text:     #d4d4d4;
    --muted:    #555;
  }
  body {
    background: var(--bg); color: var(--text);
    font-family: 'SF Mono', Consolas, monospace;
    height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }

  /* ── Header ── */
  header {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 10px 18px; display: flex; align-items: center; gap: 12px; flex-shrink: 0;
  }
  h1 { font-size: 0.95rem; font-weight: 600; letter-spacing: 0.07em; color: #fff; }
  .hbadge {
    font-size: 0.7rem; padding: 2px 8px; border-radius: 4px; border: 1px solid;
    transition: all 0.3s;
  }
  .hbadge.NORMAL   { background:#0f2a0f; color:var(--normal);   border-color:#1a4a1a; }
  .hbadge.WATCH    { background:#2a220f; color:var(--watch);    border-color:#4a3a1a; }
  .hbadge.WARNING  { background:#2a1a0f; color:var(--warning);  border-color:#4a2a1a; }
  .hbadge.CRITICAL { background:#2a0f0f; color:var(--critical); border-color:#4a1a1a; }
  .hmeta { margin-left: auto; font-size: 0.68rem; color: #2a2a2a; }
  .onepager-btn {
    font-size: 0.6rem; color: #333; text-decoration: none;
    letter-spacing: 0.05em; transition: color 0.2s;
  }
  .onepager-btn:hover { color: #666; }

  /* ── Layout ── */
  main { flex: 1; display: flex; overflow: hidden; }
  .stream-wrap {
    flex: 1; background: #040404;
    display: flex; align-items: center; justify-content: center; overflow: hidden;
  }
  .stream-wrap img { max-width: 100%; max-height: 100%; display: block; }

  /* ── Sidebar ── */
  aside {
    width: 232px; background: var(--surface); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow-y: auto;
  }
  .sec { padding: 12px 14px; border-bottom: 1px solid var(--border); }
  .sec-title {
    font-size: 0.62rem; color: #333; text-transform: uppercase;
    letter-spacing: 0.1em; margin-bottom: 8px;
  }

  /* ── Status card ── */
  .status-card {
    border-radius: 6px; border: 2px solid var(--border);
    padding: 12px 14px; transition: border-color 0.4s;
  }
  .status-card.NORMAL   { border-color: #1a3a1a; }
  .status-card.WATCH    { border-color: #3a2f1a; }
  .status-card.WARNING  { border-color: #3a2a1a; }
  .status-card.CRITICAL {
    border-color: var(--critical);
    animation: pulsate 1.1s ease-in-out infinite;
  }
  @keyframes pulsate {
    0%, 100% { box-shadow: none; }
    50%       { box-shadow: 0 0 14px 4px rgba(239,68,68,0.35); }
  }
  .status-lbl   { font-size: 0.62rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 5px; }
  .status-level { font-size: 1.9rem; font-weight: 800; letter-spacing: 0.04em; line-height: 1; margin-bottom: 4px; transition: color 0.3s; }
  .status-score { font-size: 0.7rem; color: var(--muted); }

  /* ── Quick stats ── */
  .quick-row { display: flex; gap: 8px; }
  .qcard { flex: 1; background: #161616; border: 1px solid var(--border); border-radius: 5px; padding: 7px 9px; }
  .qcard-lbl { font-size: 0.6rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
  .qcard-val { font-size: 1.1rem; font-weight: 700; color: #fff; margin-top: 2px; }
  .qcard-val small { font-size: 0.62rem; color: var(--muted); }

  /* ── Signal bars ── */
  .signal { margin-bottom: 9px; }
  .signal:last-child { margin-bottom: 0; }
  .signal-label {
    display: flex; justify-content: space-between;
    font-size: 0.7rem; color: #888; margin-bottom: 3px;
  }
  .signal-label span:last-child { font-weight: 600; color: #aaa; min-width: 24px; text-align: right; }
  .signal-track { height: 5px; background: #1c1c1c; border-radius: 3px; overflow: hidden; }
  .signal-fill  { height: 100%; border-radius: 3px; width: 0%; transition: width 0.4s, background 0.4s; }

  /* ── Alert log ── */
  .log-scroll { display: flex; flex-direction: column; gap: 5px; max-height: 185px; overflow-y: auto; }
  .log-entry { padding: 6px 8px; border-radius: 4px; background: #141414; border-left: 3px solid #333; }
  .log-top { display: flex; align-items: center; gap: 7px; margin-bottom: 2px; }
  .log-time  { font-size: 0.6rem; color: var(--muted); }
  .log-level { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em; }
  .log-detail { font-size: 0.63rem; color: #5a5a5a; line-height: 1.4; }
  .log-empty  { font-size: 0.7rem; color: #252525; font-style: italic; }

  /* ── Confidence slider ── */
  .slider-row { display: flex; justify-content: space-between; font-size: 0.7rem; color: #666; margin-bottom: 5px; }
  input[type=range] { width: 100%; accent-color: var(--normal); cursor: pointer; }

  /* ── Footer ── */
  .footer { margin-top: auto; padding: 10px 14px; border-top: 1px solid var(--border); font-size: 0.62rem; color: #1e1e1e; line-height: 1.9; }
</style>
</head>
<body>
<header>
  <h1>K9 Sentinel</h1>
  <span class="hbadge NORMAL" id="h-badge">● LIVE</span>
  <span class="hmeta">192.168.8.127:5000 &nbsp;·&nbsp; <a href="/one-pager" target="_blank" class="onepager-btn">one-pager ↗</a></span>
</header>
<main>
  <div class="stream-wrap">
    <img id="stream" src="/stream" alt="Connecting…">
  </div>
  <aside>
    <!-- Status -->
    <div class="sec">
      <div class="status-card NORMAL" id="status-card">
        <div class="status-lbl">K9 Health Status</div>
        <div class="status-level" id="status-level" style="color:var(--normal)">NORMAL</div>
        <div class="status-score" id="status-score">Score: 0.0 / 100</div>
      </div>
    </div>

    <!-- Quick stats -->
    <div class="sec">
      <div class="quick-row">
        <div class="qcard">
          <div class="qcard-lbl">Dogs</div>
          <div class="qcard-val" id="dogs">–</div>
        </div>
        <div class="qcard">
          <div class="qcard-lbl">FPS</div>
          <div class="qcard-val" id="fps">–<small>fps</small></div>
        </div>
        <div class="qcard">
          <div class="qcard-lbl">Frames</div>
          <div class="qcard-val" id="frames" style="font-size:0.8rem">–</div>
        </div>
      </div>
    </div>

    <!-- Distress signals -->
    <div class="sec">
      <div class="sec-title">Distress Signals</div>
      <div class="signal">
        <div class="signal-label"><span>Tongue Extension</span><span id="sv-panting">0</span></div>
        <div class="signal-track"><div class="signal-fill" id="sf-panting"></div></div>
        <div style="font-size:0.6rem;color:#333;margin-top:2px">ext ratio: <span id="sv-ext">–</span></div>
      </div>
      <div class="signal">
        <div class="signal-label"><span>Body Posture</span><span id="sv-posture">0</span></div>
        <div class="signal-track"><div class="signal-fill" id="sf-posture"></div></div>
      </div>
      <div class="signal">
        <div class="signal-label"><span>Head Droop</span><span id="sv-head">0</span></div>
        <div class="signal-track"><div class="signal-fill" id="sf-head"></div></div>
      </div>
    </div>

    <!-- Alert log -->
    <div class="sec" style="flex:1">
      <div class="sec-title">Alert Log</div>
      <div class="log-scroll" id="log-scroll">
        <div class="log-empty">No alerts yet</div>
      </div>
    </div>

    <!-- Confidence -->
    <div class="sec">
      <div class="sec-title">Detection Confidence</div>
      <div class="slider-row"><span>Threshold</span><span id="conf-val">0.35</span></div>
      <input type="range" id="conf-slider" min="0.10" max="0.90" step="0.05" value="0.35"
             oninput="setConf(this.value)">
    </div>

    <div class="footer">
      Nedron Labs · K9 Sentinel<br>
      NVIDIA Jetson Orin Nano Super<br>
      YOLOv8 Dog Pose · best.pt
    </div>
  </aside>
</main>
<script>
const COLORS = {
  NORMAL:   '#22c55e',
  WATCH:    '#eab308',
  WARNING:  '#f97316',
  CRITICAL: '#ef4444',
};

function setConf(v) {
  document.getElementById('conf-val').textContent = parseFloat(v).toFixed(2);
  fetch('/set_conf?val=' + v).catch(() => {});
}

function applyLevel(level) {
  const color = COLORS[level] || COLORS.NORMAL;

  const badge = document.getElementById('h-badge');
  badge.textContent = level === 'NORMAL' ? '● LIVE' : '● ' + level;
  badge.className = 'hbadge ' + level;

  const card = document.getElementById('status-card');
  card.className = 'status-card ' + level;

  const lvlEl = document.getElementById('status-level');
  lvlEl.textContent = level;
  lvlEl.style.color = color;

  ['sf-panting', 'sf-posture', 'sf-head'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.style.background = color;
  });
}

function setBar(fillId, valId, val) {
  const f = document.getElementById(fillId);
  const v = document.getElementById(valId);
  if (f) f.style.width = Math.min(val, 100) + '%';
  if (v) v.textContent = Math.round(val);
}

function pollStats() {
  fetch('/stats').then(r => r.json()).then(d => {
    document.getElementById('dogs').textContent = d.dogs;
    document.getElementById('fps').innerHTML = d.fps.toFixed(1) + '<small>fps</small>';
    document.getElementById('frames').textContent = d.frame_count.toLocaleString();

    const h = d.health;
    applyLevel(h.level);
    document.getElementById('status-score').textContent =
      'Score: ' + h.score.toFixed(1) + ' / 100';

    setBar('sf-panting', 'sv-panting', h.signals.panting);
    setBar('sf-posture', 'sv-posture', h.signals.posture);
    setBar('sf-head',    'sv-head',    h.signals.head_droop);
    const extEl = document.getElementById('sv-ext');
    if (extEl) extEl.textContent = h.tongue_ext != null ? h.tongue_ext.toFixed(2) : '–';
  }).catch(() => {
    document.getElementById('h-badge').className = 'hbadge CRITICAL';
    document.getElementById('h-badge').textContent = '● OFFLINE';
  });
}

function pollLog() {
  fetch('/alert_log').then(r => r.json()).then(entries => {
    const wrap = document.getElementById('log-scroll');
    if (!entries.length) {
      wrap.innerHTML = '<div class="log-empty">No alerts yet</div>';
      return;
    }
    wrap.innerHTML = entries.map(e => {
      const c = COLORS[e.level] || '#555';
      return `<div class="log-entry" style="border-left-color:${c}">
        <div class="log-top">
          <span class="log-time">${e.time}</span>
          <span class="log-level" style="color:${c}">${e.level}</span>
        </div>
        <div class="log-detail">${e.detail} &middot; ${e.score.toFixed(0)}/100</div>
      </div>`;
    }).join('');
  }).catch(() => {});
}

setInterval(pollStats, 500);
setInterval(pollLog,   2000);
pollStats();
pollLog();
</script>
</body>
</html>"""


# ── Health Analyzer ────────────────────────────────────────────────────
class DogHealthAnalyzer:
    """
    Scores canine distress from YOLOv8 output.

    Tongue detection does NOT assume a specific keypoint index — it uses
    blob detection across the upper portion of the bounding box so it works
    regardless of how keypoints are numbered in best.pt.

    Head droop uses the topmost confident keypoint dynamically, so it also
    doesn't assume KPT_NOSE = 0 (which is model-dependent).

    Three signals (each 0–100):
      panting    – largest pink/red blob in the head region: area + depth score
      posture    – bounding-box aspect ratio; wide/flat bbox = lying flat
      head_droop – topmost confident keypoint Y relative to bbox height
    """

    HOLD  = 5     # frames a new level must persist before confirming
    ALPHA = 0.20  # EMA smoothing factor

    def __init__(self):
        self._s = dict(score=0.0, panting=0.0, posture=0.0, head=0.0)
        self._pending   = "NORMAL"
        self._pending_n = 0
        self.level      = "NORMAL"
        self._tongue_tip    = None
        self._tongue_search = None
        self._tongue_ext    = None

    # ── Public ──────────────────────────────────────────────────────────
    def update(self, frame: np.ndarray, result) -> dict:
        self._tongue_tip = self._tongue_search = self._tongue_ext = None

        if result.boxes is None or len(result.boxes) == 0:
            self._s = {k: v * 0.94 for k, v in self._s.items()}
            self._tick()
            return self._emit()

        idx = int(result.boxes.conf.argmax().item())
        x1, y1, x2, y2 = map(int, result.boxes.xyxy[idx].tolist())

        panting = self._tongue_blob(frame, x1, y1, x2, y2)

        head = 0.0
        if result.keypoints is not None:
            kd = result.keypoints.data
            if idx < len(kd):
                head = self._droop_topmost(kd[idx], y1, y2)

        posture = self._posture(x1, y1, x2, y2)
        raw = panting * 45.0 + head * 30.0 + posture * 25.0

        a = self.ALPHA
        self._s["score"]   = a * raw           + (1 - a) * self._s["score"]
        self._s["panting"] = a * panting * 100  + (1 - a) * self._s["panting"]
        self._s["posture"] = a * posture * 100  + (1 - a) * self._s["posture"]
        self._s["head"]    = a * head    * 100  + (1 - a) * self._s["head"]
        self._tick()
        return self._emit()

    # ── Private ─────────────────────────────────────────────────────────
    def _tick(self):
        new = next((lv for thr, lv in LEVELS if self._s["score"] < thr), "CRITICAL")
        if new == self._pending:
            self._pending_n += 1
        else:
            self._pending, self._pending_n = new, 1
        if self._pending_n >= self.HOLD:
            self.level = self._pending

    def _emit(self) -> dict:
        return {
            "level": self.level,
            "score": round(self._s["score"], 1),
            "signals": {
                "panting":    round(self._s["panting"],  1),
                "posture":    round(self._s["posture"],  1),
                "head_droop": round(self._s["head"],     1),
            },
            "_tip":    self._tongue_tip,
            "_search": self._tongue_search,
            "tongue_ext": round(self._tongue_ext, 2) if self._tongue_ext is not None else None,
        }

    # ── Signal scorers ───────────────────────────────────────────────────
    def _tongue_blob(self, frame: np.ndarray, x1, y1, x2, y2) -> float:
        """
        Detect tongue by finding the largest pink/red blob in the upper 55% of
        the bounding box (where the head lives regardless of dog orientation).

        Doesn't use any keypoint — works for any pose and any keypoint numbering.

        Score combines:
          area_score  – blob pixel area relative to the head region
          depth_score – how far the blob's lowest point is below the top of the bbox

        This way a closed-mouth dog scores near 0, and a dog with a long hanging
        tongue scores high.
        """
        bw, bh = x2 - x1, y2 - y1

        # Head region: top 55% of bbox, trim 10% on each side to clip background
        sx1 = max(0, x1 + int(bw * 0.10))
        sx2 = min(frame.shape[1], x2 - int(bw * 0.10))
        sy1 = max(0, y1)
        sy2 = min(frame.shape[0], y1 + int(bh * 0.55))

        self._tongue_search = (sx1, sy1, sx2, sy2)

        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0

        roi = frame[sy1:sy2, sx1:sx2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # Pink/red tongue mask — three overlapping ranges for light to dark pink
        mask = (
            cv2.inRange(hsv, np.array([  0, 60, 100]), np.array([ 16, 255, 255]))
          | cv2.inRange(hsv, np.array([155, 60, 100]), np.array([180, 255, 255]))
          | cv2.inRange(hsv, np.array([  0, 20, 160]), np.array([ 20,  90, 255]))
        )

        # Morphological cleanup: remove speckle, fill small gaps
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        # Find the largest connected pink blob
        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        if n < 2:
            return 0.0

        # Ignore tiny specks — must be at least 0.4% of bbox area
        min_px = max(80, bw * bh * 0.004)
        blobs  = [(stats[i, cv2.CC_STAT_AREA], i)
                  for i in range(1, n)
                  if stats[i, cv2.CC_STAT_AREA] >= min_px]
        if not blobs:
            return 0.0

        area, li = max(blobs)
        by_blob = int(stats[li, cv2.CC_STAT_TOP])
        bh_blob = int(stats[li, cv2.CC_STAT_HEIGHT])
        cx_blob = int(centroids[li][0])

        tip_y = int(sy1 + by_blob + bh_blob)   # lowest pixel of blob in frame coords
        tip_x = int(sx1 + cx_blob)
        self._tongue_tip = (tip_x, tip_y)

        # Extension: how far the blob's bottom is below the top of the bbox
        ext = (tip_y - y1) / max(bh, 1)
        self._tongue_ext = ext

        # Area relative to head region — a big visible tongue fills a decent fraction
        head_px    = (sx2 - sx1) * (sy2 - sy1)
        area_score = min(1.0, area / max(head_px * 0.15, 1))

        # Depth score — tip at 10% of bbox = 0 (barely open), tip at 50%+ = 1
        depth_score = min(1.0, max(0.0, (ext - 0.10) / 0.40))

        return float(area_score * 0.35 + depth_score * 0.65)

    @staticmethod
    def _droop_topmost(kpts, y1, y2) -> float:
        """
        Find the topmost confident keypoint in the upper 60% of the bbox and use
        its Y position as the head reference.  Avoids assuming a specific keypoint
        index maps to the nose — works with any keypoint numbering in best.pt.

        Keypoints near the top of the bbox = head up = score near 0.
        No confident keypoint in the upper region = head may be tucked = modest score.
        """
        upper_bound = y1 + (y2 - y1) * 0.60
        best_y = None
        for ki in range(len(kpts)):
            x, y, conf = float(kpts[ki][0]), float(kpts[ki][1]), float(kpts[ki][2])
            if conf >= KPT_CONF_MIN and y1 <= y < upper_bound:
                if best_y is None or y < best_y:
                    best_y = y
        if best_y is None:
            return 0.0
        # Keypoint at top 15% of bbox → score 0; at 55%+ → score 1
        norm = (best_y - y1) / max(y2 - y1, 1)
        return float(max(0.0, min(1.0, (norm - 0.15) / 0.40)))

    @staticmethod
    def _posture(x1, y1, x2, y2) -> float:
        """
        Standing dog: bbox aspect ratio ~0.6–1.3 → score 0.
        Flat/collapsed dog: aspect ratio 2.5+ → score approaches 1.
        """
        ar = (x2 - x1) / max(y2 - y1, 1)
        return float(min(1.0, max(0.0, (ar - 1.4) / 1.8)))


# ── Helpers ───────────────────────────────────────────────────────────
def _level_detail(signals: dict) -> str:
    msgs = {
        "panting":    "Extended tongue / heavy panting detected",
        "posture":    "Flat body posture detected",
        "head_droop": "Head drooping / low energy",
    }
    return msgs.get(max(signals, key=signals.get), "Multiple distress signals")


def _draw_overlay(frame: np.ndarray, health: dict) -> np.ndarray:
    """Draw health status, tongue search region, and detected tip on the frame."""
    level  = health["level"]
    score  = health["score"]
    color  = LEVEL_CV[level]
    h, w   = frame.shape[:2]
    border = 4 if level in ("WARNING", "CRITICAL") else 2

    # Frame edge border
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, border * 2)

    # Status badge — top-right corner
    label = f"{level}  {score:.0f}"
    fs, tk = 0.62, 2
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, tk)
    pad = 5
    x0 = max(5, w - tw - pad * 2 - 8)
    y0 = 8
    cv2.rectangle(frame, (x0, y0), (x0 + tw + pad * 2, y0 + th + bl + pad + 2), color, -1)
    cv2.putText(frame, label, (x0 + pad, y0 + th + 3),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (15, 15, 15), tk, cv2.LINE_AA)

    # Tongue search region — faint box so you can see what the detector is watching
    search = health.get("_search")
    if search:
        rx1, ry1, rx2, ry2 = search
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (80, 60, 40), 1)

    # Tongue tip — cyan dot + "tip" label + extension ratio
    tip = health.get("_tip")
    ext = health.get("tongue_ext")
    if tip:
        tx, ty = tip
        tip_color = (0, 230, 255)   # cyan
        cv2.circle(frame, (tx, ty), 5, tip_color, -1)
        cv2.circle(frame, (tx, ty), 7, tip_color, 1)
        ext_txt = f"ext {ext:.2f}" if ext is not None else "tip"
        cv2.putText(frame, ext_txt, (tx + 9, ty + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, tip_color, 1, cv2.LINE_AA)

    return frame


# ── Capture + inference loop ──────────────────────────────────────────
def capture_loop():
    global latest_frame, stats

    print("Loading YOLOv8 model (best.pt)...")
    model    = YOLO("best.pt")
    analyzer = DogHealthAnalyzer()

    print("Opening camera (index 0)...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("ERROR: Cannot open camera at index 0")
        return

    print("Ready — open http://nedronjetson.local:5000 on your Mac\n")
    n, t0 = 0, time.time()

    with lock:
        stats["running"] = True

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        results   = model(frame, imgsz=640, verbose=False, conf=conf_threshold[0])
        annotated = results[0].plot()

        # Health analysis on original frame (no YOLO drawings), overlay on annotated
        health = analyzer.update(frame, results[0])
        _draw_overlay(annotated, health)

        n += 1
        dogs = len(results[0].boxes) if results[0].boxes is not None else 0
        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])

        with lock:
            prev_level   = stats["health"]["level"]
            latest_frame = buf.tobytes()
            stats.update(
                fps=round(n / (time.time() - t0), 1),
                dogs=dogs,
                frame_count=n,
                health=health,
            )

        # Log level transitions
        if health["level"] != prev_level:
            ts     = time.strftime("%H:%M:%S")
            detail = (_level_detail(health["signals"])
                      if health["level"] != "NORMAL" else "Returned to normal")
            alert_log.appendleft({
                "time": ts, "level": health["level"],
                "score": health["score"], "detail": detail,
            })

        # Keypoint discovery: print all kpt indices, positions, and confidences
        # so you can identify which index is the nose in your best.pt.
        if DEBUG_KEYPOINTS and n <= DEBUG_FRAMES and results[0].keypoints is not None:
            kd = results[0].keypoints.data
            if len(kd) > 0:
                kpts = kd[0]
                lines = [f"  [{ki:2d}] ({float(kpts[ki][0]):6.1f}, {float(kpts[ki][1]):6.1f})  conf={float(kpts[ki][2]):.2f}"
                         for ki in range(len(kpts)) if float(kpts[ki][2]) >= KPT_CONF_MIN]
                if lines and n % 15 == 0:
                    print(f"\n── Frame {n} keypoints (conf≥{KPT_CONF_MIN}) ──")
                    print("\n".join(lines))

        if n % 30 == 0:
            ext_str = f"ext={health['tongue_ext']:.2f}" if health.get("tongue_ext") else "ext=none"
            print(f"Frame {n:5d} | {stats['fps']:5.1f} fps | Dogs: {dogs:2d} | "
                  f"{health['level']} {health['score']:.0f} | {ext_str}")


# ── MJPEG stream ──────────────────────────────────────────────────────
def generate_mjpeg():
    while True:
        with lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(0.033)


# ── Routes ────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return HTML, 200, {"Content-Type": "text/html"}

@app.route("/stream")
def stream():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/stats")
def get_stats():
    with lock:
        return json.dumps(stats, cls=_NumpyEncoder), 200, {"Content-Type": "application/json"}

@app.route("/alert_log")
def get_alert_log():
    return json.dumps(list(alert_log), cls=_NumpyEncoder), 200, {"Content-Type": "application/json"}

@app.route("/set_conf")
def set_conf():
    try:
        v = float(request.args.get("val", 0.35))
        conf_threshold[0] = max(0.10, min(0.90, v))
    except (ValueError, TypeError):
        pass
    return "", 204

_DOCS_DIR = Path(__file__).parent / "docs"

@app.route("/one-pager")
def one_pager():
    return send_from_directory(str(_DOCS_DIR), "one-pager.html")

@app.route("/media/<path:filename>")
def media(filename):
    return send_from_directory(str(_DOCS_DIR / "media"), filename)


if __name__ == "__main__":
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    time.sleep(3)
    app.run(host="0.0.0.0", port=5000, threaded=True)
