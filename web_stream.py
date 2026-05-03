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
            self._decay_signals()
            self._tick()
            return self._emit()

        idx = int(result.boxes.conf.argmax().item())
        x1, y1, x2, y2 = map(int, result.boxes.xyxy[idx].tolist())

        panting = self._tongue_blob(frame, x1, y1, x2, y2)
        head = self._compute_head_droop(result, idx, y1, y2)
        posture = self._posture(x1, y1, x2, y2)
        
        self._update_signals(panting, head, posture)
        self._tick()
        return self._emit()

    # ── Private ─────────────────────────────────────────────────────────
    def _decay_signals(self):
        """Decay all signals when no dog is detected."""
        self._s = {k: v * 0.94 for k, v in self._s.items()}

    def _compute_head_droop(self, result, idx, y1, y2) -> float:
        """Compute head droop score from keypoints."""
        if result.keypoints is None:
            return 0.0
        kd = result.keypoints.data
        if idx >= len(kd):
            return 0.0
        return self._droop_topmost(kd[idx], y1, y2)

    def _update_signals(self, panting: float, head: float, posture: float):
        """Update all signal scores with EMA smoothing."""
        raw = panting * 45.0 + head * 30.0 + posture * 25.0
        a = self.ALPHA
        self._s["score"]   = a * raw           + (1 - a) * self._s["score"]
        self._s["panting"] = a * panting * 100  + (1 - a) * self._s["panting"]
        self._s["posture"] = a * posture * 100  + (1 - a) * self._s["posture"]
        self._s["head"]    = a * head    * 100  + (1 - a) * self._s["head"]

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
        sx1, sx2, sy1, sy2 = self._compute_search_region(frame, x1, x2, y1, y2, bw, bh)
        self._tongue_search = (sx1, sy1, sx2, sy2)

        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0

        roi = frame[sy1:sy2, sx1:sx2]
        mask = self._create_tongue_mask(roi)
        
        blob_info = self._find_largest_blob(mask, bw, bh)
        if blob_info is None:
            return 0.0

        area, by_blob, bh_blob, cx_blob = blob_info
        self._compute_tongue_tip(sx1, sy1, by_blob, bh_blob, cx_blob)
        
        return self._compute_tongue_score(area, y1, bh, sx1, sx2, sy1, sy2)

    def _compute_search_region(self, frame, x1, x2, y1, y2, bw, bh):
        """Compute the search region for tongue detection."""
        sx1 = max(0, x1 + int(bw * 0.10))
        sx2 = min(frame.shape[1], x2 - int(bw * 0.10))
        sy1 = max(0, y1)
        sy2 = min(frame.shape[0], y1 + int(bh * 0.55))
        return sx1, sx2, sy1, sy2

    def _create_tongue_mask(self, roi):
        """Create a mask for pink/red tongue detection."""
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
        return mask

    def _find_largest_blob(self, mask, bw, bh):
        """Find the largest connected pink blob that meets minimum size."""
        n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        if n < 2:
            return None

        # Ignore tiny specks — must be at least 0.4% of bbox area
        min_px = max(80, bw * bh * 0.004)
        blobs  = [(stats[i, cv2.CC_STAT_AREA], i)
                  for i in range(1, n)
                  if stats[i, cv2.CC_STAT_AREA] >= min_px]
        if not blobs:
            return None

        area, li = max(blobs)
        by_blob = int(stats[li, cv2.CC_STAT_TOP])
        bh_blob = int(stats[li, cv2.CC_STAT_HEIGHT])
        cx_blob = int(centroids[li][0])
        return area, by_blob, bh_blob, cx_blob

    def _compute_tongue_tip(self, sx1, sy1, by_blob, bh_blob, cx_blob):
        """Compute and store the tongue tip position."""
        tip_y = int(sy1 + by_blob + bh_blob)
        tip_x = int(sx1 + cx_blob)
        self._tongue_tip = (tip_x, tip_y)

    def _compute_tongue_score(self, area, y1, bh, sx1, sx2, sy1, sy2):
        """Compute the final tongue extension score."""
        tip_y = self._tongue_tip[1]
        ext = (tip_y - y1) / max(bh, 1)
        self._tongue_ext = ext

        # Area relative to head region
        head_px    = (sx2 - sx1) * (sy2 - sy1)
        area_score = min(1.0, area / max(head_px * 0.15, 1))

        # Depth score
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
            _, y, conf = float(kpts[ki][0]), float(kpts[ki][1]), float(kpts[ki][2])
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