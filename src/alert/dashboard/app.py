"""
Dashboard layer for K9 Sentinel.
Flask web server with live MJPEG stream + health dashboard.
"""
from flask import Flask, Response, request, jsonify
import threading
import json
from src.utils.config import load_config   # we'll create this next

app = Flask(__name__)

# Shared state (will be injected from main.py later)
latest_frame = None
stats = {}
alert_log = []


# ── Your existing beautiful HTML (kept almost exactly as-is) ──
# (Paste your full HTML from web_stream3.py here if you want — 
#  for brevity I'm showing the structure; you can copy your HTML into the string below)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>K9 Sentinel</title>
<style>
  /* Your full beautiful CSS from web_stream3.py goes here */
  /* ... (keep everything you already have) ... */
</style>
</head>
<body>
  <!-- Your full HTML body goes here -->
  <!-- ... (keep everything you already have) ... -->
</body>
</html>"""


@app.route("/")
def index():
    return HTML


@app.route("/stream")
def stream():
    def generate():
        while True:
            if latest_frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
            else:
                yield b''
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stats")
def get_stats():
    return jsonify(stats)


@app.route("/alert_log")
def get_alert_log():
    return jsonify(alert_log)


def run_dashboard(host="0.0.0.0", port=5000):
    """Run the Flask dashboard in a separate thread."""
    print(f"🌐 Starting K9 Sentinel dashboard on http://{host}:{port}")
    app.run(host=host, port=port, threaded=True, debug=False)