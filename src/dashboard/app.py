"""
Dashboard layer for K9 Sentinel.
Flask web server - controller only.
"""
import time
import threading
import collections
from pathlib import Path
from typing import Optional

from flask import Flask, Response, render_template, jsonify, request, send_from_directory

app = Flask(__name__, template_folder="views")

_lock = threading.Lock()
latest_frame: Optional[bytes] = None
stats = {}
alert_log = collections.deque(maxlen=12)

# Mutable conf threshold — written by /set_conf, read by main loop
_conf_threshold = [0.35]


def update_frame(buf: bytes):
    """Thread-safe frame update from the inference loop."""
    global latest_frame
    with _lock:
        latest_frame = buf


def get_conf_threshold() -> float:
    return _conf_threshold[0]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream")
def stream():
    def generate():
        while True:
            with _lock:
                frame = latest_frame
            if frame is None:
                time.sleep(0.05)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.033)  # ~30 fps cap on stream consumer
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/stats")
def get_stats():
    return jsonify(stats)


@app.route("/alert_log")
def get_alert_log():
    return jsonify(list(alert_log))


@app.route("/set_conf")
def set_conf():
    try:
        v = float(request.args.get("val", 0.35))
        _conf_threshold[0] = max(0.10, min(0.90, v))
    except (ValueError, TypeError):
        pass
    return "", 204


_DOCS_DIR = Path(__file__).parent.parent.parent / "docs"


@app.route("/one-pager")
def one_pager():
    return send_from_directory(str(_DOCS_DIR), "one-pager.html")


@app.route("/media/<path:filename>")
def media(filename):
    return send_from_directory(str(_DOCS_DIR / "media"), filename)


def run_dashboard(host="0.0.0.0", port=5000):
    """Run Flask in a background thread. Call once."""
    print(f"🌐 Starting K9 Sentinel dashboard on http://{host}:{port}")
    app.run(host=host, port=port, threaded=True, debug=False)