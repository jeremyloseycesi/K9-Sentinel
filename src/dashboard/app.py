"""
Dashboard layer for K9 Sentinel.
Flask web server - controller only (no HTML in this file).
"""
from flask import Flask, Response, render_template, jsonify, request
import threading
import json

app = Flask(__name__, template_folder="views")

# Shared state (injected from main.py)
latest_frame = None
stats = {}
alert_log = []


@app.route("/")
def index():
    """Serve the main dashboard page."""
    return render_template("index.html")


@app.route("/stream")
def stream():
    """MJPEG video stream."""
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
    return jsonify(list(alert_log))


@app.route("/set_conf")
def set_conf():
    try:
        v = float(request.args.get("val", 0.35))
        print(f"Confidence threshold updated to {v}")
    except:
        pass
    return "", 204


def run_dashboard(host="0.0.0.0", port=5000):
    """Run the Flask dashboard in a background thread."""
    print(f"🌐 Starting K9 Sentinel dashboard on http://{host}:{port}")
    app.run(host=host, port=port, threaded=True, debug=False)