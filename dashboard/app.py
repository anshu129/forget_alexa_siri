"""
dashboard/app.py
Flask + SocketIO real-time dashboard server.
Emits pipeline events to the browser in real time.
"""

import logging
import yaml
import os
import sys

from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)

app = Flask(__name__)
is_windows = os.name == "nt"
# eventlet can be unstable on Windows with frequent reconnects.
# Use threading mode there for more predictable Socket.IO behavior.
socketio = SocketIO(
    app,
    cors_allowed_origins="*",
    async_mode="threading" if is_windows else "eventlet",
    ping_timeout=30,
    ping_interval=10,
)

# Global pipeline reference (set by main.py)
_pipeline = None
_config = None


def set_pipeline(pipeline, config):
    global _pipeline, _config
    _pipeline = pipeline
    _config = config


def emit_to_dashboard(event_name: str, data: dict):
    """Emit a real-time event to all connected dashboard clients."""
    socketio.emit(event_name, data)


# ------------------------------------------------------------------ #
#  HTTP Routes
# ------------------------------------------------------------------ #

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    """Return current pipeline status."""
    running = _pipeline is not None and _pipeline._running
    return jsonify({
        "running": running,
        "config": {
            "stt_model": _config["stt"]["model"] if _config else "unknown",
            "intent_model": _config["intent"]["model"] if _config else "unknown",
            "threshold": _config["intent"]["threshold"] if _config else 0.72,
            "ai_backend": _config["ai"]["backend"] if _config else "mock",
        } if _config else {},
    })


@app.route("/api/decisions")
def decisions():
    """Return recent decisions from the DB."""
    if _pipeline and _pipeline.decision_engine:
        rows = _pipeline.decision_engine.get_recent_decisions(limit=50)
        return jsonify({"decisions": rows})
    return jsonify({"decisions": []})


@app.route("/api/config")
def get_config():
    if _config:
        return jsonify(_config)
    return jsonify({})


# ------------------------------------------------------------------ #
#  SocketIO Events
# ------------------------------------------------------------------ #

@socketio.on("connect")
def on_connect():
    logger.info("Dashboard client connected.")
    socketio.emit("system_message", {"message": "Connected to pipeline dashboard."})


@socketio.on("disconnect")
def on_disconnect():
    logger.info("Dashboard client disconnected.")


@socketio.on("set_threshold")
def on_set_threshold(data):
    """Allow live threshold tuning from dashboard."""
    global _pipeline
    new_threshold = float(data.get("threshold", 0.72))
    if _pipeline:
        _pipeline.decision_engine.threshold = new_threshold
        logger.info(f"Threshold updated to {new_threshold}")
        socketio.emit("system_message", {"message": f"Threshold set to {new_threshold}"})


def run_dashboard(host="127.0.0.1", port=5000, debug=False):
    logger.info(f"Starting dashboard at http://{host}:{port}")
    socketio.run(app, host=host, port=port, debug=debug)
