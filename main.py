"""main.py — Entry point for the Intent-Based Audio AI System."""

import argparse
import logging
import os
import sys
import yaml
import colorlog
import threading

def setup_logging(level: str, log_file: str):
    os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
    handler = colorlog.StreamHandler()
    handler.setFormatter(colorlog.ColoredFormatter(
        "%(log_color)s%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
    ))
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        handlers=[handler, file_handler])


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Intent-Based Always-On Audio AI System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        # Full system with dashboard
  python main.py --no-dashboard         # Pipeline only (no web UI)
  python main.py --config config.yaml   # Custom config
  python main.py --list-devices         # List audio input devices
        """,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--no-dashboard", action="store_true", help="Run pipeline without web dashboard")
    parser.add_argument("--list-devices", action="store_true", help="List available audio devices and exit")
    parser.add_argument("--threshold", type=float, default=None, help="Override intent threshold (0.0–1.0)")
    parser.add_argument("--stt-model", default=None, choices=["tiny", "base", "small", "medium", "large"],
                        help="Override Whisper model size")
    parser.add_argument("--ai-backend", default=None, choices=["mock", "openai", "ollama"],
                        help="Override AI backend")
    args = parser.parse_args()

    # --- List audio devices ---
    if args.list_devices:
        import sounddevice as sd
        print("\nAvailable audio input devices:")
        print("-" * 50)
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                print(f"  [{i}] {dev['name']}  (SR={int(dev['default_samplerate'])}Hz)")
        print()
        sys.exit(0)

    # --- Load config ---
    config = load_config(args.config)

    # --- Apply CLI overrides ---
    if args.threshold is not None:
        config["intent"]["threshold"] = args.threshold
    if args.stt_model is not None:
        config["stt"]["model"] = args.stt_model
    if args.ai_backend is not None:
        config["ai"]["backend"] = args.ai_backend

    # --- Setup logging ---
    setup_logging(
        level=config["logging"]["level"],
        log_file=config["logging"]["log_file"],
    )
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("  Intent-Based Always-On Audio AI System")
    logger.info("=" * 60)
    logger.info(f"  STT Model   : {config['stt']['model']}")
    logger.info(f"  Intent Model: {config['intent']['model']}")
    logger.info(f"  Threshold   : {config['intent']['threshold']}")
    logger.info(f"  AI Backend  : {config['ai']['backend']}")
    logger.info("=" * 60)

    # --- Import pipeline & dashboard here (after path setup) ---
    from dashboard.app import set_pipeline, emit_to_dashboard, run_dashboard
    from core.pipeline import AudioPipeline

    # --- Build pipeline ---
    pipeline = AudioPipeline(config=config, emit_fn=emit_to_dashboard)
    set_pipeline(pipeline, config)

    # --- Start pipeline in background thread ---
    pipeline.start()

    if args.no_dashboard:
        logger.info("Running in headless mode (no dashboard). Press Ctrl+C to stop.")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            pipeline.stop()
    else:
        dash_cfg = config["dashboard"]
        logger.info(f"Dashboard: http://{dash_cfg['host']}:{dash_cfg['port']}")
        try:
            run_dashboard(
                host=dash_cfg["host"],
                port=dash_cfg["port"],
                debug=dash_cfg.get("debug", False),
            )
        except KeyboardInterrupt:
            logger.info("Shutting down...")
            pipeline.stop()


if __name__ == "__main__":
    main()
