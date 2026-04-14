"""
core/pipeline.py
Async pipeline orchestrator — ties all components together.

Flow:
    MicCapture thread → VAD → RollingBuffer → (on silence) STT → Intent → Decision → AI
    Each stage emits events via socketio for live dashboard updates.
"""

import threading
import queue
import logging
import time
import numpy as np
import sounddevice as sd
from typing import Optional, Callable

from core.vad import SileroVAD
from core.buffer import RollingAudioBuffer
from core.stt import WhisperSTT
from core.intent import ZeroShotIntentClassifier
from core.decision import DecisionEngine, DecisionEvent
from ai.executor import AIExecutor

logger = logging.getLogger(__name__)


class AudioPipeline:
    """
    Full end-to-end intent pipeline.

    Architecture:
        [MicThread] --(raw chunks)--> [VAD Filter]
                                           |
                                    [RollingBuffer]
                                           |
                               (silence detected / flush)
                                           |
                                    [Whisper STT]
                                           |
                                  [ZeroShot Intent]
                                           |
                                  [Decision Engine]
                                           |
                              (if triggered) [AI Executor]
    """

    def __init__(self, config: dict, emit_fn: Optional[Callable] = None):
        """
        Args:
            config: Loaded config.yaml dict
            emit_fn: Function to call with (event_name, data) for dashboard
        """
        self.config = config
        self.emit_fn = emit_fn or (lambda name, data: None)

        self.sample_rate = config["audio"]["sample_rate"]
        self.chunk_size = config["audio"]["chunk_size"]
        self.channels = config["audio"].get("channels", 1)
        self.device_index = config["audio"].get("device_index", None)

        self._running = False
        self._mic_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue(maxsize=200)
        self._near_silent_chunks = 0
        self._audio_health_warned = False

        logger.info("Initializing pipeline components...")

        # --- VAD ---
        self.vad = SileroVAD(
            threshold=config["vad"]["threshold"],
            sample_rate=self.sample_rate,
        )

        # --- Rolling Buffer ---
        self.buffer = RollingAudioBuffer(
            window_seconds=config["buffer"]["window_seconds"],
            sample_rate=self.sample_rate,
            max_silence_before_flush=config["buffer"]["max_silence_before_flush"],
        )

        # --- STT ---
        self.stt = WhisperSTT(
            model_name=config["stt"]["model"],
            language=config["stt"].get("language"),
            fp16=config["stt"].get("fp16", False),
        )

        # --- Intent Classifier ---
        self.intent_classifier = ZeroShotIntentClassifier(
            model_name=config["intent"]["model"],
            candidate_labels=config["intent"]["candidate_labels"],
            multi_label=config["intent"].get("multi_label", False),
        )

        # --- Decision Engine ---
        self.decision_engine = DecisionEngine(
            trigger_label=config["intent"]["trigger_label"],
            threshold=config["intent"]["threshold"],
            cooldown_seconds=config["decision"]["cooldown_seconds"],
            log_to_db=config["decision"]["log_to_db"],
            db_path=config["decision"]["db_path"],
            on_trigger=self._on_trigger_fired,
        )

        # --- AI Executor ---
        ai_cfg = config["ai"]
        self.ai_executor = AIExecutor(
            backend=ai_cfg["backend"],
            mock_response=ai_cfg.get("mock_response", "Ready!"),
            openai_model=ai_cfg.get("openai_model", "gpt-4o-mini"),
            ollama_model=ai_cfg.get("ollama_model", "llama3.1:latest"),
            ollama_host=ai_cfg.get("ollama_host", "http://localhost:11434"),
            ollama_system_prompt=ai_cfg.get(
                "ollama_system_prompt",
                "You are a helpful, concise voice assistant. "
                "Respond clearly and briefly since your responses will be spoken aloud. "
                "Keep responses under 2-3 sentences unless the user asks for detail."
            ),
            ollama_timeout=ai_cfg.get("ollama_timeout", 120),
        )

        logger.info("Pipeline initialized. Ready to start.")

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    def start(self):
        """Start the pipeline (non-blocking — spawns threads)."""
        if self._running:
            logger.warning("Pipeline already running.")
            return

        self._running = True
        self.vad.reset_states()
        self.buffer.clear()

        self._mic_thread = threading.Thread(target=self._mic_capture_loop, daemon=True, name="MicCapture")
        self._process_thread = threading.Thread(target=self._process_loop, daemon=True, name="ProcessLoop")

        self._mic_thread.start()
        self._process_thread.start()
        logger.info("Pipeline started - listening...")

    def stop(self):
        """Gracefully stop the pipeline."""
        self._running = False
        logger.info("Pipeline stopped.")
        self.decision_engine.close()

    # ------------------------------------------------------------------ #
    #  Mic Capture Thread
    # ------------------------------------------------------------------ #

    def _mic_capture_loop(self):
        """Continuously reads audio from the microphone and pushes to queue."""
        def callback(indata, frames, time_info, status):
            if status:
                logger.warning(f"Mic status: {status}")
            # Build a mono chunk robustly across devices/channels.
            if indata.ndim == 2 and indata.shape[1] > 1:
                chunk = np.mean(indata, axis=1, dtype=np.float32)
            else:
                chunk = indata[:, 0].astype(np.float32, copy=True)
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass  # Drop if queue backed up

        # Try configured device first, then default, then other valid input devices.
        # This avoids startup failure when a stale/broken device index is configured.
        candidate_devices = self._candidate_input_devices()
        open_errors = []

        for device in candidate_devices:
            if not self._running:
                return

            try:
                with sd.InputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="float32",
                    blocksize=self.chunk_size,
                    device=device,
                    callback=callback,
                ):
                    selected = sd.query_devices(device, "input") if device is not None else sd.query_devices(kind="input")
                    logger.info(
                        "Mic stream open (device=%s, SR=%s, chunk=%s)",
                        selected["name"],
                        self.sample_rate,
                        self.chunk_size,
                    )
                    while self._running:
                        time.sleep(0.05)
                    return
            except Exception as e:
                open_errors.append((device, str(e)))
                logger.warning("Failed to open input device %s: %s", device, e)

        logger.error("Mic capture error: unable to open any input device.")
        for device, err in open_errors:
            logger.error("  device=%s -> %s", device, err)
        logger.error("Run `python main.py --list-devices` and set a valid `audio.device_index` in config.yaml.")
        self._running = False

    def _candidate_input_devices(self):
        """Return ordered list of input devices to attempt opening."""
        candidates = []
        seen = set()

        def add(device):
            key = "default" if device is None else int(device)
            if key not in seen:
                seen.add(key)
                candidates.append(device)

        # 1) Configured device (if provided)
        if self.device_index is not None:
            add(self.device_index)
        # 2) System default input device
        add(None)
        # 3) All remaining devices with input channels
        for idx, dev in enumerate(sd.query_devices()):
            if dev.get("max_input_channels", 0) > 0:
                add(idx)

        return candidates

    # ------------------------------------------------------------------ #
    #  Processing Thread
    # ------------------------------------------------------------------ #

    def _process_loop(self):
        """Main processing loop: VAD → Buffer → STT → Intent → Decision."""
        consecutive_speech_chunks = 0

        while self._running:
            try:
                chunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                # Check if we should flush the buffer due to long silence
                if self.buffer.has_audio() and self.buffer.should_flush():
                    self._flush_and_classify()
                continue

            # --- VAD ---
            is_speech, vad_prob = self.vad.is_speech(chunk)
            # RMS gives a direct microphone loudness signal (0.0-1.0).
            # We emit both VAD probability and audio level so the dashboard can
            # show responsive sound activity instead of only speech confidence.
            rms_level = float(np.sqrt(np.mean(np.square(chunk)))) if len(chunk) else 0.0
            rms_level = min(max(rms_level, 0.0), 1.0)

            # Audio health monitor:
            # if incoming chunks stay near-silent for ~5s, likely wrong/muted input.
            near_silence_threshold = 1e-4
            chunks_for_health_window = max(1, int((self.sample_rate / self.chunk_size) * 5))
            if rms_level < near_silence_threshold:
                self._near_silent_chunks += 1
                if self._near_silent_chunks >= chunks_for_health_window and not self._audio_health_warned:
                    logger.warning(
                        "Mic input appears near-silent for >5s (rms=%.6f). "
                        "Check OS mic permissions, input mute, and selected device.",
                        rms_level,
                    )
                    self._audio_health_warned = True
            else:
                if self._audio_health_warned:
                    logger.info("Mic input recovered (rms=%.6f).", rms_level)
                self._near_silent_chunks = 0
                self._audio_health_warned = False

            self.emit_fn("vad_update", {
                "is_speech": is_speech,
                "probability": round(vad_prob, 3),
                "audio_level": round(rms_level, 3),
            })

            # --- Buffer ---
            self.buffer.add_chunk(chunk, is_speech=is_speech)

            if is_speech:
                consecutive_speech_chunks += 1
            else:
                consecutive_speech_chunks = 0

            # Flush if silence detected after speech
            if self.buffer.has_audio() and self.buffer.should_flush():
                self._flush_and_classify()

    def _flush_and_classify(self):
        """Pull audio from buffer → STT → Intent → Decision."""
        audio = self.buffer.get_audio()
        self.buffer.clear()

        if len(audio) < self.sample_rate * 0.5:  # Skip if < 0.5s
            return

        logger.debug(f"Flushing {len(audio)/self.sample_rate:.1f}s of audio...")

        # --- STT ---
        stt_result = self.stt.transcribe(audio)
        text = stt_result["text"]

        self.emit_fn("transcription", {
            "text": text,
            "language": stt_result["language"],
            "duration_ms": round(stt_result["duration_ms"], 1),
        })

        if not text.strip():
            logger.debug("Empty transcription, skipping intent.")
            return

        # --- Intent ---
        intent_result = self.intent_classifier.classify(text)
        self.emit_fn("intent_scores", {
            "text": text,
            "scores": {k: round(v, 3) for k, v in intent_result["scores"].items()},
            "top_label": intent_result["top_label"],
            "top_score": round(intent_result["top_score"], 3),
            "duration_ms": round(intent_result["duration_ms"], 1),
        })

        # --- Decision ---
        decision = self.decision_engine.evaluate(intent_result)
        self.emit_fn("decision", {
            "triggered": decision.triggered,
            "reason": decision.reason,
            "text": decision.text,
            "top_label": decision.top_label,
            "top_score": round(decision.top_score, 3),
        })

    def _on_trigger_fired(self, event: DecisionEvent):
        """Called by DecisionEngine when a trigger fires."""
        logger.info(f"Running AI for: '{event.text}'")
        self.emit_fn("trigger_fired", {
            "text": event.text,
            "score": round(event.top_score, 3),
        })

        # Run AI in a separate thread so it doesn't block the pipeline
        def _run():
            result = self.ai_executor.execute(event.text)
            self.emit_fn("ai_response", {
                "input": event.text,
                "response": result["response"],
                "backend": result["backend"],
                "duration_ms": round(result["duration_ms"], 1),
            })

        threading.Thread(target=_run, daemon=True).start()
