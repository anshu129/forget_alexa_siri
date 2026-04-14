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
        self.device_index = config["audio"].get("device_index", None)

        self._running = False
        self._mic_thread: Optional[threading.Thread] = None
        self._process_thread: Optional[threading.Thread] = None
        self._audio_queue: queue.Queue = queue.Queue(maxsize=200)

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
        logger.info("🎙️  Pipeline started — listening...")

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
            chunk = indata[:, 0].copy()  # Mono
            try:
                self._audio_queue.put_nowait(chunk)
            except queue.Full:
                pass  # Drop if queue backed up

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_size,
                device=self.device_index,
                callback=callback,
            ):
                logger.info(f"🎤 Mic stream open (SR={self.sample_rate}, chunk={self.chunk_size})")
                while self._running:
                    time.sleep(0.05)
        except Exception as e:
            logger.error(f"Mic capture error: {e}")
            self._running = False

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
            self.emit_fn("vad_update", {"is_speech": is_speech, "probability": round(vad_prob, 3)})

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
        logger.info(f"🔥 Running AI for: '{event.text}'")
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
