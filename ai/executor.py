"""
ai/executor.py
AI Execution Layer — handles triggered commands.

Supports three backends:
    mock   — Echo/demo mode (no API required)
    openai — OpenAI GPT models
    ollama — Local LLM via Ollama
"""

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


class AIExecutor:
    """
    Routes triggered text to the configured AI backend.
    Triggered only when DecisionEngine fires — not continuously.
    """

    def __init__(
        self,
        backend: str = "mock",
        mock_response: str = "I heard you and I'm ready to help!",
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-4o-mini",
        ollama_model: str = "llama3.1:latest",
        ollama_host: str = "http://localhost:11434",
        ollama_system_prompt: str = "You are a helpful assistant.",
        ollama_timeout: int = 120,
    ):
        self.backend = backend.lower()
        self.mock_response = mock_response
        self.openai_model = openai_model
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host
        self.ollama_system_prompt = ollama_system_prompt
        self.ollama_timeout = ollama_timeout

        if self.backend == "openai":
            self._init_openai(openai_api_key)
        elif self.backend == "ollama":
            self._init_ollama()

        logger.info(f"AI Executor ready (backend={self.backend})")

    def _init_openai(self, api_key: Optional[str]):
        try:
            import openai
            if api_key:
                openai.api_key = api_key
            self._openai = openai
            logger.info("OpenAI backend initialized.")
        except ImportError:
            logger.error("openai package not installed. Run: pip install openai")
            self.backend = "mock"

    def _init_ollama(self):
        try:
            import requests
            self._requests = requests
            logger.info(f"Ollama backend configured at {self.ollama_host}")
        except ImportError:
            logger.error("requests package not installed.")
            self.backend = "mock"

    def execute(self, text: str) -> dict:
        """
        Execute the AI action for the given triggered text.

        Args:
            text: The transcribed + classified command text

        Returns:
            dict with keys:
                - response (str): AI response
                - backend (str): which backend was used
                - duration_ms (float): time taken
        """
        logger.info(f"AI Execute [{self.backend}]: '{text}'")
        start = time.time()

        if self.backend == "openai":
            response = self._run_openai(text)
        elif self.backend == "ollama":
            response = self._run_ollama(text)
        else:
            response = self._run_mock(text)

        duration_ms = (time.time() - start) * 1000
        logger.info(f"AI Response [{duration_ms:.0f}ms]: '{response[:80]}'")

        return {
            "response": response,
            "backend": self.backend,
            "duration_ms": duration_ms,
            "input_text": text,
        }

    def _run_mock(self, text: str) -> str:
        """Mock backend — echoes a canned response."""
        time.sleep(0.1)  # Simulate tiny latency
        return f"[MOCK] Received: \"{text}\" — {self.mock_response}"

    def _run_openai(self, text: str) -> str:
        try:
            response = self._openai.chat.completions.create(
                model=self.openai_model,
                messages=[
                    {"role": "system", "content": "You are a helpful voice assistant."},
                    {"role": "user", "content": text},
                ],
                max_tokens=200,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI error: {e}")
            return f"[Error] {e}"

    def _run_ollama(self, text: str) -> str:
        try:
            resp = self._requests.post(
                f"{self.ollama_host}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": [
                        {"role": "system", "content": self.ollama_system_prompt},
                        {"role": "user", "content": text}
                    ],
                    "stream": False,
                },
                timeout=self.ollama_timeout,
            )
            if resp.status_code != 200:
                logger.error("Ollama HTTP %s: %s", resp.status_code, resp.text[:400])
                return f"[Ollama HTTP {resp.status_code}] {resp.text[:200]}"

            payload = resp.json()
            if "error" in payload:
                logger.error("Ollama API error: %s", payload.get("error"))
                return f"[Ollama error] {payload.get('error')}"

            message = payload.get("message", {}) or {}
            content = (message.get("content") or "").strip()
            if content:
                return content

            logger.error("Ollama empty response payload: %s", str(payload)[:400])
            return "[Ollama] Empty response payload."
        except Exception as e:
            logger.error(f"Ollama error: {e}")
            return f"[Error] {e}"
