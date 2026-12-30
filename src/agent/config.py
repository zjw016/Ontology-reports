"""LLM configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: str | Path | None = None) -> None:
    """Load .env without overriding existing environment variables."""
    env_file = Path(path) if path else Path.cwd() / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass
class LLMConfig:
    api_key: str = ""
    base_url: str = ""
    model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> LLMConfig:
        load_dotenv()
        return cls(
            api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip(),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def describe(self) -> str:
        if not self.enabled:
            return "rule engine (OPENAI_API_KEY not set)"
        base = self.base_url or "https://api.openai.com/v1"
        return f"LLM ({self.model} @ {base})"

    def require(self) -> None:
        if not self.enabled:
            raise RuntimeError(
                "LLM is not configured. Set OPENAI_API_KEY:\n"
                "  1. Create a .env file in the project root (see .env.example)\n"
                "  2. Or PowerShell: $env:OPENAI_API_KEY = \"sk-...\"\n"
                "  3. Then: uv run traffic-agent output/your.ttl --llm"
            )

    def create_client(self):
        import uuid

        from openai import OpenAI

        kwargs: dict = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        timeout = os.environ.get("OPENAI_TIMEOUT", "600")
        kwargs["timeout"] = float(timeout)
        # OpenCode Go routing requires a sticky session header.
        base = (self.base_url or "").lower()
        if "opencode.ai" in base:
            session = os.environ.get("OPENCODE_SESSION", "").strip() or str(uuid.uuid4())
            kwargs["default_headers"] = {
                "x-opencode-session": session,
                "User-Agent": "okgm-lab-grading/1.0",
            }
        return OpenAI(**kwargs)
