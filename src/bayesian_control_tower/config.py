"""Server settings, read from the environment or a .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # What the server learns from. Both are required.
    traces_path: Path
    families_path: Path

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    public_url: str = "http://localhost:8000"
    """Where clients reach this server; published in the agent card."""

    explainer_model: str | None = None
    """Any model name ADK or LiteLLM accepts, passed on as is. Unset means no LLM is used."""
