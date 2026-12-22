"""Server settings, read from the environment or a .env file."""

from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_TOKEN_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,  # errors are printed at start-up and must not show tokens
    )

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

    auth_tokens: SecretStr = SecretStr("")
    """Bearer tokens, separated by commas: one per client, so each can be revoked alone.
    Unset means no authentication."""

    @field_validator("auth_tokens")
    @classmethod
    def _tokens_are_strong(cls, value: SecretStr) -> SecretStr:
        # Anything set but unusable is an error: never fall back to running without a check.
        for token in _split(value) if value.get_secret_value() else ():
            if len(token) < MIN_TOKEN_LENGTH or not token.isascii() or " " in token:
                raise ValueError(
                    f"each token needs at least {MIN_TOKEN_LENGTH} ASCII characters and no spaces; "
                    "make one with `openssl rand -hex 32`"
                )
        return value

    @property
    def tokens(self) -> tuple[str, ...]:
        return _split(self.auth_tokens) if self.auth_tokens.get_secret_value() else ()


def _split(value: SecretStr) -> tuple[str, ...]:
    return tuple(token.strip() for token in value.get_secret_value().split(","))
