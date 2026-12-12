"""Per-node LiteLLM routing and NVIDIA Build environment normalization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class RoleModelConfig(BaseModel):
    """Model configuration for a single agent node role."""

    model: str
    temperature: float = 0.1
    max_tokens: int = 2048
    timeout_sec: int = 90
    max_retries: int = 2
    fallbacks: list[str] = Field(default_factory=list)
    api_base: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ModelRouter:
    """Loads configs/models.yaml and resolves role-to-LiteLLM parameters."""

    DEFAULT_MODEL = "nvidia_nim/meta/llama-3.3-70b-instruct"

    def __init__(
        self,
        config_path: str | Path | None = None,
        *,
        load_env: bool = True,
    ) -> None:
        if load_env:
            load_dotenv(override=False)
        self._sync_nvidia_env()

        raw_path = config_path or os.environ.get("AGENT_CONFIG_PATH", "./configs/models.yaml")
        self.config_path = Path(raw_path)
        self._defaults: dict[str, Any] = {}
        self._roles: dict[str, RoleModelConfig] = {}
        if self.config_path.exists():
            data = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
            self._defaults = data.get("defaults", {}) or {}
            for role_name, cfg in (data.get("roles", {}) or {}).items():
                merged = {**self._defaults, **(cfg or {})}
                self._roles[role_name] = RoleModelConfig.model_validate(merged)

    @staticmethod
    def _sync_nvidia_env() -> None:
        """Ensure NVIDIA_API_KEY works seamlessly with LiteLLM's NVIDIA_NIM_API_KEY."""
        nvidia_key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVIDIA_NIM_API_KEY")
        if nvidia_key:
            os.environ.setdefault("NVIDIA_NIM_API_KEY", nvidia_key)
            os.environ.setdefault("NVIDIA_API_KEY", nvidia_key)
        os.environ.setdefault("NVIDIA_NIM_API_BASE", "https://integrate.api.nvidia.com/v1")

    def get_role_config(self, role: str) -> RoleModelConfig:
        """Return RoleModelConfig for a node role, falling back to defaults."""
        if role in self._roles:
            return self._roles[role]
        return RoleModelConfig(model=self.DEFAULT_MODEL, **self._defaults)
