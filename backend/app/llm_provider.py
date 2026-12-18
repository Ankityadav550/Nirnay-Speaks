from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import groq as groq_sdk
import httpx
from dotenv import load_dotenv

from .config import ML_SERVICE_DIR

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

DEFAULT_API_KEY_ENV_BY_PROVIDER = {
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "LLM_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama": "",
}

DEFAULT_BASE_URL_BY_PROVIDER = {
    "groq": "https://api.groq.com",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama": "http://127.0.0.1:11434",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
}

DEFAULT_MODEL_BY_PROVIDER = {
    "groq": DEFAULT_GROQ_MODEL,
    "openai": "gpt-4o-mini",
    "openrouter": "openai/gpt-4o-mini",
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-3-5-haiku-latest",
    "ollama": "llama3.1:8b",
}

_SECRET_PATTERNS = [
    re.compile(r"gsk_[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
]


def _sanitize_error_message(message: str, api_key: Optional[str] = None) -> str:
    cleaned = str(message or "").strip()
    if api_key and len(api_key) >= 4:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned[:300]


@dataclass(frozen=True)
class LlmConfig:
    provider: str
    model: str
    api_base_url: str
    api_key_env_var: str
    temperature: float
    max_tokens: int
    timeout_seconds: float

    @classmethod
    def from_env(cls, reload_dotenv: bool = False) -> "LlmConfig":
        if reload_dotenv:
            load_dotenv(dotenv_path=ML_SERVICE_DIR / ".env", override=False)

        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        model = os.getenv("LLM_MODEL", "").strip()

        # Auto-infer only when LLM_PROVIDER was left completely blank
        if not provider:
            if os.getenv("GROQ_API_KEY"):
                provider = "groq"
            elif os.getenv("OPENAI_API_KEY"):
                provider = "openai"
            elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                provider = "gemini"
            elif os.getenv("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif os.getenv("OPENROUTER_API_KEY"):
                provider = "openrouter"
            elif os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_MODEL"):
                provider = "ollama"

        if not model:
            if provider == "ollama":
                model = os.getenv("OLLAMA_MODEL", DEFAULT_MODEL_BY_PROVIDER["ollama"]).strip()
            else:
                model = DEFAULT_MODEL_BY_PROVIDER.get(provider, "unconfigured")

        key_env = os.getenv("LLM_API_KEY_ENV", "").strip()
        if not key_env:
            if provider == "gemini" and not os.getenv("GEMINI_API_KEY") and os.getenv("GOOGLE_API_KEY"):
                key_env = "GOOGLE_API_KEY"
            else:
                key_env = DEFAULT_API_KEY_ENV_BY_PROVIDER.get(provider, "LLM_API_KEY")

        base_url = os.getenv("LLM_API_BASE", "").strip()
        if not base_url and provider == "ollama":
            base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL_BY_PROVIDER["ollama"]).strip()
        if not base_url:
            base_url = DEFAULT_BASE_URL_BY_PROVIDER.get(provider, "")

        return cls(
            provider=provider or "unconfigured",
            model=model or "unconfigured",
            api_base_url=base_url.rstrip("/"),
            api_key_env_var=key_env,
            temperature=max(0.0, min(float(os.getenv("LLM_TEMPERATURE", "0.2")), 1.0)),
            max_tokens=max(256, min(int(os.getenv("LLM_MAX_TOKENS", "1800")), 4096)),
            timeout_seconds=max(5.0, min(float(os.getenv("LLM_TIMEOUT_SECONDS", "60")), 180.0)),
        )

    def resolve_api_key_with_source(self) -> Tuple[Optional[str], Optional[str]]:
        """
        Resolve credential strictly server-side.
        For Groq: checks custom LLM_API_KEY_ENV / GROQ_API_KEY first, then backward-compatible LLM_API_KEY.
        """
        if self.api_key_env_var:
            primary = os.getenv(self.api_key_env_var, "").strip()
            if primary:
                return primary, self.api_key_env_var
        if self.provider == "groq":
            dedicated = os.getenv("GROQ_API_KEY", "").strip()
            if dedicated:
                return dedicated, "GROQ_API_KEY"
            legacy = os.getenv("LLM_API_KEY", "").strip()
            if legacy:
                return legacy, "LLM_API_KEY"
        return None, None

    def resolve_api_key(self) -> Optional[str]:
        val, _ = self.resolve_api_key_with_source()
        return val


class ProviderUnavailableError(RuntimeError):
    """Raised when an LLM provider is unconfigured, unreachable, rate-limited, or errors."""

    def __init__(self, message: str, category: str = "provider_unavailable") -> None:
        super().__init__(message)
        self.category = category


class BaseLlmProvider:
    provider_name: str = "base"
    model_name: str = "unknown"
    _connection_status: str = "not_configured"
    _last_error_category: Optional[str] = None
    _last_error_message: Optional[str] = None
    _last_usage: Optional[Dict[str, int]] = None

    def get_last_usage(self) -> Optional[Dict[str, int]]:
        return dict(self._last_usage) if self._last_usage else None

    def is_available(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def test_connection(self) -> Dict[str, Any]:
        avail, reason = self.is_available()
        if not avail:
            self._connection_status = "not_configured"
            return {
                "success": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "connectionStatus": "not_configured",
                "lastErrorCategory": "not_configured",
                "message": reason,
                "latencyMs": None,
            }

        started = time.perf_counter()
        try:
            raw = self.generate_json(
                "Return valid JSON only. No explanations or extra keys outside status and service.",
                'Return strictly this JSON object: {"status": "ok", "service": "nirnay_llm_probe"}',
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
            parsed = json.loads(re.sub(r"^```(?:json)?|```$", "", str(raw or "").strip(), flags=re.I).strip())
            if not isinstance(parsed, dict) or "status" not in parsed:
                raise ValueError("Model returned JSON without expected 'status' field.")
            self._connection_status = "connection_verified"
            self._last_error_category = None
            self._last_error_message = None
            return {
                "success": True,
                "provider": self.provider_name,
                "model": self.model_name,
                "connectionStatus": "connection_verified",
                "lastErrorCategory": None,
                "message": f"Connection verified with {self.provider_name} ({self.model_name}).",
                "latencyMs": elapsed_ms,
            }
        except ProviderUnavailableError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = exc.category
            self._last_error_message = str(exc)
            return {
                "success": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "connectionStatus": "connection_failed",
                "lastErrorCategory": exc.category,
                "message": str(exc),
                "latencyMs": round((time.perf_counter() - started) * 1000.0, 1),
            }
        except Exception as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "invalid_response"
            self._last_error_message = _sanitize_error_message(str(exc))
            return {
                "success": False,
                "provider": self.provider_name,
                "model": self.model_name,
                "connectionStatus": "connection_failed",
                "lastErrorCategory": "invalid_response",
                "message": f"Provider test returned malformed output: {self._last_error_message}",
                "latencyMs": round((time.perf_counter() - started) * 1000.0, 1),
            }

    def public_status(self) -> Dict[str, Any]:
        avail, reason = self.is_available()
        if not avail:
            conn_status = "not_configured"
        elif self._connection_status in ("connection_verified", "connection_failed"):
            conn_status = self._connection_status
        else:
            conn_status = "configured"
        return {
            "configured": avail,
            "available": avail,
            "provider": self.provider_name,
            "model": self.model_name,
            "apiKeyPresent": avail and self.provider_name != "ollama",
            "connectionStatus": conn_status,
            "lastErrorCategory": self._last_error_category,
            "reason": reason,
        }


class UnconfiguredLlmProvider(BaseLlmProvider):
    def __init__(self, reason: Optional[str] = None, provider_label: str = "unconfigured") -> None:
        self.provider_name = provider_label
        self.model_name = "none"
        self._connection_status = "not_configured"
        self._reason = reason or (
            "No LLM provider credentials or local Ollama runtime are configured. "
            "Configure LLM_PROVIDER=groq and GROQ_API_KEY in backend/.env."
        )

    def is_available(self) -> Tuple[bool, str]:
        return False, self._reason

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        raise ProviderUnavailableError(self._reason, category="not_configured")


class GroqLlmProvider(BaseLlmProvider):
    """Official Groq SDK client targeting Groq's OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: LlmConfig, client_factory: Optional[Any] = None) -> None:
        self.config = config
        self.provider_name = "groq"
        self.model_name = config.model
        self._client_factory = client_factory
        self._client = None
        self._client_lock = threading.Lock()
        self._connection_status = "configured" if self.is_available()[0] else "not_configured"

    def is_available(self) -> Tuple[bool, str]:
        api_key, key_source = self.config.resolve_api_key_with_source()
        if not api_key:
            return False, "GROQ_API_KEY (or fallback LLM_API_KEY) is not set in backend/.env."
        if not self.config.model or self.config.model == "unconfigured":
            return False, "LLM_MODEL is not configured for Groq."
        return True, f"Groq configured with server credentials for model {self.config.model}."

    def _get_client(self):
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            api_key = self.config.resolve_api_key()
            if not api_key:
                raise ProviderUnavailableError("GROQ_API_KEY is not configured.", category="not_configured")
            if self._client_factory is not None:
                self._client = self._client_factory(
                    api_key=api_key,
                    base_url=self.config.api_base_url or "https://api.groq.com",
                    timeout=self.config.timeout_seconds,
                )
            else:
                self._client = groq_sdk.Groq(
                    api_key=api_key,
                    base_url=self.config.api_base_url or "https://api.groq.com",
                    timeout=self.config.timeout_seconds,
                    max_retries=0,
                )
            return self._client

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        avail, reason = self.is_available()
        if not avail:
            self._connection_status = "not_configured"
            self._last_error_category = "not_configured"
            raise ProviderUnavailableError(reason, category="not_configured")

        api_key = self.config.resolve_api_key()
        client = self._get_client()

        try:
            completion = client.chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = completion.choices[0].message.content
            if not content or not str(content).strip():
                raise ValueError("Groq returned empty completion content.")
            usage = getattr(completion, "usage", None)
            if usage is not None:
                self._last_usage = {
                    "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
                    "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
                }
            else:
                self._last_usage = None
            self._connection_status = "connection_verified"
            self._last_error_category = None
            return str(content)
        except groq_sdk.AuthenticationError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "auth_error"
            raise ProviderUnavailableError(
                "Groq authentication failed (invalid or revoked GROQ_API_KEY).",
                category="auth_error",
            ) from exc
        except groq_sdk.RateLimitError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "rate_limit"
            raise ProviderUnavailableError(
                "Groq API rate limit exceeded. Wait briefly before retrying.",
                category="rate_limit",
            ) from exc
        except groq_sdk.APITimeoutError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "timeout"
            raise ProviderUnavailableError(
                f"Groq request timed out after {self.config.timeout_seconds:.0f}s.",
                category="timeout",
            ) from exc
        except groq_sdk.APIConnectionError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "connection_error"
            raise ProviderUnavailableError(
                "Unable to connect to the Groq API endpoint.",
                category="connection_error",
            ) from exc
        except groq_sdk.APIStatusError as exc:
            safe_detail = _sanitize_error_message(getattr(exc, "message", str(exc)), api_key)
            status_code = getattr(exc, "status_code", 500)
            lower = safe_detail.lower()
            is_model_err = status_code in (400, 404) and ("model" in lower or "not found" in lower or "decommissioned" in lower)
            cat = "model_unsupported" if is_model_err else "api_error"
            self._connection_status = "connection_failed"
            self._last_error_category = cat
            msg = (
                f"Configured Groq model '{self.config.model}' was rejected by Groq API ({status_code})."
                if is_model_err
                else f"Groq API error (HTTP {status_code}): {safe_detail}"
            )
            raise ProviderUnavailableError(msg, category=cat) from exc
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "invalid_response"
            raise ValueError("Groq response payload was missing expected message content.") from exc

    def public_status(self) -> Dict[str, Any]:
        base = super().public_status()
        _, key_source = self.config.resolve_api_key_with_source()
        base["apiKeyPresent"] = bool(key_source)
        return base


class OpenAICompatibleLlmProvider(BaseLlmProvider):
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self.provider_name = config.provider
        self.model_name = config.model
        self._connection_status = "configured" if self.is_available()[0] else "not_configured"

    def is_available(self) -> Tuple[bool, str]:
        if not self.config.api_base_url:
            return False, "LLM_API_BASE is not set for OpenAI-compatible provider."
        if not self.config.resolve_api_key():
            return False, f"API key environment variable '{self.config.api_key_env_var}' is not set."
        if not self.config.model or self.config.model == "unconfigured":
            return False, "LLM_MODEL is not configured."
        return True, "Provider configured."

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        avail, reason = self.is_available()
        if not avail:
            raise ProviderUnavailableError(reason, category="not_configured")
        api_key = self.config.resolve_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(f"{self.config.api_base_url}/chat/completions", headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "timeout"
            raise ProviderUnavailableError("LLM request timed out.", category="timeout") from exc
        except httpx.RequestError as exc:
            self._connection_status = "connection_failed"
            self._last_error_category = "connection_error"
            raise ProviderUnavailableError(f"LLM endpoint unreachable: {type(exc).__name__}", category="connection_error") from exc

        if resp.status_code >= 400:
            self._connection_status = "connection_failed"
            cat = "auth_error" if resp.status_code in (401, 403) else "rate_limit" if resp.status_code == 429 else "api_error"
            self._last_error_category = cat
            raise ProviderUnavailableError(f"LLM provider returned HTTP {resp.status_code}.", category=cat)

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
            self._connection_status = "connection_verified"
            self._last_error_category = None
            return content
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response missing expected choices[0].message.content payload.") from exc


class OllamaLlmProvider(BaseLlmProvider):
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self.provider_name = "ollama"
        self.model_name = config.model

    def is_available(self) -> Tuple[bool, str]:
        if not self.config.api_base_url:
            return False, "OLLAMA_BASE_URL / LLM_API_BASE is missing."
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.config.api_base_url}/api/tags")
            if resp.status_code == 200:
                return True, "Local Ollama server reachable."
            return False, f"Ollama returned HTTP {resp.status_code}."
        except Exception:
            return False, f"Local Ollama server is not reachable at {self.config.api_base_url}."

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.config.model,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(f"{self.config.api_base_url}/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError("Local Ollama generation timed out.", category="timeout") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"Local Ollama server unreachable: {type(exc).__name__}", category="connection_error") from exc

        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"Ollama returned HTTP {resp.status_code}.", category="api_error")
        data = resp.json()
        self._connection_status = "connection_verified"
        return data.get("message", {}).get("content", "")

    def public_status(self) -> Dict[str, Any]:
        base = super().public_status()
        base["apiKeyPresent"] = False
        return base


class GeminiLlmProvider(BaseLlmProvider):
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self.provider_name = "gemini"
        self.model_name = config.model

    def is_available(self) -> Tuple[bool, str]:
        if not self.config.resolve_api_key():
            return False, f"API key environment variable '{self.config.api_key_env_var}' is not set."
        if not self.config.model or self.config.model == "unconfigured":
            return False, "Gemini model name is not configured."
        return True, "Gemini provider configured."

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        avail, reason = self.is_available()
        if not avail:
            raise ProviderUnavailableError(reason, category="not_configured")
        api_key = self.config.resolve_api_key()
        url = f"{self.config.api_base_url}/models/{self.config.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(url, headers={"x-goog-api-key": api_key}, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError("Gemini API request timed out.", category="timeout") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"Gemini endpoint unreachable: {type(exc).__name__}", category="connection_error") from exc

        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"Gemini API returned HTTP {resp.status_code}.", category="api_error")
        data = resp.json()
        try:
            self._connection_status = "connection_verified"
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Gemini response missing expected candidate text.") from exc


class AnthropicLlmProvider(BaseLlmProvider):
    def __init__(self, config: LlmConfig) -> None:
        self.config = config
        self.provider_name = "anthropic"
        self.model_name = config.model

    def is_available(self) -> Tuple[bool, str]:
        if not self.config.resolve_api_key():
            return False, f"API key environment variable '{self.config.api_key_env_var}' is not set."
        return True, "Anthropic provider configured."

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        avail, reason = self.is_available()
        if not avail:
            raise ProviderUnavailableError(reason, category="not_configured")
        api_key = self.config.resolve_api_key()
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        try:
            with httpx.Client(timeout=self.config.timeout_seconds) as client:
                resp = client.post(f"{self.config.api_base_url}/messages", headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError("Anthropic request timed out.", category="timeout") from exc
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"Anthropic endpoint unreachable: {type(exc).__name__}", category="connection_error") from exc

        if resp.status_code >= 400:
            raise ProviderUnavailableError(f"Anthropic API returned HTTP {resp.status_code}.", category="api_error")
        data = resp.json()
        try:
            blocks = data["content"]
            self._connection_status = "connection_verified"
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise ValueError("Anthropic response missing text content.") from exc


_PROVIDER_LOCK = threading.Lock()
_CACHED_FINGERPRINT: Optional[Tuple[Any, ...]] = None
_CACHED_PROVIDER: Optional[BaseLlmProvider] = None


def _build_provider_from_config(cfg: LlmConfig) -> BaseLlmProvider:
    if cfg.provider == "groq":
        return GroqLlmProvider(cfg)
    if cfg.provider in ("openai", "openai_compatible", "openrouter"):
        return OpenAICompatibleLlmProvider(cfg)
    if cfg.provider == "ollama":
        return OllamaLlmProvider(cfg)
    if cfg.provider == "gemini":
        return GeminiLlmProvider(cfg)
    if cfg.provider == "anthropic":
        return AnthropicLlmProvider(cfg)
    return UnconfiguredLlmProvider()


def get_llm_provider(config: Optional[LlmConfig] = None) -> BaseLlmProvider:
    global _CACHED_FINGERPRINT, _CACHED_PROVIDER
    if config is not None:
        return _build_provider_from_config(config)

    cfg = LlmConfig.from_env()
    raw_key = cfg.resolve_api_key()
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12] if raw_key else ""
    fp = (
        cfg.provider,
        cfg.model,
        cfg.api_base_url,
        cfg.api_key_env_var,
        cfg.temperature,
        cfg.max_tokens,
        cfg.timeout_seconds,
        key_hash,
    )
    with _PROVIDER_LOCK:
        if _CACHED_PROVIDER is None or _CACHED_FINGERPRINT != fp:
            _CACHED_PROVIDER = _build_provider_from_config(cfg)
            _CACHED_FINGERPRINT = fp
        return _CACHED_PROVIDER


def get_llm_status(config: Optional[LlmConfig] = None) -> Dict[str, Any]:
    return get_llm_provider(config).public_status()


def test_llm_connection(config: Optional[LlmConfig] = None) -> Dict[str, Any]:
    return get_llm_provider(config).test_connection()
