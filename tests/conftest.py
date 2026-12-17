"""Fixtures y utilidades compartidas por los tests.

Ningún test usa la red ni API keys reales: el SDK se reemplaza por objetos
falsos y los errores se construyen a mano con las clases de excepción del SDK.
"""

import httpx2
import pytest

from schemas import ModelConfig

VARIABLES = [
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_MODEL",
    "ANTHROPIC_MODEL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT",
]


@pytest.fixture(autouse=True)
def entorno_limpio(monkeypatch):
    """Borra las variables del proyecto para que el .env o la terminal no influyan."""
    for var in VARIABLES:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def config() -> ModelConfig:
    return ModelConfig(model="modelo-de-prueba", temperature=0.5, max_tokens=100)


# --- construcción de errores del SDK -----------------------------------------

REQUEST = httpx2.Request("POST", "https://api.example.test/v1")


def respuesta_http(status: int) -> httpx2.Response:
    return httpx2.Response(status, request=REQUEST)


def error_sdk(sdk, tipo: str) -> Exception:
    """Devuelve la excepción del SDK (openai o anthropic) que corresponde a `tipo`."""
    if tipo == "red":
        return sdk.APIConnectionError(request=REQUEST)
    if tipo == "timeout":
        return sdk.APITimeoutError(request=REQUEST)
    if tipo == "rate_limit":
        return sdk.RateLimitError("rate limit", response=respuesta_http(429), body=None)
    if tipo == "autenticacion":
        return sdk.AuthenticationError("bad key", response=respuesta_http(401), body=None)
    if tipo == "servidor":
        return sdk.InternalServerError("boom", response=respuesta_http(500), body=None)
    raise ValueError(tipo)


# (tipo de excepción a lanzar, error_type que debe devolver el cliente)
CASOS_DE_ERROR = [
    ("red", "red"),
    ("timeout", "red"),
    ("rate_limit", "rate_limit"),
    ("autenticacion", "autenticacion"),
    ("servidor", "api"),
]


async def iterar(*items):
    """Generador asíncrono que emite `items`; simula el stream del SDK."""
    for item in items:
        yield item
