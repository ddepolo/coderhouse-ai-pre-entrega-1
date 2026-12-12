"""Modelos de datos (Pydantic) que comparten todos los clientes.

Validar acá, en la entrada, evita pasarle al SDK diccionarios anidados mal
armados ({"role": ..., "content": ...}) y detecta valores inválidos antes de
gastar una llamada a la API.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    MOCK = "mock"  # cliente falso para probar sin API keys ni red


class ChatMessage(BaseModel):
    """Un mensaje de la conversación."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ModelConfig(BaseModel):
    """Parámetros del modelo, validados."""

    model: str = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=512, gt=0)


ErrorType = Literal["red", "rate_limit", "autenticacion", "api"]


class LLMResponse(BaseModel):
    """Respuesta completa de generate().

    Si algo falla, el cliente no lanza la excepción: devuelve una LLMResponse
    con `error` y `error_type` cargados y `content` vacío.
    """

    provider: Provider
    model: str
    content: str = ""
    error: str | None = None
    error_type: ErrorType | None = None

    @property
    def ok(self) -> bool:
        return self.error is None
