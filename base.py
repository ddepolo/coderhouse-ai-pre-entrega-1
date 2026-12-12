"""Interfaz común a todos los proveedores."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ErrorType, LLMResponse, ModelConfig, Provider


class BaseLLMClient(ABC):
    """Contrato que cumple cada cliente (OpenAI, Anthropic, mock).

    El resto del programa usa solo estos dos métodos, así que se puede cambiar
    de proveedor sin tocar la lógica que los llama.
    """

    provider: Provider

    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    async def generate(self, messages: list[ChatMessage] | str) -> LLMResponse:
        """Devuelve la respuesta completa del modelo."""

    @abstractmethod
    async def stream(self, messages: list[ChatMessage] | str) -> AsyncIterator[str]:
        """Devuelve (con yield) los fragmentos de texto a medida que llegan."""
        raise NotImplementedError
        yield  # este yield hace que el método sea un generador asíncrono, igual que en las subclases

    # --- utilidades comunes -------------------------------------------------

    @staticmethod
    def _as_messages(messages: list[ChatMessage] | str) -> list[ChatMessage]:
        """Acepta un string suelto como atajo de un único mensaje de usuario."""
        if isinstance(messages, str):
            return [ChatMessage(role="user", content=messages)]
        return messages

    def _error_response(self, error_type: ErrorType, message: str) -> LLMResponse:
        return LLMResponse(
            provider=self.provider,
            model=self.config.model,
            error=message,
            error_type=error_type,
        )

    @staticmethod
    def _error_chunk(error_type: ErrorType, message: str) -> str:
        """Texto controlado que stream() emite en lugar de lanzar la excepción."""
        return f"\n[ERROR {error_type}] {message}"
