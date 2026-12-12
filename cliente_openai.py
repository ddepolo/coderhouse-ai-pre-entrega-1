from collections.abc import AsyncIterator

import openai
from openai import AsyncOpenAI

from base import BaseLLMClient
from schemas import ChatMessage, ErrorType, LLMResponse, ModelConfig, Provider


class OpenAIClient(BaseLLMClient):
    provider = Provider.OPENAI

    def __init__(
        self,
        api_key: str,
        config: ModelConfig,
        max_retries: int = 2,
        timeout: float = 30.0,
    ):
        super().__init__(config)
        # Cliente ASÍNCRONO: cada llamada se hace con await y no bloquea el event loop.
        self.client = AsyncOpenAI(api_key=api_key, max_retries=max_retries, timeout=timeout)

    def _params(self, messages: list[ChatMessage] | str) -> dict:
        return {
            "model": self.config.model,
            "messages": [m.model_dump() for m in self._as_messages(messages)],
            "temperature": self.config.temperature,
            "max_completion_tokens": self.config.max_tokens,
        }

    async def generate(self, messages: list[ChatMessage] | str) -> LLMResponse:
        try:
            response = await self.client.chat.completions.create(**self._params(messages))
        except openai.APIError as e:
            return self._error_response(*self._classify(e))
        return LLMResponse(
            provider=self.provider,
            model=response.model,
            content=response.choices[0].message.content or "",
        )

    async def stream(self, messages: list[ChatMessage] | str) -> AsyncIterator[str]:
        try:
            response = await self.client.chat.completions.create(
                **self._params(messages), stream=True
            )
            async for chunk in response:
                # Algunos chunks llegan sin choices o con delta vacío (p. ej. el último).
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.APIError as e:
            yield self._error_chunk(*self._classify(e))

    @staticmethod
    def _classify(e: openai.APIError) -> tuple[ErrorType, str]:
        """Traduce la excepción del SDK a un error controlado."""
        # APITimeoutError es subclase de APIConnectionError: cubre red y timeout.
        if isinstance(e, openai.APIConnectionError):
            return "red", "No se pudo conectar con OpenAI (red caída o timeout). Probá de nuevo en unos segundos."
        if isinstance(e, openai.RateLimitError):
            return "rate_limit", "OpenAI rechazó el pedido por límite de tasa o de cuota (429). Esperá un momento o revisá tu saldo."
        if isinstance(e, openai.AuthenticationError):
            return "autenticacion", "La API key de OpenAI es inválida o falta (401). Revisá OPENAI_API_KEY en el .env."
        if isinstance(e, openai.APIStatusError):
            return "api", f"OpenAI respondió con error {e.status_code}: {e.message}"
        return "api", f"Error inesperado de OpenAI: {type(e).__name__}"
