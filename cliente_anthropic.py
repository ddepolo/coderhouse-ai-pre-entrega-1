from collections.abc import AsyncIterator

import anthropic
from anthropic import AsyncAnthropic

from base import BaseLLMClient
from schemas import ChatMessage, ErrorType, LLMResponse, ModelConfig, Provider


class AnthropicClient(BaseLLMClient):
    provider = Provider.ANTHROPIC

    def __init__(
        self,
        api_key: str,
        config: ModelConfig,
        max_retries: int = 2,
        timeout: float = 30.0,
    ):
        super().__init__(config)
        # Cliente ASÍNCRONO: cada llamada se hace con await y no bloquea el event loop.
        self.client = AsyncAnthropic(api_key=api_key, max_retries=max_retries, timeout=timeout)

    def _params(self, messages: list[ChatMessage] | str) -> dict:
        msgs = self._as_messages(messages)
        # Anthropic no acepta role="system" dentro de messages: va en un parámetro aparte.
        system = "\n\n".join(m.content for m in msgs if m.role == "system")
        params = {
            "model": self.config.model,
            "messages": [m.model_dump() for m in msgs if m.role != "system"],
            "max_tokens": self.config.max_tokens,
            # No se envía temperature: la API de Anthropic la deprecó, el SDK 2.x la
            # quitó de messages.create() y los modelos actuales la rechazan (error 400).
            # ModelConfig la sigue validando porque OpenAI sí la usa.
        }
        if system:
            params["system"] = system
        return params

    async def generate(self, messages: list[ChatMessage] | str) -> LLMResponse:
        try:
            response = await self.client.messages.create(**self._params(messages))
        except anthropic.APIError as e:
            return self._error_response(*self._classify(e))
        text = "".join(block.text for block in response.content if block.type == "text")
        return LLMResponse(provider=self.provider, model=response.model, content=text)

    async def stream(self, messages: list[ChatMessage] | str) -> AsyncIterator[str]:
        try:
            async with self.client.messages.stream(**self._params(messages)) as response:
                async for text in response.text_stream:
                    yield text
        except anthropic.APIError as e:
            yield self._error_chunk(*self._classify(e))

    @staticmethod
    def _classify(e: anthropic.APIError) -> tuple[ErrorType, str]:
        """Traduce la excepción del SDK a un error controlado."""
        # APITimeoutError es subclase de APIConnectionError: cubre red y timeout.
        if isinstance(e, anthropic.APIConnectionError):
            return "red", "No se pudo conectar con Anthropic (red caída o timeout). Probá de nuevo en unos segundos."
        if isinstance(e, anthropic.RateLimitError):
            return "rate_limit", "Anthropic rechazó el pedido por límite de tasa (429). Esperá un momento y reintentá."
        if isinstance(e, anthropic.AuthenticationError):
            return "autenticacion", "La API key de Anthropic es inválida o falta (401). Revisá ANTHROPIC_API_KEY en el .env."
        if isinstance(e, anthropic.APIStatusError):
            return "api", f"Anthropic respondió con error {e.status_code}: {e.message}"
        return "api", f"Error inesperado de Anthropic: {type(e).__name__}"
