"""AsyncLLMManager: elige e instancia el cliente según LLM_PROVIDER.

Es la versión ampliada del LLMFactory del ejercicio de la unidad: el código que
pide un cliente no sabe qué SDK hay detrás.
"""

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import Settings
from schemas import ModelConfig, Provider


class AsyncLLMManager:
    def __init__(self, settings: Settings | None = None):
        # Sin argumento, Settings() lee las variables de entorno (ya cargadas desde el .env).
        self.settings = settings or Settings()

    def get_client(self, provider: Provider | str | None = None) -> BaseLLMClient:
        """Devuelve el cliente de `provider`, o el de LLM_PROVIDER si no se indica.

        Lanza ValueError si el proveedor no existe o le falta la API key: es un
        error de configuración y conviene que falle antes de la primera llamada.
        """
        s = self.settings
        try:
            provider = Provider(provider or s.llm_provider)
        except ValueError:
            opciones = ", ".join(p.value for p in Provider)
            raise ValueError(f"Proveedor no soportado: {provider!r}. Opciones: {opciones}.") from None

        if provider == Provider.OPENAI:
            if not s.openai_api_key:
                raise ValueError("Falta OPENAI_API_KEY en el .env para usar OpenAI.")
            return OpenAIClient(
                api_key=s.openai_api_key.get_secret_value(),
                config=self._model_config(s.openai_model),
                max_retries=s.llm_max_retries,
                timeout=s.llm_timeout,
            )

        if provider == Provider.ANTHROPIC:
            if not s.anthropic_api_key:
                raise ValueError("Falta ANTHROPIC_API_KEY en el .env para usar Anthropic.")
            return AnthropicClient(
                api_key=s.anthropic_api_key.get_secret_value(),
                config=self._model_config(s.anthropic_model),
                max_retries=s.llm_max_retries,
                timeout=s.llm_timeout,
            )

        return MockClient(config=self._model_config("mock-model"))

    def _model_config(self, model: str) -> ModelConfig:
        # ModelConfig valida temperatura (0 a 2) y max_tokens (> 0) leídos del .env.
        return ModelConfig(
            model=model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
