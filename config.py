"""Configuración leída de las variables de entorno.

main.py carga el archivo .env con python-dotenv (load_dotenv) y Settings lee de
os.environ: cada campo toma la variable con su mismo nombre en mayúsculas
(LLM_PROVIDER, OPENAI_API_KEY, ...).
"""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from schemas import Provider


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    llm_provider: Provider = Provider.OPENAI

    # SecretStr oculta la key en prints y logs; se lee con .get_secret_value().
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = "claude-haiku-4-5"

    llm_temperature: float = 0.7
    llm_max_tokens: int = 512

    # Reintentos automáticos del SDK (con backoff exponencial) ante errores de
    # red, 429 (rate limit) y 5xx. Timeout de cada request, en segundos.
    llm_max_retries: int = 2
    llm_timeout: float = 30.0
