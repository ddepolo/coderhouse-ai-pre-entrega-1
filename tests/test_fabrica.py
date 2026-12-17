import pytest
from pydantic import ValidationError

from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import Settings
from fabrica import AsyncLLMManager
from schemas import Provider


def test_settings_por_defecto():
    s = Settings()
    assert s.llm_provider == Provider.OPENAI
    assert s.openai_api_key is None


def test_settings_lee_variables_de_entorno(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secreta")
    monkeypatch.setenv("LLM_MAX_TOKENS", "64")
    s = Settings()
    assert s.llm_provider == Provider.ANTHROPIC
    assert s.llm_max_tokens == 64
    assert s.anthropic_api_key.get_secret_value() == "sk-ant-secreta"


def test_la_key_no_aparece_en_el_repr(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secreta")
    assert "sk-secreta" not in repr(Settings())


def test_settings_rechaza_proveedor_desconocido(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValidationError):
        Settings()


def test_resuelve_el_proveedor_desde_llm_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    client = AsyncLLMManager().get_client()
    assert isinstance(client, MockClient)


def test_crea_cliente_openai_con_la_config():
    s = Settings(openai_api_key="sk-x", openai_model="gpt-test", llm_temperature=0.2, llm_max_tokens=50)
    client = AsyncLLMManager(s).get_client("openai")
    assert isinstance(client, OpenAIClient)
    assert client.config.model == "gpt-test"
    assert client.config.temperature == 0.2
    assert client.config.max_tokens == 50


def test_crea_cliente_anthropic():
    s = Settings(anthropic_api_key="sk-ant-x", anthropic_model="claude-test")
    client = AsyncLLMManager(s).get_client(Provider.ANTHROPIC)
    assert isinstance(client, AnthropicClient)
    assert client.config.model == "claude-test"


def test_pasa_reintentos_y_timeout_al_sdk():
    s = Settings(openai_api_key="sk-x", llm_max_retries=5, llm_timeout=12.0)
    client = AsyncLLMManager(s).get_client("openai")
    assert client.client.max_retries == 5
    assert client.client.timeout == 12.0


def test_el_argumento_tiene_prioridad_sobre_llm_provider():
    s = Settings(llm_provider="openai")  # sin key de OpenAI
    assert isinstance(AsyncLLMManager(s).get_client("mock"), MockClient)


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_falta_la_key_lanza_value_error(provider):
    with pytest.raises(ValueError, match="API_KEY"):
        AsyncLLMManager(Settings()).get_client(provider)


def test_proveedor_no_soportado_lanza_value_error():
    with pytest.raises(ValueError, match="Proveedor no soportado"):
        AsyncLLMManager(Settings()).get_client("gemini")


def test_temperatura_invalida_en_el_env_se_detecta_al_crear_el_cliente():
    s = Settings(llm_temperature=5)
    with pytest.raises(ValidationError):
        AsyncLLMManager(s).get_client("mock")
