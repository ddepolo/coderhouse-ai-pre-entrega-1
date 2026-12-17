"""Todos los clientes cumplen la misma interfaz: eso es lo que los hace intercambiables."""

import inspect

import pytest

from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import RESPUESTA, MockClient
from cliente_openai import OpenAIClient

CLIENTES = [OpenAIClient, AnthropicClient, MockClient]


def test_la_clase_base_no_se_puede_instanciar(config):
    with pytest.raises(TypeError):
        BaseLLMClient(config)


@pytest.mark.parametrize("cls", CLIENTES)
def test_cada_cliente_hereda_de_la_base(cls):
    assert issubclass(cls, BaseLLMClient)


@pytest.mark.parametrize("cls", CLIENTES)
def test_generate_es_corrutina_y_stream_es_generador_asincrono(cls):
    assert inspect.iscoroutinefunction(cls.generate)
    assert inspect.isasyncgenfunction(cls.stream)


def test_un_string_suelto_se_convierte_en_mensaje_de_usuario():
    (m,) = BaseLLMClient._as_messages("hola")
    assert (m.role, m.content) == ("user", "hola")


# --- MockClient: el flujo completo, sin red ----------------------------------


@pytest.fixture
def sin_esperas(monkeypatch):
    """Evita las pausas del mock para que los tests sean instantáneos."""

    async def no_dormir(_):
        return None

    monkeypatch.setattr("cliente_mock.asyncio.sleep", no_dormir)


async def test_mock_generate(config, sin_esperas):
    response = await MockClient(config).generate("¿Qué es la entropía?")
    assert response.ok
    assert response.content == RESPUESTA
    assert response.model == config.model


async def test_mock_stream_emite_varios_fragmentos(config, sin_esperas):
    chunks = [c async for c in MockClient(config).stream("¿Qué es la entropía?")]
    assert len(chunks) > 1
    assert "".join(chunks).strip() == RESPUESTA
