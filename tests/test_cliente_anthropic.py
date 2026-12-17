"""AnthropicClient con el SDK reemplazado por un objeto falso (sin red)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import anthropic
import pytest

from cliente_anthropic import AnthropicClient
from conftest import CASOS_DE_ERROR, error_sdk, iterar
from schemas import ChatMessage

MENSAJES = [
    ChatMessage(role="system", content="Sé breve."),
    ChatMessage(role="user", content="Hola"),
]


class StreamFalso:
    """Imita `async with client.messages.stream(...) as s: async for t in s.text_stream`."""

    def __init__(self, text_stream=None, error=None):
        self.text_stream = text_stream
        self.error = error

    async def __aenter__(self):
        if self.error:
            raise self.error
        return self

    async def __aexit__(self, *exc):
        return False


def cliente_con_sdk_falso(config, create=None, stream=None) -> AnthropicClient:
    client = AnthropicClient(api_key="sk-ant-falsa", config=config)
    client.client = SimpleNamespace(messages=SimpleNamespace(create=create, stream=stream))
    return client


def test_params_separa_el_system_y_no_envia_temperature(config):
    client = AnthropicClient(api_key="sk-ant-falsa", config=config)
    params = client._params(MENSAJES)

    assert params["system"] == "Sé breve."
    assert params["messages"] == [{"role": "user", "content": "Hola"}]
    assert params["max_tokens"] == 100
    assert "temperature" not in params


def test_params_sin_system_no_incluye_la_clave(config):
    client = AnthropicClient(api_key="sk-ant-falsa", config=config)
    assert "system" not in client._params("Hola")


async def test_generate_une_los_bloques_de_texto(config):
    response = SimpleNamespace(
        model="claude-respuesta",
        content=[
            SimpleNamespace(type="text", text="¡Ho"),
            SimpleNamespace(type="thinking", thinking="..."),
            SimpleNamespace(type="text", text="la!"),
        ],
    )
    create = AsyncMock(return_value=response)
    result = await cliente_con_sdk_falso(config, create=create).generate(MENSAJES)

    assert result.ok
    assert result.content == "¡Hola!"
    assert result.model == "claude-respuesta"
    create.assert_awaited_once()


async def test_stream_emite_los_fragmentos(config):
    stream = MagicMock(return_value=StreamFalso(text_stream=iterar("Ho", "la")))
    chunks = [c async for c in cliente_con_sdk_falso(config, stream=stream).stream(MENSAJES)]

    assert chunks == ["Ho", "la"]
    assert stream.call_args.kwargs["system"] == "Sé breve."


@pytest.mark.parametrize(("tipo", "esperado"), CASOS_DE_ERROR)
async def test_generate_traduce_los_errores_sin_lanzar(config, tipo, esperado):
    create = AsyncMock(side_effect=error_sdk(anthropic, tipo))
    result = await cliente_con_sdk_falso(config, create=create).generate("Hola")

    assert not result.ok
    assert result.error_type == esperado
    assert result.content == ""


@pytest.mark.parametrize(("tipo", "esperado"), CASOS_DE_ERROR)
async def test_stream_emite_un_fragmento_de_error_sin_lanzar(config, tipo, esperado):
    stream = MagicMock(return_value=StreamFalso(error=error_sdk(anthropic, tipo)))
    chunks = [c async for c in cliente_con_sdk_falso(config, stream=stream).stream("Hola")]

    assert len(chunks) == 1
    assert chunks[0].strip().startswith(f"[ERROR {esperado}]")


async def test_stream_cortado_a_mitad_conserva_lo_recibido(config):
    async def se_corta():
        yield "Hola, "
        raise error_sdk(anthropic, "red")

    stream = MagicMock(return_value=StreamFalso(text_stream=se_corta()))
    chunks = [c async for c in cliente_con_sdk_falso(config, stream=stream).stream("Hola")]

    assert chunks[0] == "Hola, "
    assert "[ERROR red]" in chunks[1]
