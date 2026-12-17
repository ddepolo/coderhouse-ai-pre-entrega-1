"""OpenAIClient con el SDK reemplazado por un objeto falso (sin red)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import openai
import pytest

from cliente_openai import OpenAIClient
from conftest import CASOS_DE_ERROR, error_sdk, iterar
from schemas import ChatMessage

MENSAJES = [
    ChatMessage(role="system", content="Sé breve."),
    ChatMessage(role="user", content="Hola"),
]


def cliente_con_sdk_falso(config, create: AsyncMock) -> OpenAIClient:
    client = OpenAIClient(api_key="sk-falsa", config=config)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client


def respuesta(texto):
    return SimpleNamespace(
        model="gpt-respuesta",
        choices=[SimpleNamespace(message=SimpleNamespace(content=texto))],
    )


def chunk(texto):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=texto))])


async def test_generate_envia_los_parametros_y_devuelve_el_texto(config):
    create = AsyncMock(return_value=respuesta("¡Hola!"))
    result = await cliente_con_sdk_falso(config, create).generate(MENSAJES)

    assert result.ok
    assert result.content == "¡Hola!"
    assert result.model == "gpt-respuesta"
    create.assert_awaited_once_with(
        model="modelo-de-prueba",
        messages=[m.model_dump() for m in MENSAJES],  # el system va dentro de messages
        temperature=0.5,
        max_completion_tokens=100,
    )


async def test_generate_con_contenido_none_devuelve_string_vacio(config):
    create = AsyncMock(return_value=respuesta(None))
    result = await cliente_con_sdk_falso(config, create).generate("Hola")
    assert result.ok and result.content == ""


async def test_stream_emite_los_fragmentos_e_ignora_los_vacios(config):
    sin_choices = SimpleNamespace(choices=[])
    create = AsyncMock(return_value=iterar(chunk("Ho"), chunk(None), sin_choices, chunk("la")))
    client = cliente_con_sdk_falso(config, create)

    chunks = [c async for c in client.stream("Hola")]

    assert chunks == ["Ho", "la"]
    assert create.await_args.kwargs["stream"] is True


@pytest.mark.parametrize(("tipo", "esperado"), CASOS_DE_ERROR)
async def test_generate_traduce_los_errores_sin_lanzar(config, tipo, esperado):
    create = AsyncMock(side_effect=error_sdk(openai, tipo))
    result = await cliente_con_sdk_falso(config, create).generate("Hola")

    assert not result.ok
    assert result.error_type == esperado
    assert result.content == ""
    assert result.error


@pytest.mark.parametrize(("tipo", "esperado"), CASOS_DE_ERROR)
async def test_stream_emite_un_fragmento_de_error_sin_lanzar(config, tipo, esperado):
    create = AsyncMock(side_effect=error_sdk(openai, tipo))
    chunks = [c async for c in cliente_con_sdk_falso(config, create).stream("Hola")]

    assert len(chunks) == 1
    assert chunks[0].strip().startswith(f"[ERROR {esperado}]")


async def test_stream_cortado_a_mitad_conserva_lo_recibido(config):
    async def se_corta():
        yield chunk("Hola, ")
        raise error_sdk(openai, "red")

    create = AsyncMock(return_value=se_corta())
    chunks = [c async for c in cliente_con_sdk_falso(config, create).stream("Hola")]

    assert chunks[0] == "Hola, "
    assert "[ERROR red]" in chunks[1]
