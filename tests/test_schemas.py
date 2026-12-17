import pytest
from pydantic import ValidationError

from schemas import ChatMessage, LLMResponse, ModelConfig, Provider


def test_chat_message_valido():
    m = ChatMessage(role="user", content="hola")
    assert m.model_dump() == {"role": "user", "content": "hola"}


@pytest.mark.parametrize("role", ["usuario", "tool", ""])
def test_chat_message_rechaza_rol_invalido(role):
    with pytest.raises(ValidationError):
        ChatMessage(role=role, content="hola")


def test_chat_message_rechaza_contenido_vacio():
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="")


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_model_config_rechaza_temperatura_fuera_de_rango(temperature):
    with pytest.raises(ValidationError):
        ModelConfig(model="m", temperature=temperature)


@pytest.mark.parametrize("temperature", [0, 2])
def test_model_config_acepta_los_extremos(temperature):
    assert ModelConfig(model="m", temperature=temperature).temperature == temperature


@pytest.mark.parametrize("max_tokens", [0, -5])
def test_model_config_rechaza_max_tokens_no_positivo(max_tokens):
    with pytest.raises(ValidationError):
        ModelConfig(model="m", max_tokens=max_tokens)


def test_llm_response_ok_y_con_error():
    bien = LLMResponse(provider=Provider.MOCK, model="m", content="hola")
    mal = LLMResponse(provider=Provider.MOCK, model="m", error="x", error_type="red")
    assert bien.ok is True
    assert mal.ok is False
    assert mal.content == ""
