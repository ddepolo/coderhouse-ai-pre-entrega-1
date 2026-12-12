"""Cliente falso: cumple la misma interfaz sin red ni API keys.

Sirve para probar main.py (y la intercambiabilidad) sin gastar créditos:
LLM_PROVIDER=mock
"""

import asyncio
from collections.abc import AsyncIterator

from base import BaseLLMClient
from schemas import ChatMessage, LLMResponse, Provider

RESPUESTA = (
    "La entropía es una medida del desorden de un sistema o, dicho de otra forma, "
    "de cuántas configuraciones microscópicas son compatibles con su estado. "
    "En teoría de la información mide la incertidumbre promedio de un mensaje."
)


class MockClient(BaseLLMClient):
    provider = Provider.MOCK

    async def generate(self, messages: list[ChatMessage] | str) -> LLMResponse:
        await asyncio.sleep(0.3)  # simula la latencia de la red sin bloquear el loop
        return LLMResponse(provider=self.provider, model=self.config.model, content=RESPUESTA)

    async def stream(self, messages: list[ChatMessage] | str) -> AsyncIterator[str]:
        for word in RESPUESTA.split(" "):
            await asyncio.sleep(0.03)
            yield word + " "
