"""Script de validación de la pre-entrega 1.

Uso:
    python main.py                 # pregunta en modo normal y en streaming
    python main.py --demo-errores  # además, muestra el manejo de una API key inválida
"""

import asyncio
import sys

from dotenv import load_dotenv
from pydantic import SecretStr, ValidationError

from base import BaseLLMClient
from config import Settings
from fabrica import AsyncLLMManager
from schemas import ChatMessage, Provider

PREGUNTA = "¿Qué es la entropía?"


def titulo(texto: str) -> None:
    print(f"\n{'=' * 60}\n{texto}\n{'=' * 60}")


async def preguntar(client: BaseLLMClient, messages: list[ChatMessage]) -> None:
    titulo(f"Modo normal: generate()  [{client.provider.value} / {client.config.model}]")
    response = await client.generate(messages)
    if response.ok:
        print(response.content)
    else:
        print(f"[ERROR {response.error_type}] {response.error}")

    titulo("Modo streaming: stream()")
    async for token in client.stream(messages):
        print(token, end="", flush=True)
    print()


async def demo_errores(manager: AsyncLLMManager) -> None:
    """Fuerza un 401 con una key falsa: el programa sigue, no se corta."""
    provider = manager.settings.llm_provider
    if provider == Provider.MOCK:
        print("\n(--demo-errores necesita LLM_PROVIDER=openai o anthropic)")
        return

    settings_rotos = manager.settings.model_copy(
        update={f"{provider.value}_api_key": SecretStr("key-invalida-de-prueba")}
    )
    client = AsyncLLMManager(settings_rotos).get_client()

    titulo("Demo de errores: API key inválida")
    response = await client.generate(PREGUNTA)
    print(f"generate() -> ok={response.ok}, error_type={response.error_type!r}")
    print(f"              {response.error}")
    print("stream()   ->", end="")
    async for token in client.stream(PREGUNTA):
        print(token, end="", flush=True)
    print("\nEl programa siguió corriendo después de los dos errores.")


async def main() -> None:
    load_dotenv()  # carga las variables del .env en os.environ

    try:
        manager = AsyncLLMManager()
        client = manager.get_client()
    except (ValueError, ValidationError) as e:
        print(f"Error de configuración: {e}")
        return

    messages = [
        ChatMessage(role="system", content="Respondé en español, en no más de 4 oraciones."),
        ChatMessage(role="user", content=PREGUNTA),
    ]
    await preguntar(client, messages)

    if "--demo-errores" in sys.argv:
        await demo_errores(manager)


if __name__ == "__main__":
    asyncio.run(main())
