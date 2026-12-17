# Pre-entrega 1: cliente de LLM robusto y asíncrono

Un cliente unificado y asíncrono para OpenAI y Anthropic, hecho en Python 3.12. Con la misma interfaz se puede:

- pedir la respuesta completa: `await client.generate(...)`
- recibir los tokens a medida que llegan: `async for token in client.stream(...)`

El proveedor se elige con la variable `LLM_PROVIDER` del `.env`, sin cambiar el código.

## Estructura

| Archivo | Qué contiene |
|---|---|
| `schemas.py` | Modelos Pydantic: `ChatMessage` (role, content), `ModelConfig` (temperatura entre 0 y 2, `max_tokens` mayor que 0) y `LLMResponse` |
| `config.py` | `Settings` (pydantic-settings): lee las variables de entorno y guarda las keys como `SecretStr` |
| `base.py` | `BaseLLMClient`: clase abstracta con `async def generate()` y `async def stream()` |
| `cliente_openai.py` | `OpenAIClient`, que usa `AsyncOpenAI` |
| `cliente_anthropic.py` | `AnthropicClient`, que usa `AsyncAnthropic` |
| `cliente_mock.py` | `MockClient`, un cliente falso para probar sin keys ni red |
| `fabrica.py` | `AsyncLLMManager`: lee `LLM_PROVIDER` y devuelve el cliente que corresponde |
| `main.py` | Script de validación: pregunta "¿Qué es la entropía?" en modo normal y en streaming |

## Instalación

Hace falta Python 3.12.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt        # para ejecutar
pip install -r requirements-dev.txt    # para ejecutar y correr los tests
```

Las versiones están fijadas con `==` para que la instalación sea reproducible. Todas son versiones publicadas en PyPI; cada pin tiene su link en `requirements.txt`. El workflow de CI instala esos archivos desde cero en cada push, así que un pin inexistente rompería el build.

## Variables de entorno

Copiá `.env.example` como `.env` y completalo:

```bash
cp .env.example .env
```

| Variable | Obligatoria | Descripción |
|---|---|---|
| `LLM_PROVIDER` | sí | `openai`, `anthropic` o `mock` |
| `OPENAI_API_KEY` | si el proveedor es `openai` | Key de OpenAI |
| `ANTHROPIC_API_KEY` | si el proveedor es `anthropic` | Key de Anthropic |
| `OPENAI_MODEL` | no (por defecto `gpt-4o-mini`) | Modelo de OpenAI |
| `ANTHROPIC_MODEL` | no (por defecto `claude-haiku-4-5`) | Modelo de Anthropic |
| `LLM_TEMPERATURE` | no (por defecto `0.7`) | Entre 0 y 2; Pydantic lo valida |
| `LLM_MAX_TOKENS` | no (por defecto `512`) | Mayor que 0; Pydantic lo valida |
| `LLM_MAX_RETRIES` | no (por defecto `2`) | Reintentos automáticos del SDK |
| `LLM_TIMEOUT` | no (por defecto `30`) | Timeout de cada request, en segundos |

## Ejecución

```bash
python main.py
```

La salida muestra la respuesta completa (`generate()`) y después la misma pregunta en streaming (`stream()`), con el texto apareciendo de a poco.

Para probar sin keys ni red, poné `LLM_PROVIDER=mock`.

Para ver el manejo de errores, corré:

```bash
python main.py --demo-errores
```

Esta opción crea un cliente con una API key falsa. Tanto `generate()` como `stream()` devuelven un error controlado y el programa sigue corriendo.

## Tests

```bash
pytest -v
```

Los tests no usan la red ni API keys. El objeto del SDK se reemplaza por uno falso (`SimpleNamespace` + `AsyncMock`) y los errores se construyen con las clases de excepción reales de `openai` y `anthropic`. Corren en unos 2 segundos.

| Archivo | Qué verifica |
|---|---|
| `tests/test_schemas.py` | Validaciones de Pydantic: roles permitidos, contenido no vacío, temperatura entre 0 y 2, `max_tokens` > 0 |
| `tests/test_fabrica.py` | `Settings` lee el entorno y oculta las keys; `AsyncLLMManager` resuelve el proveedor desde `LLM_PROVIDER`, pasa modelo, reintentos y timeout, y lanza `ValueError` si falta la key o el proveedor no existe |
| `tests/test_contrato.py` | La base es abstracta; los tres clientes la heredan, `generate()` es corrutina y `stream()` es generador asíncrono; el flujo completo con `MockClient` |
| `tests/test_cliente_openai.py` | Parámetros enviados al SDK, texto de respuesta, streaming (ignora chunks vacíos) y traducción de cada error (red, timeout, 429, 401, 5xx) en `generate()` y en `stream()`, incluido un stream cortado a mitad |
| `tests/test_cliente_anthropic.py` | Lo mismo para Anthropic, más: el `system` va aparte, no se envía `temperature` y solo se toman los bloques de texto |

El workflow [.github/workflows/tests.yml](.github/workflows/tests.yml) corre la suite en GitHub Actions con Python 3.12 en cada push.

## Decisiones de diseño

**Asincronía.** Los clientes usan solo las versiones async de los SDK (`AsyncOpenAI`, `AsyncAnthropic`) y siempre las llaman con `await`, así que ninguna llamada bloquea el event loop.

**Streaming.** `stream()` es un generador asíncrono: recorre el stream del SDK con `async for` y hace `yield` de cada fragmento de texto.
- En OpenAI se usa `chat.completions.create(..., stream=True)`.
- En Anthropic se usa `messages.stream(...)` con `text_stream`.

**Errores controlados.** Las excepciones del SDK se traducen a cuatro categorías:

| Categoría | Excepciones del SDK |
|---|---|
| `red` | `APIConnectionError` y `APITimeoutError` |
| `rate_limit` | `RateLimitError` (429) |
| `autenticacion` | `AuthenticationError` (401) |
| `api` | cualquier otro `APIStatusError` |

Ningún método deja escapar la excepción:
- `generate()` devuelve una `LLMResponse` con `ok=False`, `error_type` y `error`.
- `stream()` emite un fragmento final `[ERROR <tipo>] <mensaje>`.

**Reintentos.** Ante errores de red, 429 y 5xx, el propio SDK reintenta con backoff exponencial (`LLM_MAX_RETRIES`). Recién si todos los intentos fallan se devuelve el error controlado.

Los SDK no reintentan un stream que ya empezó, para no duplicar texto. Si la conexión se corta a mitad de la respuesta, el error también llega como fragmento controlado.

**Validación.** Pydantic valida los mensajes (role permitido y contenido no vacío) y la configuración del modelo antes de llamar a la API.

Si falta la key del proveedor elegido, `AsyncLLMManager` lanza un `ValueError` claro en vez de un error del SDK, y `main.py` lo muestra sin cortarse.

**Diferencias entre proveedores, resueltas dentro de cada cliente:**
- Anthropic recibe el mensaje `system` en un parámetro aparte, no dentro de `messages`.
- A Anthropic no se le envía `temperature`. La API la deprecó, el SDK 2.x la quitó de `messages.create()` y los modelos actuales responden 400 si llega. `ModelConfig` la sigue validando porque OpenAI sí la usa.
- OpenAI usa `max_completion_tokens`, compatible con los modelos nuevos.

## Seguridad

El archivo `.env` está en `.gitignore`, así que las keys nunca se suben al repo. Dentro del programa, las keys son `SecretStr` y no aparecen en prints ni logs.
