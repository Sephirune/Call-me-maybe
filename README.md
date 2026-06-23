*Este proyecto ha sido creado como parte del currículo de 42 por aarogarc.*

# call me maybe

## Descripción

Este proyecto implementa un sistema de function calling que traduce peticiones en lenguaje natural en llamadas a funciones estructuradas en formato JSON. Dado un prompt como "What is the sum of 2 and 3?", el sistema no devuelve el resultado, sino la llamada a función correspondiente:

```json
{
    "prompt": "What is the sum of 2 and 3?",
    "fn_name": "fn_add_numbers",
    "args": {"a": 2.0, "b": 3.0}
}
```

El núcleo del proyecto es la implementación manual de constrained decoding sobre un modelo pequeño de 0.6B parámetros (Qwen3-0.6B), lo que permite obtener JSON válido al 100% sin depender de que el modelo lo genere espontáneamente.

## Instrucciones

### Instalación

```bash
make install
```

Esto ejecuta `uv sync` e instala todas las dependencias definidas en `pyproject.toml`. El modelo se descargará automáticamente de Hugging Face la primera vez que se ejecute el programa (~1.5GB).

Como en los  ordenadores de  42 no hay espacio suficiente, hay que redirigir el caché.

```bash
export HF_HOME=/sgoinfre/students/<tulogin>/.cache/huggingface
export UV_CACHE_DIR=/sgoinfre/students/<tulogin>/.cache/uv
```

### Ejecución

```bash
make run
```

O directamente:

```bash
uv run python -m src
uv run python -m src --input data/input/function_calling_tests.json
uv run python -m src --input data/input/ --output data/output/
```

Por defecto lee de `data/input/` y escribe en `data/output/function_calling_results.json`.

### Lint

```bash
make lint
make lint-strict
```

### Debug

```bash
make debug
```

### Limpieza

```bash
make clean
```

## Explicación del algoritmo

El problema central es que los modelos de lenguaje pequeños generan texto de forma libre, sin garantía de que la salida sea JSON válido o siga un esquema concreto. La solución es la decodificación restringida (constrained decoding).

Los LLMs generan texto token a token. En cada paso, el modelo produce una distribución de probabilidad sobre todos los tokens posibles del vocabulario (en este caso, ~150.000 tokens). Normalmente se selecciona el token con mayor probabilidad. La decodificación restringida interviene en ese paso: antes de seleccionar el token, se ponen a `-inf` los logits de todos los tokens que romperían la estructura esperada, de modo que solo los tokens válidos pueden ser elegidos.

El sistema divide la generación en fases:

**Selección de función.** Se utiliza `generate_from_options`, que genera el nombre de la función carácter a carácter. En cada paso, `get_valid_tokens` calcula qué tokens del vocabulario son prefijos válidos de alguno de los nombres de función disponibles (usando `str.startswith`). El modelo elige entre esos tokens con la máscara aplicada. El bucle termina cuando el prefijo acumulado coincide exactamente con uno de los nombres válidos.

**Generación de argumentos numéricos.** `generate_number` genera dígitos token a token. La función `validate_number` comprueba en cada paso si el string acumulado sigue siendo un prefijo válido de número JSON (dígitos, un punto decimal opcional, signo negativo opcional al inicio). El bucle termina cuando el modelo elegiría un token fuera del conjunto válido, o cuando se alcanza el límite de tokens.

**Generación de argumentos string.** `generate_string` genera tokens libremente (sin máscara, ya que casi cualquier token es válido dentro de un string) hasta detectar un token que contiene una comilla de cierre. En ese punto se extrae el contenido previo a la comilla y se termina la generación. La decodificación final usa `model.decode()` para manejar correctamente los caracteres especiales del tokenizador BPE.

**Generación de booleanos.** Se reutiliza `generate_from_options` con la lista `["true", "false"]`.

El vocabulario del modelo se carga una vez al inicio desde `get_path_to_vocab_file()` y se invierte (`{id: token_string}`) para poder convertir IDs a strings durante la generación.

## Decisiones de diseño

Se decidió separar la lógica en módulos con responsabilidades claras: `token_llm.py` contiene todo lo relacionado con la generación token a token, `argument.py` orquesta la generación de argumentos por tipo, y `__init__.py` contiene el pipeline principal y la construcción del prompt.

El prompt que se le pasa al modelo incluye la lista completa de funciones disponibles con sus parámetros y descripciones, el prompt original del usuario, y el prefijo JSON parcial ya generado. Esto da al modelo suficiente contexto para elegir la función correcta y los valores adecuados.

Se eligió `generate_from_options` como función genérica en lugar de funciones separadas para nombres de función y booleanos, ya que la lógica interna es idéntica: generar hasta completar uno de los strings de una lista cerrada.

Los modelos Pydantic se usan para validar tanto la entrada (definiciones de funciones) como la salida (objetos `FunctionCall`), lo que garantiza que el JSON final cumple el esquema esperado.

## Análisis de rendimiento

Con los prompts de prueba incluidos, el sistema selecciona la función correcta en todos los casos. Los argumentos numéricos se generan con precisión (el modelo extrae correctamente los números mencionados en el prompt). Los strings se generan de forma coherente con el contexto.

El tiempo de procesamiento depende del hardware. En CPU, cada prompt tarda entre 20 y 60 segundos dependiendo del número de parámetros a generar. En GPU o MPS, el tiempo se reduce significativamente.

El JSON de salida es válido al 100% gracias a la decodificación restringida: la estructura se garantiza por construcción, no por post-procesado.

## Retos encontrados

El principal reto fue entender el vocabulario del tokenizador BPE. Los tokens no son caracteres individuales sino subpalabras, y muchos incluyen el carácter especial `Ġ` para representar espacios. Esto causó que los strings generados contuvieran caracteres extraños cuando se concatenaban directamente. La solución fue acumular los IDs generados y usar `model.decode()` al final en lugar de concatenar strings crudos.

Otro problema fue la detección de la comilla de cierre en strings. El modelo no genera necesariamente el token exacto `"` (id 1), sino tokens que contienen una comilla junto a otros caracteres como `",` o `Ġ"`. La solución fue comprobar si el token contiene `"` con `if '"' in token_str` y extraer solo la parte anterior.

La gestión de imports relativos dentro del paquete `src/` también requirió atención: todos los imports entre módulos del mismo paquete usan el punto (`from .models import ...`), mientras que los paquetes externos se importan sin punto.

## Estrategia de pruebas

Durante el desarrollo se usaron scripts de prueba aislados (no incluidos en el repositorio) para probar cada función por separado antes de integrarla en el pipeline. En particular, `generate_function_name`, `generate_number` y `generate_string` se probaron individualmente con prompts concretos y se verificó la salida con `model.decode(context_ids)` para ver el JSON parcial generado.

El pipeline completo se validó ejecutando `uv run python -m src` con los archivos de ejemplo y comprobando que el JSON de salida es parseable y cumple el esquema.

## Ejemplos de uso

Ejecución con los archivos por defecto:

```bash
uv run python -m src
```

Ejecución con archivos personalizados:

```bash
uv run python -m src --input data/input/function_calling_tests.json --output data/output/results.json
```

Ejemplo de salida para los prompts de prueba:

```json
[
    {
        "prompt": "What is the sum of 2 and 3?",
        "fn_name": "fn_add_numbers",
        "args": {"a": 2.0, "b": 3.0}
    },
    {
        "prompt": "Greet shrek",
        "fn_name": "fn_greet",
        "args": {"name": "shrek"}
    }
]
```

Para probar el añadido extra de la generación de booleanos, basta con añadir en functions_definition.json:

```json
{
    "name": "fn_set_debug",
    "description": "Enable or disable debug mode.",
    "parameters": {
        "enabled": {
            "type": "boolean"
        }
    },
    "returns": {
        "type": "boolean"
    }
  },
```

y en function_calling_tests.json:

```
	{
    "prompt": "Disable debug mode"
  },
```

## Recursos

- [Documentación de la API de Anthropic](https://docs.anthropic.com)
- [Qwen3 en Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Documentación de Pydantic](https://docs.pydantic.dev)
- [Documentación de uv](https://docs.astral.sh/uv/)
- Outlines: librería de referencia para constrained decoding (no usada directamente por restricciones del proyecto)

### Uso de IA

Se utilizó Claude (Anthropic) como herramienta de apoyo durante el desarrollo. Concretamente, se usó para resolver dudas sobre la API de argparse, entender el formato del vocabulario BPE del tokenizador, y depurar errores de imports relativos en paquetes Python. Todo el código fue escrito, revisado y comprendido por el autor antes de integrarlo en el proyecto.
