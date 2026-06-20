from llm_sdk import Small_LLM_Model
from .models import FunctionDef
from .token_llm import generate_number, generate_from_options, generate_string
from typing import Any


def append_text(context_ids: list[int],
                text: str,
                model: Small_LLM_Model
                ) -> None:
    """Encodes text and appends its tokens to context_ids."""
    ids = model.encode(text).tolist()[0]
    context_ids.extend(ids)


def generate_arguments(
    context_ids: list[int],
    function_def: FunctionDef,
    vocab: dict[str, int],
    model: Small_LLM_Model
) -> dict:  # the structure is: {param_name: ParamFunc}
    """Generates the arguments according to the param type."""
    result: dict = {}
    params = list(function_def.parameters.items())
    total = len(function_def.parameters.items())
    value: Any = 0

    append_text(context_ids, "{", model)
    for i, (param_name, param_def) in enumerate(params):  # Param_name must be unpacked to be a tuple
        append_text(context_ids, f'"{param_name}": ', model)

        if param_def.type == "number":
            value = generate_number(context_ids, vocab, model)
        elif param_def.type == "boolean":
            str_bool: str = generate_from_options(context_ids,
                                                  ["true", "false"], vocab,
                                                  model)
            value = (str_bool == "true")
        elif param_def.type == "string":
            append_text(context_ids, '"', model)
            value_str: str = generate_string(context_ids, vocab, model)
            append_text(context_ids, '"', model)
            value = value_str
        else:
            value = 0

        result[param_name] = value
        if i != total - 1:
            append_text(context_ids, ", ", model)

    append_text(context_ids, "}", model)
    return result
