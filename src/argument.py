from llm_sdk import Small_LLM_Model
from models import FunctionDef, ParamFunc
import json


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
    vocab:  dict[str, int],
    model: Small_LLM_Model
) -> dict:  # la estructura es {nombre_param: ParamFunc}
    result: dict = {}
    params = list(function_def.parameters.items())
    value: dict = 0
    total = len(function_def.parameters.items())

    append_text(context_ids, "{", model)
    for i, param_name in enumerate(params):
        append_text(context_ids, f'"{param_name}": ', model)

        result[param_name] = value
        if i != total - 1:
            append_text(context_ids, ", ", model)

    append_text(context_ids, "}", model)
    return result


def validate_number(s: str) -> bool:
    """Checks if the string is a valid number prefix."""
    if s == "":
        return True

    if s[0] == '-':
        s = s[1:]
    if s == "":
        return True

    check = 0
    previous = 0
    for i in s:
        if i.isdigit():
            previous = 1
        if i == '.':
            check += 1
            if check > 1 or not previous:
                return False
        elif not i.isdigit():
            return False

    return True


def generate_number(
        current_value: str,
        vocab: dict[str, int]
    ) -> list[int]:
    

"""model = Small_LLM_Model()
context_ids = model.encode('Generate arguments: ').tolist()[0]
fd = FunctionDef(name="fn_add_numbers", description="Add two numbers",
                 parameters={"a": ParamFunc(type="number"), "b": ParamFunc(type="number")},
                 returns=ParamFunc(type="number"))
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path, 'r') as f:
    vocab = json.load(f)
result = generate_arguments(context_ids, fd, vocab, model)
print(result)
print(model.decode(context_ids))"""