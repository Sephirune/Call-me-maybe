from llm_sdk import Small_LLM_Model
import numpy as np
from models import FunctionDef, ParamFunc
import json


def get_valid_tokens(
    current_prefix: str,
    valid_strings: list[str],
    vocab: dict[str, int]
) -> list[int]:
    """Returns token ids that can continue the prefix
    towards one of the valid_strings."""
    result: list[int] = []

    for token_string, token_id in vocab.items():
        for name in valid_strings:
            if name.startswith(current_prefix + token_string):
                result.append(token_id)
                break

    return result


def get_valid_number_token(
        current_value: str,
        vocab: dict[str, int]
        ) -> list[int]:
    """Filters vocab's tokens to check if its a valid prefix"""
    result: list[int] = []

    for token_string, token_id in vocab.items():
        vocab_value = current_value + token_string
        if validate_number(vocab_value):
            result.append(token_id)

    return result


def generate_from_options(
    context_ids: list[int],
    options: list[str],
    vocab: dict[str, int],
    model: Small_LLM_Model
) -> str:
    """Generates the function name or booleans using the LLM until
    the prefix it's valid"""
    current_prefix = ""
    id_to_token = {v: k for k, v in vocab.items()}

    while current_prefix not in options:
        valid_ids = get_valid_tokens(current_prefix, options, vocab)
        logits = model.get_logits_from_input_ids(context_ids)
        logits_array = np.array(logits, dtype=float)
        mask = np.full_like(logits_array, -np.inf)

        for i in valid_ids:
            mask[i] = logits[i]

        biggest_logit = int(np.argmax(mask))
        next_token = biggest_logit
        current_prefix += id_to_token[next_token]
        context_ids.append(next_token)

    return current_prefix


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
    context_ids: list[int],
    vocab: dict[str, int],
    model: Small_LLM_Model
) -> float:
    current_value = ""
    max_tokens = 0
    id_to_token = {v: k for k, v in vocab.items()}

    while max_tokens <= 20:
        valid = get_valid_number_token(current_value, vocab)
        if not valid:
            break
        logits = model.get_logits_from_input_ids(context_ids)
        logits_array = np.array(logits, dtype=float)
        mask = np.full_like(logits_array, -np.inf)
        choice = np.argmax(logits)
        max_tokens += 1

        if any(i.isdigit()for i in current_value) and choice not in valid:
            break
        for i in valid:
            mask[i] = logits[i]

        biggest_logit = int(np.argmax(mask))
        next_token = biggest_logit
        current_value += id_to_token[next_token]
        context_ids.append(next_token)

    return float(current_value)


def close_quote_token(token_id: int, id_to_token: dict[int, str]) -> bool:
    """Method to identify the closing quote to stop the generation of tokens."""
    return id_to_token[token_id] == '"'


def generate_string(
    context_ids: list[int],
    vocab: dict[str, int],
    model: Small_LLM_Model
) -> str:
    """Generates string tokens until a closing quote is detected."""
    string_value = ""
    id_to_token = {v: k for k, v in vocab.items()}
    max_tokens = 0

    while max_tokens <= 20:
        logits = model.get_logits_from_input_ids(context_ids)
        # Mask not needed because almost everything is valid
        choice = np.argmax(logits)
        next_token = choice
        token_str = id_to_token[next_token]
        max_tokens += 1

        if '"' in token_str:
            string_value += token_str[:token_str.index('"')]
            context_ids.append(next_token)
            break
        else:
            string_value += token_str
            context_ids.append(next_token)

    return string_value




"""model = Small_LLM_Model()
context_ids = model.encode('Generate arguments: ').tolist()[0]
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path, 'r') as f:
    vocab = json.load(f)
print(model.decode(context_ids))
prompt = 'Given the function fn_greet(name: string), for the request "Greet shrek", the arguments are: {"name": "'
context_ids = model.encode(prompt).tolist()[0]
result = generate_string(context_ids, vocab, model)
print(result)
id_to_token = {v: k for k, v in vocab.items()}
# busca qué tokens contienen comillas
quote_tokens = {k: v for k, v in vocab.items() if '"' in k}
print(list(quote_tokens.items())[:20])"""