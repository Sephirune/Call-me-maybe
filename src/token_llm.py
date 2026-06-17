from llm_sdk import Small_LLM_Model
import numpy as np
from argument import validate_number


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


def generate_function_name(
    context_ids: list[int],
    function_names: list[str],
    vocab: dict[str, int],
    model: Small_LLM_Model
) -> str:
    """Generates the function name using the LLM until
    the prefix it's valid"""
    current_prefix = ""
    id_to_token = {v: k for k, v in vocab.items()}

    while current_prefix not in function_names:
        valid_ids = get_valid_tokens(current_prefix, function_names, vocab)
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
