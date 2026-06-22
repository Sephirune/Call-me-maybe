from .parse_main_args import parse_main
from .models import FunctionDef, FunctionCall
from llm_sdk import Small_LLM_Model
import json
from .token_llm import generate_from_options
from .argument import append_text, generate_arguments


def build_prompt(prompt: str, definitions: list[FunctionDef]) -> str:
    """Builds the prompt for the LLM with available functions and request."""
    function_text: str = ""
    for fn in definitions:
        params = ", ".join(
            f"{param_name}: {param_def.type}"
            for param_name, param_def in fn.parameters.items()
        )
        function_text += f"- {fn.name}({params}): {fn.description}\n"
    return (
        f'Available functions:\n{function_text}\n'
        f'User request: "{prompt}"\n'
        f'Call the correct function. Response: {{"function": "'
    )


def main() -> None:
    """Main entry point: loads inputs, runs constrained decoding, saves output.
    """
    prompts, definitions, output_path = parse_main()
    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    function_names = [i.name for i in definitions]
    results: list = []

    for prompt in prompts:
        try:
            prompt_str = build_prompt(prompt, definitions)
            context_ids = model.encode(prompt_str).tolist()[0]
            fn_name = generate_from_options(
                context_ids, function_names, vocab, model
            )
            func_def = next(
                (i for i in definitions if i.name == fn_name), None
            )
            if func_def is None:
                print(f"Error: function '{fn_name}' not found in definitions")
                continue

            append_text(context_ids, '", "arguments": ', model)
            args = generate_arguments(context_ids, func_def, vocab, model)
            results.append(
                FunctionCall(prompt=prompt, fn_name=fn_name, args=args)
            )
        except Exception as e:
            print(f"Error processing '{prompt}': {e}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump([r.model_dump() for r in results], f, indent=4)
