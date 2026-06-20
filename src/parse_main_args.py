import argparse
from pathlib import Path
from .parse_JSON import load_prompts, load_definitions
from .models import FunctionDef


def parse_main() -> tuple[list[str], list[FunctionDef], Path]:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/input')
    parser.add_argument('--output', default='data/output')
    args = parser.parse_args()

    input_path = Path(args.input)
    if input_path.is_file():  # If it's a file, it uses the path using /
        prompt_file = input_path
        definitions_file = input_path.parent / "function_definitions.json"
    else:  # If it isn't, this method will search in its parent directory
        prompt_file = input_path / "function_calling_tests.json"
        definitions_file = input_path / "function_definitions.json"

    output_path = Path(args.output)
    if output_path.suffix == '.json':
        output_path = output_path
    else:
        output_path = output_path / "function_calling_results.json"

    prompts = load_prompts(prompt_file)
    definitions = load_definitions(definitions_file)

    return prompts, definitions, output_path
