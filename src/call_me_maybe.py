from parse_main_args import parse_main
from models import FunctionDef, ParamFunc
from llm_sdk import Small_LLM_Model
import json


def build_prompt(prompt: str, definitions: list[FunctionDef]) -> str:
    function_text: str = ""
    for fn in definitions:
        params = ", ".join(
            f"{param_name}: {param_def.type}"
            for param_name, param_def in fn.parameters.items()
        )
        function_text += f"- {fn.name}({params}): {fn.description}\n"
    return f"""Available functions:
{function_text}
User request: "{prompt}"
Call the correct function. Response: {{"function": \""""


def main() -> None:
    prompts, definitions, output_path = parse_main()
    model = Small_LLM_Model()
    vocab_path = model.get_path_to_vocab_file()
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    function_names = [i.name for i in definitions]
    results: list = []
    for prompt in prompts:
        
        
        
	# 1. construir el prompt completo
    # 2. encodificar
    # 3. generar nombre de función
    # 4. buscar el FunctionDef correspondiente
    # 5. añadir texto fijo
    # 6. generar argumentos
    # 7. construir FunctionCall y añadir a results




definitions = [
    FunctionDef(
        name="fn_add_numbers",
        description="Add two numbers together",
        parameters={"a": ParamFunc(type="number"), "b": ParamFunc(type="number")},
        returns=ParamFunc(type="number")
    ),
    FunctionDef(
        name="fn_greet",
        description="Generate a greeting message",
        parameters={"name": ParamFunc(type="string")},
        returns=ParamFunc(type="string")
    )
]

print(build_prompt("whats the sum of 2 and 3", definitions))
