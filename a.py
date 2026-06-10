import json
from llm_sdk import Small_LLM_Model
from src.token_llm import generate_function_name

model = Small_LLM_Model()
vocab_path = model.get_path_to_vocab_file()
with open(vocab_path, 'r') as f:
    vocab = json.load(f)

#el prompt + el prefijo fijo
prompt = 'Given these functions: fn_add_numbers, fn_reverse_string. For the request: "What is the sum of 2 and 3?", call the right function. Respond with just the function name.'
context_ids = model.encode(prompt).tolist()[0]

function_names = ["fn_add_numbers", "fn_reverse_string"]

result = generate_function_name(context_ids, function_names, vocab, model)
print(result)